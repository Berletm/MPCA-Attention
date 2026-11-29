import csv
import gc
import json
from pathlib import Path

import mlflow
import numpy as np
import optuna
import torch
from omegaconf import OmegaConf
from sklearn.model_selection import StratifiedShuffleSplit

from src.data.projections import ProjectionDataset
from src.evaluation.protocol import _splits, oof_metrics
from src.experiments.nested import project, projection_layout, read_manifest
from src.experiments.training import fit, predict


def holdout_splits(labels, groups, test_fraction, folds, seed, fixed_groups=None):
    labels = np.asarray(labels)
    groups = np.asarray(groups)
    if len(labels) == 0 or len(labels) != len(groups):
        raise ValueError('Expected nonempty aligned labels and patient groups')
    if any(group is None or not str(group).strip() for group in groups):
        raise ValueError('Patient IDs are required')

    patients, inverse = np.unique(groups, return_inverse=True)
    patient_labels = []
    for index in range(len(patients)):
        values = np.unique(labels[inverse == index])
        if len(values) != 1:
            raise ValueError('A patient has inconsistent class labels')
        patient_labels.append(values[0])

    if fixed_groups is None:
        splitter = StratifiedShuffleSplit(n_splits=1, test_size=test_fraction, random_state=seed)
        train_patients, test_patients = next(splitter.split(patients, patient_labels))
    else:
        fixed_train = set(fixed_groups['train'])
        fixed_test = set(fixed_groups['test'])
        if fixed_train & fixed_test:
            raise ValueError('A patient is assigned to both fixed partitions')
        rng = np.random.RandomState(seed)
        patient_labels = np.asarray(patient_labels)
        test_ids = set(fixed_test)
        for label in np.unique(patient_labels):
            matching = patients[patient_labels == label]
            candidates = sorted(set(matching) - fixed_train - fixed_test)
            target = int(round(len(matching) * test_fraction))
            needed = max(0, target - len(set(matching) & fixed_test))
            if needed > len(candidates):
                raise ValueError('Cannot preserve fixed partitions and reach the requested test fraction')
            if needed:
                test_ids.update(rng.choice(candidates, size=needed, replace=False).tolist())
        test_patients = np.flatnonzero(np.isin(patients, list(test_ids)))
        train_patients = np.flatnonzero(~np.isin(patients, list(test_ids)))
    train = np.flatnonzero(np.isin(inverse, train_patients))
    test = np.flatnonzero(np.isin(inverse, test_patients))
    if set(labels[train]) != set(labels) or set(labels[test]) != set(labels):
        raise ValueError('Train and test must contain every class')
    cv = [(train[a], train[b]) for a, b in _splits(labels[train], groups[train], folds, seed)]
    return train, test, cv


def suggest(trial, spec):
    kind = spec['type']
    if kind == 'float':
        return trial.suggest_float(spec['name'], spec['low'], spec['high'], log=spec.get('log', False))
    if kind == 'int':
        return trial.suggest_int(spec['name'], spec['low'], spec['high'], step=spec.get('step', 1), log=spec.get('log', False))
    if kind == 'categorical':
        return trial.suggest_categorical(spec['name'], list(spec['choices']))
    raise ValueError(f'Unsupported Optuna parameter type: {kind}')


def configure_trial(cfg, params):
    backbone = params.get('holdout.backbone')
    if backbone:
        profiles = {
            'convnext_tiny': ['features.7.2'],
            'dinov3_vits16': ['model.model.layer.11'],
            'radio_dino_small': ['blocks.11'],
            'radio_dino_tiny': ['blocks.11'],
        }
        if backbone not in profiles:
            raise ValueError(f'Unsupported backbone: {backbone}')
        model_path = Path(__file__).resolve().parents[2] / 'configs' / 'model' / f'{backbone}.yaml'
        cfg.model = OmegaConf.load(model_path)
        cfg.model.trainable_layers = profiles[backbone]
        if backbone == 'dinov3_vits16':
            cfg.model.network.local_files_only = True
        cfg.experiment.params.base_model = cfg.model
    for name, value in params.items():
        OmegaConf.update(cfg, name, value, merge=False)
    width = int(cfg.holdout.head_hidden_dim)
    cfg.experiment.params.head_hidden_dims = [width, width, width]
    if cfg.experiment.params.head_type == 'swiglu':
        cfg.experiment.params.head_activation = 'silu'
    attention_dim = cfg.experiment.params.get('attention_dim')
    if attention_dim is not None and attention_dim % cfg.experiment.params.attention_heads:
        raise ValueError('Attention dimension must be divisible by the number of heads')
    return cfg


def write_trials_csv(study, path):
    fold_count = max(
        (len(trial.user_attrs.get('fold_balanced_accuracy', [])) for trial in study.trials),
        default=0,
    )
    parameter_names = (
        'holdout.backbone',
        'preprocessing.kernel',
        'experiment.params.num_queries',
        'experiment.params.attention_dim',
        'experiment.params.attention_heads',
        'experiment.params.head_type',
        'holdout.head_hidden_dim',
        'experiment.params.head_activation',
    )
    fields = [
        'trial_number', 'state', 'target_balanced_accuracy_mean', 'target_balanced_accuracy_std',
        *[f'fold_{index}_balanced_accuracy' for index in range(fold_count)],
        *[f'fold_{index}_best_epoch' for index in range(fold_count)],
        *parameter_names,
    ]

    with path.open('w', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()

        for trial in study.trials:
            fold_scores = trial.user_attrs.get('fold_balanced_accuracy', [])
            best_epochs = trial.user_attrs.get('best_epochs', [])
            row = {
                'trial_number': trial.number,
                'state': trial.state.name,
                'target_balanced_accuracy_mean': trial.value,
                'target_balanced_accuracy_std': trial.user_attrs.get('balanced_accuracy_std'),
            }
            row.update({
                f'fold_{index}_balanced_accuracy': score
                for index, score in enumerate(fold_scores)
            })
            row.update({
                f'fold_{index}_best_epoch': epoch
                for index, epoch in enumerate(best_epochs)
            })
            row.update(trial.params)

            head_type = trial.params.get('experiment.params.head_type')
            row['experiment.params.head_activation'] = (
                'silu' if head_type == 'swiglu'
                else trial.params.get('experiment.params.head_activation')
            )
            writer.writerow(row)


def run_holdout(cfg, output):
    if not cfg.dataset.root or not cfg.data.manifest:
        raise ValueError('Set dataset.root and data.manifest')
    if not cfg.preprocessing.get('cache', {}).get('enabled', False):
        raise ValueError('Holdout CV requires the fold projection cache')
    root = Path(cfg.dataset.root).resolve()
    records = read_manifest(cfg.data.manifest, root)
    labels = np.asarray([int(row['class']) for row in records])
    groups = np.asarray([row['patient_id'] for row in records])
    classes = sorted(set(labels))
    if classes != list(range(len(classes))) or len(classes) != cfg.experiment.params.num_classes:
        raise ValueError('Classes must be contiguous and match model num_classes')
    if 'sources' in cfg.dataset:
        enabled = {name: source.label for name, source in cfg.dataset.sources.items() if source.enabled}
        for row in records:
            if row.get('source_folder') not in enabled or int(row['class']) != enabled[row['source_folder']]:
                raise ValueError('Manifest source/class does not match the dataset config')

    fixed_path = cfg.holdout.get('fixed_patient_split')
    fixed_groups = json.loads(Path(fixed_path).read_text()) if fixed_path else None
    train, test, folds = holdout_splits(
        labels, groups, float(cfg.holdout.test_fraction),
        int(cfg.holdout.folds), cfg.seed, fixed_groups,
    )
    ids = lambda indices: [records[index]['sample_id'] for index in indices]
    split = {'train': ids(train), 'test': ids(test), 'cv': [
        {'train': ids(a), 'validation': ids(b)} for a, b in folds
    ]}
    (output / 'split.json').write_text(json.dumps(split, indent=2))
    mlflow.log_artifact(str(output / 'split.json'))
    plane_count = len(projection_layout(cfg))
    search = OmegaConf.to_container(cfg.holdout.search, resolve=True)
    if not search or len({item['name'] for item in search}) != len(search):
        raise ValueError('Optuna search must contain uniquely named parameters')

    study = optuna.create_study(
        direction='maximize', sampler=optuna.samplers.TPESampler(
            seed=cfg.seed + int(cfg.holdout.get('sampler_seed_offset', 0)),
        ),
        storage=f'sqlite:///{output / "optuna.db"}', study_name='holdout_cv',
        load_if_exists=bool(cfg.holdout.get('resume_study', False)),
        pruner=optuna.pruners.MedianPruner(n_startup_trials=5, n_warmup_steps=1),
    )

    def objective(trial):
        trial_cfg = OmegaConf.create(OmegaConf.to_container(cfg, resolve=True))
        trial_params = {}
        for spec in search:
            name = spec['name']
            if (
                name == 'experiment.params.head_activation'
                and trial_params.get('experiment.params.head_type') == 'swiglu'
            ):
                continue
            trial_params[name] = suggest(trial, spec)
        trial_cfg = configure_trial(trial_cfg, trial_params)
        params = OmegaConf.to_container(trial_cfg.experiment.params, resolve=True)
        lr = float(trial_cfg.holdout.learning_rate)
        scores, accuracies, epochs = [], [], []
        for index, (fold_train, valid) in enumerate(folds):
            directory = output / f'trial_{trial.number}' / f'fold_{index}'
            train_x, valid_x = project(fold_train, valid, records, root, trial_cfg, directory)
            train_ds = ProjectionDataset(train_x, labels[fold_train], trial_cfg.preprocessing.augment, plane_count=plane_count, augmentation=trial_cfg.preprocessing.get('augmentation'))
            valid_ds = ProjectionDataset(valid_x, labels[valid], plane_count=plane_count)
            history = []
            model, score, epoch = fit(train_ds, valid_ds, params, trial_cfg, trial_cfg.holdout.epochs, lr, len(classes), training_log=history, log_context=f'trial_{trial.number}/fold_{index}')
            scores.append(float(score))
            accuracies.append(float(history[epoch - 1]['val_accuracy']))
            epochs.append(int(epoch))
            trial.set_user_attr('fold_balanced_accuracy', scores)
            trial.set_user_attr('fold_accuracy', accuracies)
            trial.set_user_attr('best_epochs', epochs)
            trial.report(float(np.mean(scores)), step=index)
            should_prune = trial.should_prune()
            del model, train_x, valid_x, train_ds, valid_ds
            gc.collect()
            if should_prune:
                raise optuna.TrialPruned()
        trial.set_user_attr('fold_balanced_accuracy', scores)
        trial.set_user_attr('fold_accuracy', accuracies)
        trial.set_user_attr('best_epochs', epochs)
        trial.set_user_attr('balanced_accuracy_std', float(np.std(scores)))
        mlflow.log_metric(f'trial_{trial.number}/cv_balanced_accuracy_mean', float(np.mean(scores)))
        mlflow.log_metric(f'trial_{trial.number}/cv_balanced_accuracy_std', float(np.std(scores)))
        return float(np.mean(scores))

    trials_csv = output / 'trials.csv'
    study.optimize(
        objective,
        timeout=int(cfg.holdout.timeout_seconds),
        callbacks=[lambda current_study, _: write_trials_csv(current_study, trials_csv)],
    )
    write_trials_csv(study, trials_csv)
    mlflow.log_artifact(str(trials_csv))
    best = study.best_trial
    final_cfg = OmegaConf.create(OmegaConf.to_container(cfg, resolve=True))
    final_cfg = configure_trial(final_cfg, best.params)
    epochs = int(final_cfg.holdout.epochs)
    selection = {'best_params': best.params, 'cv_balanced_accuracy_mean': best.value, **best.user_attrs, 'refit_epochs': epochs}
    (output / 'selection.json').write_text(json.dumps(selection, indent=2))
    mlflow.log_artifact(str(output / 'selection.json'))
    for name, value in best.params.items():
        mlflow.log_param(f'selected/{name}', value)
    mlflow.log_metric('cv_accuracy_mean', float(np.mean(best.user_attrs['fold_accuracy'])))
    mlflow.log_metric('cv_accuracy_std', float(np.std(best.user_attrs['fold_accuracy'])))
    mlflow.log_metric('cv_balanced_accuracy_mean', best.value)
    mlflow.log_metric('cv_balanced_accuracy_std', best.user_attrs['balanced_accuracy_std'])
    if not cfg.holdout.get('final_refit', True):
        metrics = {
            'cv_balanced_accuracy_mean': best.value,
            'cv_balanced_accuracy_std': best.user_attrs['balanced_accuracy_std'],
            'cv_accuracy_mean': float(np.mean(best.user_attrs['fold_accuracy'])),
            'cv_accuracy_std': float(np.std(best.user_attrs['fold_accuracy'])),
        }
        (output / 'metrics.json').write_text(json.dumps(metrics, indent=2))
        mlflow.log_artifact(str(output / 'optuna.db'))
        return

    train_x, test_x = project(train, test, records, root, final_cfg, output / 'final')
    train_ds = ProjectionDataset(train_x, labels[train], final_cfg.preprocessing.augment, plane_count=plane_count, augmentation=final_cfg.preprocessing.get('augmentation'))
    test_ds = ProjectionDataset(test_x, labels[test], plane_count=plane_count)
    model, _, _ = fit(train_ds, None, OmegaConf.to_container(final_cfg.experiment.params, resolve=True), final_cfg, epochs, float(final_cfg.holdout.learning_rate), len(classes), log_context='final_refit')
    predicted, probabilities = predict(model, test_ds, final_cfg)
    torch.save(model.state_dict(), output / 'classifier.pt')
    predictions = [{'sample_id': records[i]['sample_id'], 'patient_id': records[i]['patient_id'], 'truth': int(labels[i]), 'prediction': int(p), 'probabilities': prob.tolist()} for i, p, prob in zip(test, predicted, probabilities)]
    (output / 'test_predictions.json').write_text(json.dumps(predictions, indent=2))
    metrics = oof_metrics(labels[test], predicted, classes)
    (output / 'metrics.json').write_text(json.dumps(metrics, indent=2))
    mlflow.log_artifact(str(output / 'test_predictions.json'))
    mlflow.log_artifact(str(output / 'optuna.db'))
