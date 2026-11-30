from collections import OrderedDict
import csv
import json
from pathlib import Path

import mlflow
import nibabel as nib
import numpy as np
import torch
from sklearn.compose import ColumnTransformer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from torch import nn
from torch.utils.data import DataLoader, Dataset

from src.data.projections import ProjectionDataset, projection_image
from src.evaluation.protocol import oof_metrics
from src.experiments.projection_pipeline import project, read_manifest
from src.experiments.training import fit
from src.models.architectures import _build_classifier_head
from src.models.backbones import build_backbone
from src.preprocessing.cache import read_entry


class SliceDataset(Dataset):
    def __init__(self, records, root):
        self.records = records
        self.root = root
        self.transforms = ProjectionDataset(
            [np.zeros((1, 1, 1, 3))], [0], plane_count=1,
        ).transforms

    def __len__(self):
        return len(self.records)

    def __getitem__(self, index):
        record = self.records[index]
        image = nib.load(self.root / record['relative_path'])

        if nib.aff2axcodes(image.affine) != ('L', 'A', 'S'):
            raise ValueError('Unexpected source orientation')
        planes = []

        for axis, size in enumerate(image.shape):
            if size < 11:
                raise ValueError('Volume is too small for the requested slices')
            channels = []

            for offset in (-5, 0, 5):
                selection = [slice(None)] * 3
                selection[axis] = size // 2 + offset
                channels.append(
                    np.asarray(image.dataobj[tuple(selection)], dtype=np.float32)
                )
            rgb = projection_image(np.stack(channels, axis=-1))
            planes.append(self.transforms(rgb))
        return tuple(planes), int(record['class'])


class FeatureDataset(Dataset):
    def __init__(self, features, labels):
        self.features = torch.from_numpy(features)
        self.labels = labels

    def __len__(self):
        return len(self.labels)

    def __getitem__(self, index):
        return (self.features[index],), int(self.labels[index])


def cached_images(cache_path, rows, partition):
    entries = json.loads(cache_path.read_text())['planes']
    expected = [
        {'sample_id': row['sample_id'], 'sha256': row['sha256']}

        for row in rows
    ]

    if [entry['plane'] for entry in entries] != ['axial', 'frontal', 'sagital']:
        raise ValueError('Unexpected ordering of projection planes')
    planes = []

    for entry in entries:
        signature = entry['signature']

        if (
            signature[partition] != expected
            or signature.get('format_version') not in {5, 6}
            or signature.get('kernel', 'linear') != 'linear'
        ):
            raise ValueError('Projection cache does not match the linear split')
        train, valid = read_entry(Path(entry['entry']), signature, mmap=True)
        planes.append(train if partition == 'train' else valid)
    return planes


@torch.inference_mode()
def features(backbone, dataset, cfg):
    batches = []

    for images, _ in DataLoader(dataset, batch_size=cfg.cv.batch_size):
        batches.append(
            torch.stack(
                [backbone(plane.to(cfg.device)) for plane in images],
                dim=1,
            ).cpu()
        )
    return torch.cat(batches).numpy()


def linear_model(transform=None):
    if transform is None:
        transform = StandardScaler()
    return make_pipeline(
        transform,
        LogisticRegression(C=1, class_weight='balanced', max_iter=2000),
    )


def scores(truth, predicted, labels):
    result = oof_metrics(truth, predicted, labels)
    result['balanced_accuracy'] = float(np.mean([
        result['per_class'][str(label)]['recall'] for label in labels
    ]))
    return result


def record_result(results, key, truth, predicted, labels):
    result = scores(truth, predicted, labels)
    results[key] = result

    for metric in ('macro_f1', 'balanced_accuracy', 'accuracy'):
        mlflow.log_metric(f'{key}/{metric}', result[metric])
    return result['macro_f1']


def demographics(rows):
    return np.asarray(
        [
            [float(row['age_years']), row['sex'], row['site']]

            for row in rows
        ],
        dtype=object,
    )


def binary_results(results, metadata, rows, arrays):
    for name, field in (
        ('abide', 'task_abide_expanded_label'),
        ('adhd200', 'task_adhd200_label'),
    ):
        selected = [
            [
                index

                for index, row in enumerate(partition)

                if metadata[row['sample_id']][field] != ''
            ]

            for partition in rows
        ]
        truth = [np.array([
            int(metadata[partition[i]['sample_id']][field]) for i in indices
        ]) for partition, indices in zip(rows, selected)]
        image_arrays = [array[ids] for array, ids in zip(arrays, selected)]
        demographic_arrays = [
            demographics([metadata[partition[i]['sample_id']] for i in indices])

            for partition, indices in zip(rows, selected)
        ]
        transform = ColumnTransformer([
            ('age', StandardScaler(), [0]),
            ('categories', OneHotEncoder(handle_unknown='ignore'), [1, 2]),
        ])

        for suffix, values, model in (
            ('image', image_arrays, linear_model()),
            ('demographics', demographic_arrays, linear_model(transform)),
        ):
            predicted = model.fit(values[0], truth[0]).predict(values[1])
            record_result(results, f'{name}/{suffix}', truth[1], predicted, [0, 1])


def check_head(arrays, labels, cfg, directory, prefix):
    directory.mkdir(parents=True, exist_ok=True)
    torch.manual_seed(cfg.seed)
    head = _build_classifier_head(
        arrays[0].shape[1], 3, [128], 0.25, True,
    )
    model = nn.Sequential(OrderedDict([('clf_head', head)]))
    datasets = [FeatureDataset(array, truth) for array, truth in zip(arrays, labels)]
    history = []
    _, _, best_epoch = fit(
        *datasets, {}, cfg, cfg.holdout.final_epochs,
        cfg.holdout.learning_rate, 3,
        training_log=history, log_context=prefix,
        checkpoint_path=directory / 'best_model.pt', model=model.to(cfg.device),
    )
    (directory / 'history.json').write_text(json.dumps(history, indent=2))
    return best_epoch, history


def run_diagnostics(cfg, output):
    root = Path(cfg.dataset.root)
    records = read_manifest(cfg.data.manifest, root)
    index = {row['sample_id']: i for i, row in enumerate(records)}

    with Path(cfg.diagnostics.inventory).open() as stream:
        metadata = {row['sample_id']: row for row in csv.DictReader(stream)}
    for row in records:
        facts = metadata[row['sample_id']]

        if (row['patient_id'], row['sha256'], row['class']) != (
            facts['patient_id'],
            facts['derivative_sha256'],
            facts['task_pooled_exploratory_label'],
        ):
            raise ValueError('Manifest and inventory disagree')

    split = json.loads(Path(cfg.diagnostics.split).read_text())
    test_patients = {records[index[sample]]['patient_id'] for sample in split['test']}
    development = set(split['train'])
    folds = split['cv']

    if len(folds) != 5:
        raise ValueError('Expected the five fixed development folds')
    validation_ids = [sample for fold in folds for sample in fold['validation']]

    if (
        len(set(validation_ids)) != len(validation_ids)
        or set(validation_ids) != development
    ):
        raise ValueError('Validation partitions must cover development exactly once')

    backbone, _ = build_backbone(cfg.model)
    backbone.to(cfg.device).eval()
    rng = np.random.default_rng(cfg.seed)
    results = {}
    comparison = None

    for fold_index, fold in enumerate(folds):
        train, valid = (
            [index[sample] for sample in fold[key]]

            for key in ('train', 'validation')
        )
        rows = [[records[i] for i in indices] for indices in (train, valid)]
        labels = [np.asarray([int(row['class']) for row in part]) for part in rows]
        patients = [{row['patient_id'] for row in part} for part in rows]

        if patients[0] & patients[1] or test_patients & (patients[0] | patients[1]):
            raise ValueError('Patient leakage in diagnostic fold')
        if set(fold['train']) != development - set(fold['validation']):
            raise ValueError('Unexpected training fold')

        directory = output / f'fold_{fold_index}'
        directory.mkdir()
        old_cache = Path(cfg.diagnostics.trial_cache) / f'fold_{fold_index}/cache.json'

        if old_cache.is_file():
            projections = [
                cached_images(old_cache, part, key)

                for part, key in zip(rows, ('train', 'held_out'))
            ]
        else:
            projections = project(train, valid, records, root, cfg, directory / 'mpca')
        arrays = [
            features(backbone, ProjectionDataset(planes, truth), cfg)

            for planes, truth in zip(projections, labels)
        ]
        np.savez_compressed(
            directory / 'mpca_features.npz',
            train=arrays[0], valid=arrays[1],
            train_ids=fold['train'], valid_ids=fold['validation'],
        )
        flat = [array.reshape(len(array), -1) for array in arrays]
        prefix = f'fold_{fold_index}'
        linear = linear_model().fit(flat[0], labels[0])
        baseline = record_result(
            results,
            f'{prefix}/mpca_linear',
            labels[1],
            linear.predict(flat[1]),
            [0, 1, 2],
        )

        if fold_index == 0:
            majority = np.full(len(valid), np.bincount(labels[0]).argmax())
            record_result(results, 'fold_0/majority', labels[1], majority, [0, 1, 2])
            scaled = [linear[0].transform(array) for array in flat]
            null = []

            for _ in range(100):
                permuted = rng.permutation(labels[0])
                predicted = LogisticRegression(
                    C=1, class_weight='balanced', max_iter=2000,
                ).fit(scaled[0], permuted).predict(scaled[1])
                null.append(scores(labels[1], predicted, [0, 1, 2])['macro_f1'])
            results['fold_0/permutation'] = {
                'scores': null, 'mean': float(np.mean(null)),
                'p95': float(np.quantile(null, .95)),
                'p_value': (1 + sum(score >= baseline for score in null)) / 101,
            }
            binary_results(results, metadata, rows, flat)
        if fold_index == 0 or comparison == 'slices_linear':
            slices = [
                features(backbone, SliceDataset(part, root), cfg)

                for part in rows
            ]
            slice_flat = [array.reshape(len(array), -1) for array in slices]
            predicted = (
                linear_model()
                .fit(slice_flat[0], labels[0])
                .predict(slice_flat[1])
            )
            slice_score = record_result(
                results, f'{prefix}/slices_linear', labels[1], predicted, [0, 1, 2],
            )

            if fold_index == 0 and slice_score > baseline:
                for plane in range(3):
                    predicted = (
                        linear_model()
                        .fit(slices[0][:, plane], labels[0])
                        .predict(slices[1][:, plane])
                    )
                    record_result(
                        results,
                        f'{prefix}/slices_plane_{plane}',
                        labels[1],
                        predicted,
                        [0, 1, 2],
                    )
        if fold_index == 0 or comparison == 'mpca_mlp':
            best_epoch, history = check_head(
                flat, labels, cfg, directory, f'{prefix}/mpca_mlp',
            )

            if fold_index == 0:
                mlp_epoch = best_epoch
            matrix_path = (
                f'confusion_matrices/{prefix}/mpca_mlp/'
                f'epoch_{mlp_epoch:03d}.json'
            )
            matrix = json.loads(Path(mlflow.artifacts.download_artifacts(
                run_id=mlflow.active_run().info.run_id, artifact_path=matrix_path,
            )).read_text())['matrix']
            truth = np.repeat(np.arange(3), np.sum(matrix, axis=1))
            predicted = np.concatenate([
                np.repeat(np.arange(3), counts) for counts in matrix
            ])
            mlp_score = record_result(
                results, f'{prefix}/mpca_mlp', truth, predicted, [0, 1, 2],
            )
            results[f'{prefix}/mlp_epochs'] = {'scored': mlp_epoch, 'best': best_epoch}
        if fold_index == 0:
            comparison = (
                'slices_linear'

                if abs(slice_score - baseline) >= abs(mlp_score - baseline)
                else 'mpca_mlp'
            )
            results['comparison'] = comparison
        (output / 'diagnostic_results.json').write_text(json.dumps(results, indent=2))
        print(f'{prefix} complete', flush=True)

    for name in ('mpca_linear', comparison):
        for metric in ('macro_f1', 'balanced_accuracy'):
            # Fold zero selected the comparison; report its metrics separately.
            values = [results[f'fold_{i}/{name}'][metric] for i in range(1, 5)]

            for aggregate, value in (
                ('mean', np.mean(values)),
                ('std', np.std(values)),
            ):
                mlflow.log_metric(
                    f'confirmation/{name}/{metric}_{aggregate}', float(value),
                )
    mlflow.log_artifact(str(output / 'diagnostic_results.json'))
