import numpy as np
import mlflow
import torch
from torch.utils.data import BatchSampler, DataLoader, RandomSampler

from src.evaluation.protocol import oof_metrics
from src.models.losses import FocalLoss


class TrainingBatchSampler(BatchSampler):
    def __iter__(self):
        pending = None

        for batch in super().__iter__():
            if pending is not None:
                if len(batch) == 1:
                    yield pending + batch
                    return
                yield pending
            pending = batch
        if pending is not None:
            yield pending

    def __len__(self):
        count = super().__len__()

        if (
            len(self.sampler) > self.batch_size
            and len(self.sampler) % self.batch_size == 1
        ):
            return count - 1
        return count


def fit(
    train,
    valid,
    params,
    cfg,
    epochs,
    lr,
    label_count,
    training_log=None,
    log_context=None,
    checkpoint_path=None,
    model=None,
    early_stopping_patience=None,
):
    from src.models import architectures as models

    training_seed = int(cfg.get('training_seed', cfg.seed))
    torch.manual_seed(training_seed)
    np.random.seed(training_seed)

    device = torch.device(cfg.device)
    model_params = {**params, 'device': cfg.device}

    if model is None:
        model = getattr(models, cfg.experiment.model)(**model_params)

    backbones = [
        getattr(model, name)

        for name in ('model_ax', 'model_front', 'model_sag')

        if hasattr(model, name)
    ]
    holdout = cfg.get('mode') in {'holdout', 'diagnostics'}
    finetune_backbone = holdout and cfg.holdout.get('finetune_backbone', False)
    frozen_backbones = holdout and not finetune_backbone
    weight_decay = float(cfg.get('optimizer', {}).get('weight_decay', 1e-4))

    if frozen_backbones:
        for backbone in backbones:
            backbone.requires_grad_(False)
        optimizer = torch.optim.AdamW(
            [parameter for parameter in model.parameters() if parameter.requires_grad],
            lr=lr,
            weight_decay=weight_decay,
        )
    else:
        backbone_ids = {
            id(parameter)

            for backbone in backbones

            for parameter in backbone.parameters()
        }
        optimizer = torch.optim.AdamW(
            [
                {
                    'params': [
                        parameter for parameter in model.parameters()

                        if parameter.requires_grad and id(parameter) not in backbone_ids
                    ],
                },
                {
                    'params': [
                        parameter for parameter in model.parameters()

                        if parameter.requires_grad and id(parameter) in backbone_ids
                    ],
                    'lr': (
                        float(cfg.holdout.backbone_learning_rate)

                        if finetune_backbone else 1e-6
                    ),
                },
            ],
            lr=lr,
            weight_decay=weight_decay,
        )

    counts = np.bincount(train.labels, minlength=label_count)

    if (counts == 0).any():
        raise ValueError('Training partition is missing a class')

    class_weights = (
        None

        if holdout and not cfg.holdout.get('class_weights', False)
        else torch.tensor(
            1 / counts,
            dtype=torch.float32,
            device=device,
        )
    )
    criterion = FocalLoss(
        cfg.loss.gamma,
        class_weights,
        cfg.loss.smoothing,
    )

    generator = torch.Generator().manual_seed(training_seed)
    batch_size = int(cfg.cv.batch_size)

    if (
        cfg.experiment.params.get('head_batch_norm', False)
        and (len(train) < 2 or batch_size < 2)
    ):
        raise ValueError(
            'Batch normalization requires at least two training samples per batch'
        )
    sampler = RandomSampler(train, generator=generator)
    sampler_type = (
        TrainingBatchSampler if cfg.experiment.params.get('head_batch_norm', False)
        else BatchSampler
    )
    batches = sampler_type(sampler, batch_size=batch_size, drop_last=False)
    loader = DataLoader(train, batch_sampler=batches)
    accumulation_steps = int(cfg.cv.get('accumulation_steps', 1))
    max_grad_norm = cfg.cv.get('max_grad_norm', 1.0)

    if max_grad_norm is not None:
        max_grad_norm = float(max_grad_norm)

    if accumulation_steps < 1:
        raise ValueError('Gradient accumulation steps must be positive')

    if max_grad_norm is not None and max_grad_norm <= 0:
        raise ValueError('Maximum gradient norm must be positive')

    best_score, best_epoch = -1., 1

    for epoch in range(1, epochs + 1):
        model.train()

        if holdout:
            for backbone in backbones:
                backbone.eval()

                if finetune_backbone:
                    for layer in cfg.model.trainable_layers:
                        backbone.get_submodule(layer).train()
        optimizer.zero_grad(set_to_none=True)

        total_loss = 0.0
        total_examples = 0
        correct_predictions = 0
        train_targets = []
        train_predictions = []
        accumulated_examples = 0
        accumulated_batches = 0
        gradient_norms = []
        head_gradient_norms = []
        optimizer_steps = 0

        for batch_index, (inputs, targets) in enumerate(loader):
            output = model(*[x.to(device) for x in inputs])
            targets = targets.to(device)
            loss = criterion(output, targets)

            if not torch.isfinite(loss):
                raise ValueError('Non-finite training loss')

            batch_count = len(targets)
            (loss * batch_count).backward()
            total_loss += loss.item() * batch_count
            total_examples += batch_count
            correct_predictions += (
                (output.detach().argmax(dim=1) == targets).sum().item()
            )
            train_targets.extend(targets.detach().cpu().tolist())
            train_predictions.extend(output.detach().argmax(dim=1).cpu().tolist())
            accumulated_examples += batch_count
            accumulated_batches += 1

            end_of_window = (
                accumulated_batches == accumulation_steps
                or batch_index + 1 == len(loader)
            )

            if not end_of_window:
                continue

            for parameter in model.parameters():
                if parameter.grad is not None:
                    parameter.grad.div_(accumulated_examples)

            head_gradients = [
                parameter.grad.detach().norm()

                for parameter in model.clf_head.parameters()

                if parameter.grad is not None
            ]
            head_norm = (
                torch.linalg.vector_norm(torch.stack(head_gradients)).item()

                if head_gradients else 0.0
            )

            global_norm = torch.nn.utils.clip_grad_norm_(
                [
                    parameter for parameter in model.parameters()

                    if parameter.requires_grad
                ],
                max_grad_norm if max_grad_norm is not None else float('inf'),
                error_if_nonfinite=True,
            )
            gradient_norms.append(float(global_norm.detach().cpu()))
            head_gradient_norms.append(head_norm)
            optimizer.step()
            optimizer.zero_grad(set_to_none=True)
            optimizer_steps += 1

            accumulated_examples = 0
            accumulated_batches = 0

        epoch_metrics = {
            'epoch': epoch,
            'train_loss': total_loss / total_examples,
            'train_accuracy': correct_predictions / total_examples,
            'train_f1': oof_metrics(
                train_targets,
                train_predictions,
                list(range(label_count)),
            )['macro_f1'],
            'gradient_norm': float(np.mean(gradient_norms)),
            'gradient_norm_max': float(np.max(gradient_norms)),
            'head_gradient_norm': float(np.mean(head_gradient_norms)),
            'optimizer_steps': optimizer_steps,
        }

        if valid is not None:
            validation = evaluate(model, valid, cfg, criterion, label_count)
            confusion = validation.pop('confusion_matrix')

            if log_context:
                mlflow.log_dict(
                    {'matrix': confusion, 'rows': 'true', 'columns': 'predicted'},
                    f'confusion_matrices/{log_context}/epoch_{epoch:03d}.json',
                )
            selection_metric = (
                cfg.holdout.get('selection_metric', 'balanced_accuracy')

                if cfg.get('mode') == 'holdout' else 'macro_f1'
            )
            score_key = {
                'macro_f1': 'val_f1',
                'balanced_accuracy': 'val_balanced_accuracy',
            }.get(selection_metric)

            if score_key is None:
                raise ValueError(
                    'selection_metric must be macro_f1 or balanced_accuracy'
                )
            score = validation[score_key]
            epoch_metrics.update(validation)

            if score > best_score:
                best_score, best_epoch = score, epoch

                if checkpoint_path is not None:
                    checkpoint_metric = (
                        'val_balanced_accuracy' if score_key == 'val_balanced_accuracy'
                        else 'val_macro_f1'
                    )
                    torch.save(
                        {
                            'model': model.state_dict(),
                            'epoch': epoch,
                            checkpoint_metric: score,
                        },
                        checkpoint_path,
                    )

        for group_index, group in enumerate(optimizer.param_groups):
            epoch_metrics[f'lr_group_{group_index}'] = float(group['lr'])

        if training_log is not None:
            training_log.append(epoch_metrics)

        if log_context:
            for metric_name, metric_value in epoch_metrics.items():
                if metric_name == 'epoch' or metric_value is None:
                    continue

                mlflow.log_metric(
                    f'training/{log_context}/{metric_name}',
                    float(metric_value),
                    step=epoch,
                )

        if (
            valid is not None
            and early_stopping_patience is not None
            and epoch - best_epoch >= early_stopping_patience
        ):
            break

    return model, best_score, best_epoch


def evaluate(model, dataset, cfg, criterion, label_count):
    model.eval()
    loss_sum = 0.0
    example_count = 0
    targets_all = []
    predictions = []

    with torch.no_grad():
        loader = DataLoader(dataset, batch_size=cfg.cv.batch_size, shuffle=False)

        for inputs, targets in loader:
            output = model(*[x.to(cfg.device) for x in inputs])
            targets = targets.to(cfg.device)
            loss = criterion(output, targets)
            batch_count = len(targets)
            loss_sum += loss.item() * batch_count
            example_count += batch_count
            targets_all.extend(targets.cpu().tolist())
            predictions.extend(output.argmax(dim=1).cpu().tolist())

    metrics = oof_metrics(
        targets_all,
        predictions,
        list(range(label_count)),
    )

    return {
        'val_loss': loss_sum / example_count,
        'val_accuracy': metrics['accuracy'],
        'val_f1': metrics['macro_f1'],
        'val_balanced_accuracy': float(np.mean([
            metrics['per_class'][str(label)]['recall']

            for label in range(label_count)
        ])),
        'confusion_matrix': metrics['confusion_matrix'],
    }


def predict(model, dataset, cfg):
    model.eval()
    probabilities = []

    with torch.no_grad():
        loader = DataLoader(
            dataset,
            batch_size=cfg.cv.batch_size,
            shuffle=False,
        )

        for inputs, _ in loader:
            probabilities.extend(
                torch.softmax(
                    model(*[x.to(cfg.device) for x in inputs]),
                    dim=1,
                ).cpu().tolist()
            )

    probabilities = np.asarray(probabilities)

    return probabilities.argmax(axis=1), probabilities
