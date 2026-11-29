import csv
import json
from pathlib import Path

import numpy as np
from omegaconf import OmegaConf

from src.data.projections import ProjectionDataset, ProjectionImages
from src.experiments.holdout import configure_trial
from src.experiments.training import fit


def run_fold_check(cfg, output):
    planes = json.loads(Path(cfg.fold_check.cache).read_text())['planes']
    records = {row['sample_id']: row for row in csv.DictReader(Path(cfg.data.manifest).open())}
    datasets = []
    for partition in ('train', 'held_out'):
        identities = planes[0]['signature'][partition]
        if any(p['signature'][partition] != identities for p in planes):
            raise ValueError('Projection planes have different samples')
        labels = np.array([int(records[item['sample_id']]['class']) for item in identities])
        images = []
        for plane in planes:
            root = Path(plane['projections'][partition])
            paths = [root / f'{i:06d}.png' for i in range(len(labels))]
            if not all(path.is_file() for path in paths):
                raise FileNotFoundError('Missing cached projection')
            images.append(ProjectionImages(paths, (len(paths), 112, 112, 3)))
        datasets.append(ProjectionDataset(images, labels, training=False))

    cfg = configure_trial(cfg, {})
    params = OmegaConf.to_container(cfg.experiment.params, resolve=True)
    _, best_score, best_epoch = fit(
        datasets[0], datasets[1], params, cfg, cfg.holdout.epochs,
        cfg.holdout.learning_rate, cfg.experiment.params.num_classes,
        log_context='fold_check/fold_0', checkpoint_path=output / 'best_model.pt',
    )
    (output / 'metrics.json').write_text(json.dumps({
        'best_val_macro_f1': best_score, 'best_epoch': best_epoch,
    }, indent=2))
