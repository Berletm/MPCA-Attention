import csv
import json
from pathlib import Path

import numpy as np
from omegaconf import OmegaConf

from src.data.projections import ProjectionDataset, ProjectionImages
from src.experiments.holdout import configure_trial
from src.experiments.training import fit


def run_memorize(cfg, output):
    cache = json.loads(Path(cfg.memorize.cache).read_text())['planes']
    records = {
        row['sample_id']: row
        for row in csv.DictReader(Path(cfg.data.manifest).open())
    }
    identities = cache[0]['signature']['train']
    if any(plane['signature']['train'] != identities for plane in cache):
        raise ValueError('Projection planes have different training samples')

    rng = np.random.default_rng(cfg.seed)
    selected = []
    for label in range(cfg.experiment.params.num_classes):
        candidates = [i for i, item in enumerate(identities)
                      if int(records[item['sample_id']]['class']) == label]
        selected.extend(rng.choice(candidates, cfg.memorize.per_class, replace=False).tolist())

    labels = np.array([int(records[identities[i]['sample_id']]['class']) for i in selected])
    planes = []
    for plane in cache:
        root = Path(plane['projections']['train'])
        paths = [root / f'{i:06d}.png' for i in selected]
        if not all(path.is_file() for path in paths):
            raise FileNotFoundError('Missing cached projection')
        planes.append(ProjectionImages(paths, (len(paths), 112, 112, 3)))

    (output / 'selected_samples.json').write_text(json.dumps(
        [identities[i] for i in selected], indent=2,
    ))
    dataset = ProjectionDataset(planes, labels, training=False)
    cfg = configure_trial(cfg, {})
    params = OmegaConf.to_container(cfg.experiment.params, resolve=True)
    fit(dataset, dataset, params, cfg, cfg.holdout.epochs,
        cfg.holdout.learning_rate, len(set(labels)), log_context='memorize/train')
