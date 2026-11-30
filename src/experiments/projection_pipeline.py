from contextlib import ExitStack
import csv
import hashlib
import inspect
import json
import shutil
import tempfile
from pathlib import Path

import nibabel as nib
import numpy as np

from src.preprocessing.fold import FoldMPCA
from src.preprocessing.volumes import PreparedVolumes
from src.preprocessing.cache import (
    cached_projections,
    implementation_fingerprint,
    source_identities,
)


def read_manifest(path, root):
    with Path(path).open() as stream:
        records = list(csv.DictReader(stream))

    if not records or any(not row.get('patient_id') for row in records):
        raise ValueError(
            'Manifest needs explicit patient_id for every scan; '
            'do not substitute scan IDs'
        )

    ids = [row['sample_id'] for row in records]

    if len(ids) != len(set(ids)):
        raise ValueError('Duplicate sample IDs in manifest')

    for row in records:
        path = (root / row['relative_path']).resolve()

        if not path.is_relative_to(root.resolve()) or not path.is_file():
            raise ValueError('Invalid or unavailable MRI path')

        if row.get('sha256'):
            digest = hashlib.sha256()

            with path.open('rb') as stream:
                for block in iter(lambda: stream.read(1024 * 1024), b''):
                    digest.update(block)

            if digest.hexdigest() != row['sha256']:
                raise ValueError(
                    'MRI changed since manifest creation; '
                    'rebuild/review the manifest'
                )

    # Exact duplicates with distinct patient IDs must not cross folds.
    hashes = {}

    for row in records:
        checksum = row.get('sha256')

        if checksum and checksum in hashes and hashes[checksum] != row['patient_id']:
            raise ValueError('Identical files assigned to different patients')

        if checksum:
            hashes[checksum] = row['patient_id']

    return records


def projection_layout(cfg):
    planes = {
        'axial': (0, (1, 2, 0)),
        'frontal': (1, (0, 2, 1)),
        'sagital': (2, (0, 1, 2)),
    }
    experiment = cfg.get('experiment', {})

    if experiment.get('model') == 'SingleBranch':
        if experiment.get('dataset') != 'mpca':
            raise ValueError(
                'SingleBranch raw runner currently supports MPCA projections only'
            )

        selected = [experiment.get('plane')]

        if selected[0] not in planes:
            raise ValueError(
                'SingleBranch needs an explicit axial, frontal or sagital plane'
            )
    else:
        selected = list(planes)

    return [(name, *planes[name]) for name in selected]


def project(train, other, records, root, cfg, directory):
    training_ids = [records[index]['sample_id'] for index in train]
    held_out_ids = [records[index]['sample_id'] for index in other]

    if set(training_ids) & set(held_out_ids):
        raise ValueError('Training and held-out projection IDs overlap')

    def volumes(indices):
        for index in indices:
            image = nib.load(root / records[index]['relative_path'])

            if nib.aff2axcodes(image.affine) != ('L', 'A', 'S'):
                raise ValueError('All source MRI must have validated LAS orientation')

            yield image.get_fdata(
                dtype=(
                    np.float32

                    if dtype in {'fp32', 'float32'} else np.float64
                ),
            )

    settings = cfg.preprocessing.get('cache', {})
    use_cache = settings.get('enabled', False)
    dtype = cfg.preprocessing.get('dtype', 'fp64')
    device = cfg.preprocessing.get('device', 'cpu')
    batch_size = int(cfg.preprocessing.get('batch_size', 1))
    scratch = cfg.preprocessing.get('scratch_directory')
    training = held_out = None
    outputs = [], []
    cache_records = []

    if use_cache:
        source = inspect.getsource(project) + inspect.getsource(projection_layout)
        implementation = implementation_fingerprint(source)
        identities = {
            'train': source_identities(train, records, root),
            'held_out': source_identities(other, records, root),
        }

    with ExitStack() as resources:
        for plane, compressed_axis, transpose in projection_layout(cfg):
            if 'ranks' in cfg.preprocessing:
                ranks = list(cfg.preprocessing.ranks[plane])
            else:
                ranks = list(cfg.preprocessing.shape)
                ranks[compressed_axis] = 3

            def build(pipeline_directory):
                nonlocal training, held_out

                if training is None:
                    if scratch is not None:
                        Path(scratch).mkdir(parents=True, exist_ok=True)

                    temporary = resources.enter_context(tempfile.TemporaryDirectory(
                        prefix='mpca-volumes-', dir=scratch,
                    ))
                    training = PreparedVolumes(
                        volumes(train), len(train), cfg.preprocessing.shape,
                        Path(temporary) / 'train', dtype, device,
                    )

                    if len(other):
                        held_out = PreparedVolumes(
                            volumes(other), len(other), cfg.preprocessing.shape,
                            Path(temporary) / 'held_out', dtype, device,
                        )

                pipeline = FoldMPCA(
                    cfg.preprocessing.shape,
                    ranks,
                    plane,
                    cfg.preprocessing.max_iter,
                    dtype=dtype,
                    device=device,
                    batch_size=batch_size,
                )
                pipeline.fit(training, training_ids)
                pipeline.save(pipeline_directory)

                def images(prepared):
                    if prepared is not None:
                        for batch in pipeline.transform_prepared(prepared):
                            for projection in batch:
                                yield np.transpose(projection, transpose)

                if use_cache and settings.get('format', 'png') == 'png':
                    return images(training), images(held_out)

                train_projection = np.stack(list(images(training)))
                held_out_projection = (
                    np.stack(list(images(held_out))) if held_out is not None
                    else np.empty(
                        (0, *train_projection.shape[1:]),
                        dtype=train_projection.dtype,
                    )
                )
                return train_projection, held_out_projection

            if use_cache:
                signature = {
                    'format_version': 6,
                    'backend': 'torch',
                    'ranks_policy': 'strict',
                    'interpolation': 'trilinear',
                    'align_corners': False,
                    'dtype': dtype,
                    'device': str(device),
                    'batch_size': batch_size,
                    'output_format': settings.get('format', 'png'),
                    **identities,
                    'shape': list(cfg.preprocessing.shape),
                    'ranks': ranks,
                    'max_iter': int(cfg.preprocessing.max_iter),
                    'plane': plane,
                    'transpose': list(transpose),
                    'implementation': implementation,
                }
                arrays, entry, key, hit = cached_projections(
                    settings.directory,
                    signature,
                    build,
                    mmap=settings.get('mmap', True),
                    require_hit=settings.get('require_hit', False),
                )
                directory.mkdir(parents=True, exist_ok=True)
                shutil.copytree(entry / 'pipeline', directory / plane)
                cache_records.append({
                    'plane': plane,
                    'key': key,
                    'hit': hit,
                    'entry': str(entry),
                    'format': signature['output_format'],
                    'projections': {
                        partition: str(
                            entry / partition

                            if signature['output_format'] == 'png'
                            else entry / f'{partition}.npy'
                        )

                        for partition in ['train', 'held_out']
                    },
                    'signature': signature,
                })
            else:
                arrays = build(directory / plane)

            outputs[0].append(arrays[0])

            if len(other):
                outputs[1].append(arrays[1])

    if use_cache:
        with (directory / 'cache.json').open('x') as stream:
            json.dump({'planes': cache_records}, stream, indent=2)

    return outputs
