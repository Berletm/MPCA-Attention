from contextlib import contextmanager
import json
from pathlib import Path
import tempfile

import numpy as np
import torch

from src.preprocessing.mpca_torch import TorchMPCA
from src.preprocessing.volumes import PreparedVolumes, prepare_volume


class FoldMPCA:
    def __init__(
        self,
        shape,
        ranks,
        plane='axial',
        max_iter=15,
        dtype='fp64',
        device='cpu',
        batch_size=1,
        scratch_directory=None,
    ):
        self.shape = tuple(shape)
        self.ranks = tuple(ranks)
        self.plane = plane
        self.max_iter = max_iter
        self.dtype = TorchMPCA._resolve_dtype(dtype)
        self.device = torch.device(device)
        self.batch_size = int(batch_size)
        self.scratch_directory = scratch_directory

        if self.batch_size < 1:
            raise ValueError('MPCA batch_size must be positive')

        if (
            len(self.shape) != 3
            or len(self.ranks) != 3
            or any(dim < 1 for dim in self.shape)
        ):
            raise ValueError('Expected three positive MRI dimensions and three ranks')

        if any(
            rank < 1 or rank > dim

            for rank, dim in zip(self.ranks, self.shape, strict=True)
        ):
            raise ValueError(
                'MPCA ranks must be positive and cannot exceed input dimensions'
            )

        self.mean = None
        self.model = None
        self.train_ids = ()

    def _prepare(self, volumes):
        values = [
            prepare_volume(volume, self.shape, self.dtype, self.device)

            for volume in volumes
        ]

        if not values:
            raise ValueError('Empty MRI collection')

        return np.stack(values)

    @contextmanager
    def _prepared(self, volumes, count):
        if isinstance(volumes, PreparedVolumes):
            if (
                len(volumes) != count
                or volumes.shape != self.shape
                or volumes.dtype != self.dtype
            ):
                raise ValueError('Prepared volumes do not match pipeline settings')

            yield volumes
            return

        if self.scratch_directory is not None:
            Path(self.scratch_directory).mkdir(parents=True, exist_ok=True)

        with tempfile.TemporaryDirectory(
            dir=self.scratch_directory,
            prefix='mpca-fit-',
        ) as directory:
            prepared = PreparedVolumes(
                volumes,
                count,
                self.shape,
                directory,
                self.dtype,
                self.device,
            )
            yield prepared

    def _centered(self, prepared):
        mean = torch.as_tensor(self.mean, dtype=self.dtype, device=self.device)

        for batch in prepared.batches(self.batch_size):
            yield torch.as_tensor(batch, dtype=self.dtype, device=self.device) - mean

    def fit(self, volumes, sample_ids):
        if self.model is not None:
            raise RuntimeError('Create a new pipeline for each training fold')

        ids = tuple(sample_ids)

        if not ids or len(set(ids)) != len(ids):
            raise ValueError('Expected one unique sample ID per volume')

        with self._prepared(volumes, len(ids)) as prepared:
            mean = torch.zeros(self.shape, dtype=self.dtype, device=self.device)

            for batch in prepared.batches(self.batch_size):
                batch_tensor = torch.as_tensor(
                    batch, dtype=self.dtype, device=self.device,
                )

                for volume in batch_tensor:
                    mean += volume

            self.mean = (mean / len(ids)).cpu().numpy()
            model = TorchMPCA(
                ranks=self.ranks,
                projection_mode=self.plane,
                max_iter=self.max_iter,
                dtype=self.dtype,
                device=self.device,
            )
            model.fit_batches(lambda: self._centered(prepared), len(ids), self.shape)

        self.model, self.train_ids = model, ids
        return self

    def transform_prepared(self, prepared):
        if self.model is None:
            raise RuntimeError('Pipeline must be fitted on training data first')

        for batch in self.model.transform_batches(self._centered(prepared)):
            yield batch.detach().cpu().numpy()

    def transform(self, volumes):
        if self.model is None:
            raise RuntimeError('Pipeline must be fitted on training data first')

        mean = torch.as_tensor(self.mean, dtype=self.dtype, device=self.device)

        def batches():
            for volume in volumes:
                values = prepare_volume(
                    volume, self.shape, self.dtype, self.device,
                )
                tensor = torch.as_tensor(
                    values[None], dtype=self.dtype, device=self.device,
                )
                yield tensor - mean

        return np.concatenate(
            [
                batch.detach().cpu().numpy()

                for batch in self.model.transform_batches(batches)
            ]
        )

    def save(self, directory):
        if self.model is None:
            raise RuntimeError('Pipeline is not fitted')

        directory = Path(directory)
        directory.mkdir(parents=True, exist_ok=False)
        self.model.save(directory / 'mpca.npz')
        np.save(directory / 'mean.npy', self.mean, allow_pickle=False)
        (directory / 'metadata.json').write_text(json.dumps({
            'version': 5,
            'backend': 'torch',
            'interpolation': 'trilinear',
            'align_corners': False,
            'shape': self.shape,
            'ranks': self.ranks,
            'plane': self.plane,
            'max_iter': self.max_iter,
            'dtype': 'fp32' if self.dtype == torch.float32 else 'fp64',
            'device': str(self.device),
            'batch_size': self.batch_size,
            'train_ids': self.train_ids,
        }, indent=2))

    @classmethod
    def load(cls, directory, device=None):
        directory = Path(directory)
        metadata = json.loads((directory / 'metadata.json').read_text())

        version = metadata.pop('version')

        if version not in {3, 4, 5} or metadata.pop('backend') != 'torch':
            raise ValueError(
                'Unsupported preprocessing version; prepare a new Torch cache'
            )

        if (
            metadata.pop('interpolation') != 'trilinear'
            or metadata.pop('align_corners') is not False
        ):
            raise ValueError('Unsupported interpolation settings')

        train_ids = metadata.pop('train_ids')
        saved_kernel = metadata.pop('kernel', 'linear')
        metadata.pop('degree', None)

        if saved_kernel != 'linear':
            raise ValueError('Only linear MPCA caches are supported')
        if device is not None:
            metadata['device'] = device

        result = cls(**metadata)
        result.mean = np.load(directory / 'mean.npy', allow_pickle=False)
        result.model = TorchMPCA(
            ranks=result.ranks,
            projection_mode=result.plane,
            max_iter=result.max_iter,
            dtype=result.dtype,
            device=result.device,
        ).load(directory / 'mpca.npz')
        result.train_ids = tuple(train_ids)
        return result
