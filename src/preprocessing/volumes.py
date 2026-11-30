from pathlib import Path
import shutil

import numpy as np
import torch
from torch.nn import functional as F

from src.preprocessing.mpca_torch import TorchMPCA


def prepare_volume(volume, shape, dtype, device):
    values = torch.as_tensor(np.ascontiguousarray(volume), dtype=dtype, device=device)

    if values.ndim != 3 or not torch.isfinite(values).all():
        raise ValueError('Expected finite 3D MRI')

    image = F.interpolate(
        values[None, None],
        size=tuple(shape),
        mode='trilinear',
        align_corners=False,
    )[0, 0]
    limits = torch.quantile(image.reshape(-1), image.new_tensor([0.02, 0.98]))
    low, high = limits.unbind()

    if high <= low:
        raise ValueError('Degenerate intensity range')

    return ((image - low) / (high - low)).clamp_(0, 1).cpu().numpy()


class PreparedVolumes:
    def __init__(self, volumes, count, shape, directory, dtype='fp64', device='cpu'):
        if count < 1:
            raise ValueError('Empty MRI collection')

        self.shape = tuple(shape)
        self.dtype = TorchMPCA._resolve_dtype(dtype)
        self.device = torch.device(device)
        self.count = count
        self.path = Path(directory) / 'prepared.npy'
        self.path.parent.mkdir(parents=True, exist_ok=True)

        if self.path.exists():
            raise FileExistsError(self.path)

        numpy_dtype = np.float32 if self.dtype == torch.float32 else np.float64
        required_bytes = (
            count
            * int(np.prod(self.shape))
            * np.dtype(numpy_dtype).itemsize
        )

        if shutil.disk_usage(self.path.parent).free < required_bytes + 256 * 1024 ** 2:
            raise OSError('Insufficient scratch disk space for prepared MRI volumes')
        values = np.lib.format.open_memmap(
            self.path, mode='w+', dtype=numpy_dtype, shape=(count, *self.shape),
        )
        values.flush()
        values._mmap.close()
        seen = 0

        for volume in volumes:
            if seen >= count:
                raise ValueError('More MRI volumes than sample IDs')

            image = prepare_volume(volume, self.shape, self.dtype, self.device)
            values = np.load(self.path, mmap_mode='r+', allow_pickle=False)
            try:
                values[seen] = image
                values.flush()
            finally:
                values._mmap.close()
            seen += 1

        if seen != count:
            raise ValueError('Fewer MRI volumes than sample IDs')

    def __len__(self):
        return self.count

    def batches(self, batch_size):
        for start in range(0, self.count, batch_size):
            values = np.load(self.path, mmap_mode='r', allow_pickle=False)
            try:
                batch = np.array(values[start:start + batch_size], copy=True)
            finally:
                values._mmap.close()

            yield batch
