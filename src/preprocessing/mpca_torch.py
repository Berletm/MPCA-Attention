from collections.abc import Callable, Iterable, Iterator

import numpy as np
import torch


class TorchMPCA:
    def __init__(
        self,
        ranks: tuple[int, int, int],
        projection_mode: str = 'axial',
        max_iter: int = 15,
        tol: float = 1e-6,
        kernel: str = 'linear',
        degree: int = 2,
        dtype: str | torch.dtype = 'float64',
        device: str | torch.device = 'cpu',
    ):
        if projection_mode not in {'axial', 'frontal', 'sagital', 'full'}:
            raise ValueError(f'Unsupported projection mode: {projection_mode}')

        self.dtype = self._resolve_dtype(dtype)
        self.device = torch.device(device)

        if self.device.type == 'cuda' and not torch.cuda.is_available():
            raise RuntimeError('CUDA was requested but is unavailable')

        self.ranks = tuple(int(rank) for rank in ranks)

        if len(self.ranks) != 3 or any(rank < 1 for rank in self.ranks):
            raise ValueError('Expected three positive MPCA ranks')

        self.projection_mode = projection_mode
        self.max_iter = int(max_iter)
        self.tol = float(tol)

        if kernel not in {'linear', 'poly', 'sigmoid', 'rbf', 'cosine'}:
            raise ValueError(f'Unsupported MPCA kernel: {kernel}')

        self.kernel = kernel
        self.degree = int(degree)

        if self.degree < 1:
            raise ValueError('Polynomial kernel degree must be positive')

        if self.max_iter < 1 or self.tol < 0:
            raise ValueError('Expected positive max_iter and nonnegative tolerance')

        self.bases = None
        self.eigenvalues = None
        self.orig_shape = None
        self.initialized = False
        self.iterations = 0

    @staticmethod
    def _resolve_dtype(dtype: str | torch.dtype) -> torch.dtype:
        if dtype in {'fp32', 'float32', torch.float32}:
            return torch.float32
        if dtype in {'fp64', 'float64', torch.float64}:
            return torch.float64
        raise ValueError('dtype must be fp32/float32 or fp64/float64')

    def _tensor(self, value) -> torch.Tensor:
        return torch.as_tensor(value, dtype=self.dtype, device=self.device)

    @staticmethod
    def _unfold(volume: torch.Tensor, mode: int) -> torch.Tensor:
        return volume.movedim(mode, 0).reshape(volume.shape[mode], -1)

    @staticmethod
    def _fold(matrix: torch.Tensor, mode: int, shape: tuple[int, ...]) -> torch.Tensor:
        moved_shape = list(shape)
        moved_shape.insert(0, moved_shape.pop(mode))
        return matrix.reshape(moved_shape).movedim(0, mode)

    @classmethod
    def _mode_product(
        cls,
        volume: torch.Tensor,
        matrix: torch.Tensor,
        mode: int,
    ) -> torch.Tensor:

        result = matrix @ cls._unfold(volume, mode)
        shape = list(volume.shape)
        shape[mode] = matrix.shape[0]

        return cls._fold(result, mode, tuple(shape))

    def _kernel_matrix(self, rows: torch.Tensor) -> torch.Tensor:
        dots = rows @ rows.T

        if self.kernel == 'linear':
            return dots

        if self.kernel == 'poly':
            return (dots + 1).pow(self.degree)

        if self.kernel == 'sigmoid':
            return torch.tanh(dots)

        if self.kernel == 'rbf':
            squared_norms = rows.square().sum(dim=1)
            distances = squared_norms[:, None] + squared_norms[None, :] - 2 * dots

            return torch.exp(-distances.clamp_min(0))

        norms = torch.linalg.vector_norm(rows, dim=1).clamp_min(1e-10)
        
        return dots / (norms[:, None] * norms[None, :])

    def _validate_batches(
        self,
        batches: Callable[[], Iterable[torch.Tensor]],
        n_samples: int,
        volume_shape: tuple[int, int, int],
    ) -> None:
        if n_samples < 1 or len(volume_shape) != 3:
            raise ValueError('Expected a non-empty dataset of 3D volumes')

        seen = 0
        for batch in batches():
            tensor = self._tensor(batch)

            if tensor.ndim != 4 or tuple(tensor.shape[1:]) != tuple(volume_shape):
                raise ValueError('Batches must have shape (batch, X, Y, Z)')

            if not torch.isfinite(tensor).all():
                raise ValueError('MPCA input contains non-finite values')
            seen += tensor.shape[0]

        if seen != n_samples:
            raise ValueError(f'Expected {n_samples} samples, received {seen}')

    def fit_batches(
        self,
        batches: Callable[[], Iterable[torch.Tensor]],
        n_samples: int,
        volume_shape: tuple[int, int, int],
    ):
        self._validate_batches(batches, n_samples, volume_shape)
        shape = tuple(volume_shape)
        if any(rank > dim for rank, dim in zip(self.ranks, shape, strict=True)):
            raise ValueError('MPCA ranks cannot exceed input dimensions')

        bases = [
            torch.eye(dim, dtype=self.dtype, device=self.device)[:, :rank]
            for dim, rank in zip(shape, self.ranks, strict=True)
        ]
        eigenvalue_sets = [None, None, None]

        previous_variance = -1.0
        self.iterations = 0

        for iteration in range(1, self.max_iter + 1):
            for mode in range(3):
                others = [index for index in range(3) if index != mode]
                covariance = torch.zeros(
                    (shape[mode], shape[mode]), dtype=self.dtype, device=self.device,
                )

                for batch in batches():
                    for volume in self._tensor(batch):
                        projected = volume

                        for other in others:
                            projected = self._mode_product(projected, bases[other].T, other)

                        unfolded = self._unfold(projected, mode)
                        covariance += self._kernel_matrix(unfolded)

                eigenvalues, eigenvectors = torch.linalg.eigh(covariance)
                order = torch.argsort(eigenvalues, descending=True)
                order = order[: self.ranks[mode]]
                bases[mode] = eigenvectors[:, order]
                eigenvalue_sets[mode] = eigenvalues[order]

            preserved_variance = torch.zeros((), dtype=self.dtype, device=self.device)

            for batch in batches():
                for volume in self._tensor(batch):
                    projected = volume

                    for mode in range(3):
                        projected = self._mode_product(projected, bases[mode].T, mode)

                    preserved_variance += projected.square().sum()

            self.iterations = iteration

            if abs(preserved_variance.item() - previous_variance) < self.tol:
                break

            previous_variance = preserved_variance.item()

        self.bases = bases
        self.eigenvalues = eigenvalue_sets
        self.orig_shape = shape
        self.initialized = True
        return self

    def transform_batches(
        self,
        batches: Iterable[torch.Tensor] | Callable[[], Iterable[torch.Tensor]],
    ) -> Iterator[torch.Tensor]:
        if not self.initialized:
            raise RuntimeError('Model should be fitted first')

        if self.projection_mode == 'axial':
            modes = (0,)
        elif self.projection_mode == 'frontal':
            modes = (1,)
        elif self.projection_mode == 'sagital':
            modes = (2,)
        else:
            modes = (0, 1, 2)

        source = batches() if callable(batches) else batches

        for batch in source:
            values = self._tensor(batch)
            if values.ndim != 4 or tuple(values.shape[1:]) != self.orig_shape:
                raise ValueError('Transform batches do not match fitted volume shape')

            if values.shape[0] == 0:
                raise RuntimeError('stack expects a non-empty TensorList')

            projected = values
            for mode in modes:
                axis = mode + 1
                unfolded = projected.movedim(axis, 1)
                contracted = self.bases[mode].T @ unfolded.flatten(2)
                projected = contracted.reshape(
                    unfolded.shape[0], contracted.shape[1], *unfolded.shape[2:]
                ).movedim(1, axis)

            yield projected.contiguous()

    def save(self, path):
        if not self.initialized:
            raise RuntimeError('Model should be fitted first')

        np.savez_compressed(
            path,
            **{f'basis_{mode}': basis.detach().cpu().numpy() for mode, basis in enumerate(self.bases)},
            **{f'eigenvalues_{mode}': values.detach().cpu().numpy() for mode, values in enumerate(self.eigenvalues)},
            ranks=self.ranks,
            orig_shape=self.orig_shape,
            projection_mode=self.projection_mode,
            kernel=self.kernel,
            degree=self.degree,
            iterations=self.iterations,
        )

    def load(self, path):
        with np.load(path, allow_pickle=False) as state:
            if tuple(state['ranks']) != self.ranks or str(state['projection_mode']) != self.projection_mode:
                raise ValueError('Saved MPCA parameters do not match the requested model')

            saved_kernel = str(state['kernel']) if 'kernel' in state else 'linear'
            saved_degree = int(state['degree']) if 'degree' in state else 2
            if (saved_kernel, saved_degree) != (self.kernel, self.degree):
                raise ValueError('Saved MPCA kernel does not match the requested model')

            self.orig_shape = tuple(int(dim) for dim in state['orig_shape'])
            self.bases = [self._tensor(state[f'basis_{mode}']) for mode in range(3)]
            self.eigenvalues = [self._tensor(state[f'eigenvalues_{mode}']) for mode in range(3)]
            self.iterations = int(state['iterations'])
            self.initialized = True

        return self
