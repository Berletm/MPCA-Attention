import numpy as np
import torch
from PIL import Image
from torch.utils.data import Dataset
import torchvision.transforms as tv


def projection_image(values):
    lower, upper = np.percentile(values, (2, 98))
    values = np.clip((values - lower) / (upper - lower), 0, 1)

    if not np.isfinite(values).all():
        raise ValueError('Non-finite projected intensities')

    return Image.fromarray(np.uint8(values * 255))


class ProjectionImages:
    def __init__(self, paths, shape):
        self.paths = tuple(paths)
        self.shape = tuple(shape)

        if (
            len(self.shape) != 4
            or self.shape[0] != len(self.paths)
            or self.shape[-1] != 3
        ):
            raise ValueError('PNG paths must contain aligned RGB projections')

    def __len__(self):
        return len(self.paths)

    def load(self, index):
        with Image.open(self.paths[index]) as image:
            if (
                image.format != 'PNG'
                or image.mode != 'RGB'
                or image.size != (self.shape[2], self.shape[1])
            ):
                raise ValueError(
                    'Cached image is not a PNG RGB projection on the expected grid'
                )

            return image.copy()


class ProjectionDataset(Dataset):
    def __init__(
        self,
        projections,
        labels,
        training=False,
        plane_count=3,
        augmentation=None,
    ):
        labels = np.asarray(labels)

        if labels.ndim != 1 or len(labels) == 0:
            raise ValueError('Expected a nonempty vector of explicit class labels')

        if labels.dtype.kind not in 'iu' or (labels < 0).any():
            raise ValueError('Class labels must be nonnegative integers')

        if plane_count not in (1, 3):
            raise ValueError(
                'Expected one or three projection planes in the experiment'
            )

        if len(projections) != plane_count:
            expected = 'three' if plane_count == 3 else 'one'
            raise ValueError(f'Expected {expected} MRI projection planes')

        for plane in projections:
            if isinstance(plane, ProjectionImages):
                aligned = len(plane) == len(labels)
            else:
                aligned = (
                    plane.ndim == 4
                    and plane.shape[0] == len(labels)
                    and plane.shape[-1] == 3
                )

            if not aligned:
                raise ValueError(
                    'Projection planes and labels must contain aligned RGB samples'
                )

        self.projections, self.labels = projections, labels

        self.training = training
        self.augmentation = augmentation or {}
        cfg = self.augmentation
        resize_interpolation = getattr(
            tv.InterpolationMode,
            str(cfg.get('resize_interpolation', 'bilinear')).upper(),
        )
        self.resize = tv.Resize(
            (224, 224), interpolation=resize_interpolation, antialias=True,
        )
        self.normalize = tv.Normalize([.485, .456, .406], [.229, .224, .225])

        interpolation = getattr(
            tv.InterpolationMode,
            str(cfg.get('interpolation', 'bilinear')).upper(),
        )
        self.affine = tv.RandomAffine(
            degrees=cfg.get('degrees', 5),
            translate=tuple(cfg.get('translate', [0.04, 0.04])),
            scale=tuple(cfg.get('scale', [0.96, 1.04])),
            shear=cfg.get('shear', 3),
            interpolation=interpolation,
            fill=0,
        )
        self.elastic = tv.ElasticTransform(
            alpha=cfg.get('elastic_alpha', 8.0),
            sigma=cfg.get('elastic_sigma', 5.0),
            interpolation=interpolation,
            fill=0,
        )
        self.horizontal_flip = tv.RandomHorizontalFlip(
            p=cfg.get('horizontal_flip_probability', 0.0),
        )
        self.vertical_flip = tv.RandomVerticalFlip(
            p=cfg.get('vertical_flip_probability', 0.0),
        )
        self.color_jitter = tv.ColorJitter(
            brightness=tuple(cfg.get('color_jitter_brightness', [1.0, 1.0])),
            contrast=tuple(cfg.get('color_jitter_contrast', [1.0, 1.0])),
            saturation=0.0,
            hue=0.0,
        )
        self.blur = tv.GaussianBlur(
            kernel_size=3,
            sigma=tuple(cfg.get('blur_sigma', [0.1, 0.5])),
        )

    def transform(self, image):
        values = tv.functional.pil_to_tensor(image).float() / 255.0
        resize_after = self.training and self.augmentation.get(
            'resize_after_augmentation', False,
        )

        if not resize_after:
            values = self.resize(values)
        if self.training:
            cfg = self.augmentation

            if torch.rand(()) < cfg.get('affine_probability', 0.5):
                values = self.affine(values)

            if torch.rand(()) < cfg.get('elastic_probability', 0.15):
                values = self.elastic(values)

            values = self.horizontal_flip(values)
            values = self.vertical_flip(values)

            if torch.rand(()) < cfg.get('color_jitter_probability', 0.0):
                values = self.color_jitter(values)

            if torch.rand(()) < cfg.get('noise_probability', 0.2):
                sigma = cfg.get('noise_std', 0.02)
                values = values + torch.randn_like(values) * sigma

            if torch.rand(()) < cfg.get('blur_probability', 0.15):
                values = self.blur(values)

            if torch.rand(()) < cfg.get('intensity_probability', 0.3):
                brightness = float(torch.empty(()).uniform_(0.95, 1.05))
                contrast = float(torch.empty(()).uniform_(0.95, 1.05))
                gamma = float(torch.empty(()).uniform_(0.95, 1.05))
                values = ((values - 0.5) * contrast + 0.5) * brightness
                values = values.clamp(0, 1).pow(gamma)

            values = values.clamp(0, 1)
        if resize_after:
            values = self.resize(values)
        return self.normalize(values)

    def __len__(self):
        return len(self.labels)

    def __getitem__(self, index):
        inputs = []

        for plane in self.projections:
            if isinstance(plane, ProjectionImages):
                image = plane.load(index)
            else:
                image = projection_image(plane[index])

            inputs.append(self.transform(image))

        return tuple(inputs), int(self.labels[index])
