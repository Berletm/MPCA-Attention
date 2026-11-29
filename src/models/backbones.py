from functools import partial
from pathlib import Path

from hydra.utils import instantiate
import timm
import torch
from torch import nn


def load_radio_dino(variant, checkpoint_path):
    if variant not in {'tiny', 'small'}:
        raise ValueError(f'Unsupported RadioDINO variant: {variant}')

    model = timm.create_model(
        f'vit_{variant}_patch16_224',
        pretrained=False,
        num_classes=1000,
        norm_layer=partial(nn.LayerNorm, eps=1e-6),
    )
    checkpoint = Path(checkpoint_path)

    if not checkpoint.is_file():
        raise FileNotFoundError(
            f'RadioDINO {variant} weights not found at {checkpoint}. '
            'See docs/BACKBONES.md for download instructions.'
        )

    state_dict = torch.load(
        checkpoint,
        map_location='cpu',
        weights_only=True,
    )
    model.load_state_dict(state_dict, strict=True)

    return model


class DINOv3FeatureExtractor(nn.Module):
    def __init__(self, model):
        super().__init__()
        self.model = model
        self.num_features = 384

    def forward(self, images):
        return self.model(pixel_values=images).pooler_output


def load_dinov3_vits16(model_name, revision, cache_dir, local_files_only=False):
    from huggingface_hub.errors import GatedRepoError
    from transformers import AutoModel

    try:
        model = AutoModel.from_pretrained(
            model_name,
            revision=revision,
            cache_dir=cache_dir,
            local_files_only=local_files_only,
        )
    except GatedRepoError as error:
        raise RuntimeError(
            'DINOv3 ViT-S/16 weights require access to the gated Hugging Face '
            'repository. The account must be approved for the model repository; '
            'after approval, verify `hf auth whoami` and retry.'
        ) from error

    return DINOv3FeatureExtractor(model)


def build_backbone(config):
    model = instantiate(
        config['network'],
        _execution_whitelist_=(
            'torchvision.models.*',
            'src.models.backbones.*',
            'timm.models.vision_transformer.*',
            'transformers.models.dinov3.*',
        ),
    )

    classifier_path = config.get('classifier')

    if classifier_path:
        classifier = model.get_submodule(classifier_path)
        feature_dim = classifier.in_features
        model.set_submodule(classifier_path, nn.Identity())
    else:
        feature_dim = config.get('feature_dim', getattr(model, 'num_features', None))

    if feature_dim is None:
        raise ValueError('A backbone must define a classifier or feature_dim')

    for parameter in model.parameters():
        parameter.requires_grad = False

    for layer in config['trainable_layers']:
        for parameter in model.get_submodule(layer).parameters():
            parameter.requires_grad = True

    return model, feature_dim
