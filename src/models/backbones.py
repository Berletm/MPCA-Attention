from hydra.utils import instantiate
from torch import nn


def build_backbone(config):
    model = instantiate(
        config['network'],
        _execution_whitelist_=('torchvision.models.*',),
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
