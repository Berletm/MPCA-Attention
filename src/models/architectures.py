import torch
import torch.nn as nn

from src.models.backbones import build_backbone


def _build_classifier_head(
    input_dim: int,
    num_classes: int,
    hidden_dims: list[int],
    dropout: float,
    batch_norm: bool,
) -> nn.Sequential:
    if not 0 <= dropout < 1:
        raise ValueError("Classifier dropout must be in the range [0, 1)")

    if any(not isinstance(width, int) or width < 1 for width in hidden_dims):
        raise ValueError("Classifier hidden dimensions must be positive integers")

    layers = []
    current_dim = input_dim

    for width in hidden_dims:
        layers.append(nn.Linear(current_dim, width))

        if batch_norm:
            layers.append(nn.BatchNorm1d(width))

        layers.append(nn.ReLU())

        if dropout:
            layers.append(nn.Dropout(dropout))

        current_dim = width

    layers.append(nn.Linear(current_dim, num_classes))

    return nn.Sequential(*layers)


class Baseline(nn.Module):
    def __init__(
        self,
        base_model: dict,
        num_classes: int,
        hidden_dim: int,
        device: str = "cuda",
        head_hidden_dims: list[int] | None = None,
        head_dropout: float = 0.3,
        head_batch_norm: bool = False,
    ):
        super().__init__()

        self.model_ax, self.feature_dim = build_backbone(base_model)
        self.model_front, _ = build_backbone(base_model)
        self.model_sag, _ = build_backbone(base_model)

        self.num_classes = num_classes
        self.head_hidden_dims = (
            list(head_hidden_dims) if head_hidden_dims is not None else [hidden_dim]
        )
        self.head_dropout = head_dropout
        self.head_batch_norm = head_batch_norm
        self.clf_head = self._make_classifier_head(self.feature_dim)
        self.to(device)

    def _make_classifier_head(self, input_dim: int) -> nn.Sequential:
        return _build_classifier_head(
            input_dim=input_dim,
            num_classes=self.num_classes,
            hidden_dims=self.head_hidden_dims,
            dropout=self.head_dropout,
            batch_norm=self.head_batch_norm,
        )

    def _set_classifier_input_dim(self, input_dim: int, device: str) -> None:
        self.clf_head = self._make_classifier_head(input_dim).to(device)

    def forward(self, x) -> torch.Tensor:
        raise NotImplementedError

    def _branch_features(self, ax, front, sag):
        return (
            self.model_ax(ax),
            self.model_front(front),
            self.model_sag(sag),
        )


class MultiBranchAttention(Baseline):
    def __init__(
        self,
        base_model,
        hidden_dim,
        num_classes,
        attention_dim,
        attention_heads,
        aggregation="mean",
        device="cuda",
    ):
        super().__init__(
            base_model,
            num_classes,
            hidden_dim,
            device=device,
            head_hidden_dims=[hidden_dim],
            head_dropout=0.3,
            head_batch_norm=False,
        )
        self.aggregation = aggregation
        self.attention_dim = attention_dim
        self.attention_heads = attention_heads

        if aggregation == "cat":
            self._set_classifier_input_dim(3 * self.feature_dim, device)
        elif aggregation != "mean":
            raise ValueError("aggregation must be 'mean' or 'cat'")
        self.query_projection = nn.Linear(self.feature_dim, attention_dim)
        self.key_projection = nn.Linear(self.feature_dim, attention_dim)
        self.value_projection = nn.Linear(self.feature_dim, attention_dim)
        self.output_projection = nn.Linear(attention_dim, self.feature_dim)
        self.attention_dropout = nn.Dropout(0.3)
        self.to(device)

    def _attend(self, query, keys):
        batch = query.shape[0]
        head_dim = self.attention_dim // self.attention_heads
        q = self.query_projection(query).view(batch, self.attention_heads, head_dim)
        k = self.key_projection(keys).view(batch, 3, self.attention_heads, head_dim)
        v = self.value_projection(keys).view(batch, 3, self.attention_heads, head_dim)
        weights = torch.einsum('bhd,bkhd->bhk', q, k) / (head_dim ** 0.5)
        weights = self.attention_dropout(weights.softmax(dim=-1))
        output = torch.einsum('bhk,bkhd->bhd', weights, v).reshape(batch, -1)
        return self.output_projection(output) + query

    def forward(self, ax, front, sag):
        ax_features, front_features, sag_features = self._branch_features(
            ax, front, sag,
        )
        stacked = torch.stack((ax_features, front_features, sag_features), dim=1)
        attended = [
            self._attend(feature, stacked)

            for feature in (ax_features, front_features, sag_features)
        ]

        if self.aggregation == "cat":
            features = torch.cat(attended, dim=1)
        else:
            features = (ax_features + front_features + sag_features) / 3
        return self.clf_head(features)


class SingleBranch(Baseline):
    def __init__(
        self,
        base_model,
        num_classes,
        hidden_dim,
        device: str = "cuda",
        head_hidden_dims: list[int] | None = None,
        head_dropout: float = 0.3,
        head_batch_norm: bool = False,
    ) -> None:
        super().__init__(
            base_model,
            num_classes,
            hidden_dim,
            device=device,
            head_hidden_dims=head_hidden_dims,
            head_dropout=head_dropout,
            head_batch_norm=head_batch_norm,
        )
        del self.model_front, self.model_sag

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        features = self.model_ax(x)

        return self.clf_head(features)


class MultiBranchConcat(Baseline):
    def __init__(
        self,
        base_model,
        num_classes,
        hidden_dim,
        device: str = "cuda",
        head_hidden_dims: list[int] | None = None,
        head_dropout: float = 0.3,
        head_batch_norm: bool = False,
    ) -> None:
        super().__init__(
            base_model,
            num_classes,
            hidden_dim,
            device=device,
            head_hidden_dims=head_hidden_dims,
            head_dropout=head_dropout,
            head_batch_norm=head_batch_norm,
        )
        self._set_classifier_input_dim(3 * self.feature_dim, device)

    def forward(
        self,
        ax: torch.Tensor,
        front: torch.Tensor,
        sag: torch.Tensor,
    ) -> torch.Tensor:
        ax_features, front_features, sag_features = self._branch_features(
            ax, front, sag,
        )

        features = torch.cat([ax_features, front_features, sag_features], dim=1)

        return self.clf_head(features)


class MultiBranchMean(Baseline):
    def __init__(
        self,
        base_model,
        num_classes,
        hidden_dim,
        device: str = "cuda",
        head_hidden_dims: list[int] | None = None,
        head_dropout: float = 0.3,
        head_batch_norm: bool = False,
    ) -> None:
        super().__init__(
            base_model,
            num_classes,
            hidden_dim,
            device=device,
            head_hidden_dims=head_hidden_dims,
            head_dropout=head_dropout,
            head_batch_norm=head_batch_norm,
        )

    def forward(
        self,
        ax: torch.Tensor,
        front: torch.Tensor,
        sag: torch.Tensor,
    ) -> torch.Tensor:
        ax_features, front_features, sag_features = self._branch_features(
            ax, front, sag,
        )

        features = (ax_features + front_features + sag_features) / 3.0

        return self.clf_head(features)
