import torch
import torch.nn as nn
import torch.nn.functional as F

from src.models.backbones import build_backbone

torch.manual_seed(0)


class _SwiGLUBlock(nn.Module):
    def __init__(self, input_dim: int, hidden_dim: int):
        super().__init__()

        self.gate_projection = nn.Linear(input_dim, hidden_dim)
        self.value_projection = nn.Linear(input_dim, hidden_dim)
        self.output_projection = nn.Linear(hidden_dim, hidden_dim)

    def forward(self, inputs: torch.Tensor) -> torch.Tensor:
        gated = F.silu(self.gate_projection(inputs)) * self.value_projection(inputs)

        return self.output_projection(gated)


def _build_classifier_head(
    input_dim: int,
    num_classes: int,
    hidden_dims: list[int],
    activation: str,
    dropout: float,
    batch_norm: bool,
    head_type: str = "mlp",
) -> nn.Sequential:
    activations = {
        "relu": nn.ReLU,
        "gelu": nn.GELU,
        "silu": nn.SiLU,
        "elu": nn.ELU,
    }

    if head_type not in {"mlp", "swiglu"}:
        raise ValueError("Classifier head_type must be 'mlp' or 'swiglu'")

    if activation not in activations:
        allowed = ", ".join(activations)
        raise ValueError(
            f"Unsupported classifier activation {activation!r}; choose from {allowed}"
        )

    if head_type == "swiglu" and activation != "silu":
        raise ValueError(
            "SwiGLU uses SiLU internally; set head_activation=silu when head_type=swiglu"
        )

    if head_type == "swiglu" and not hidden_dims:
        raise ValueError("SwiGLU requires at least one hidden dimension")

    if not 0 <= dropout < 1:
        raise ValueError("Classifier dropout must be in the range [0, 1)")

    if any(not isinstance(width, int) or width < 1 for width in hidden_dims):
        raise ValueError("Classifier hidden dimensions must be positive integers")

    layers = []
    current_dim = input_dim

    for width in hidden_dims:
        if head_type == "mlp":
            layers.append(nn.Linear(current_dim, width))

            if batch_norm:
                layers.append(nn.BatchNorm1d(width))

            layers.append(activations[activation]())
        else:
            layers.append(_SwiGLUBlock(current_dim, width))

            if batch_norm:
                layers.append(nn.BatchNorm1d(width))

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
        head_activation: str = "relu",
        head_dropout: float = 0.3,
        head_batch_norm: bool = False,
        head_type: str = "mlp",
        shared_backbone: bool = False,
    ):
        super().__init__()

        self.model_ax, self.feature_dim = build_backbone(base_model)
        if shared_backbone:
            self.model_front = self.model_ax
            self.model_sag = self.model_ax
        else:
            self.model_front, _ = build_backbone(base_model)
            self.model_sag, _ = build_backbone(base_model)

        self.num_classes = num_classes
        self.head_hidden_dims = (
            list(head_hidden_dims) if head_hidden_dims is not None else [hidden_dim]
        )
        self.head_activation = head_activation
        self.head_dropout = head_dropout
        self.head_batch_norm = head_batch_norm
        self.head_type = head_type
        self.clf_head = self._make_classifier_head(self.feature_dim)
        self.to(device)

    def _make_classifier_head(self, input_dim: int) -> nn.Sequential:
        return _build_classifier_head(
            input_dim=input_dim,
            num_classes=self.num_classes,
            hidden_dims=self.head_hidden_dims,
            activation=self.head_activation,
            dropout=self.head_dropout,
            batch_norm=self.head_batch_norm,
            head_type=self.head_type,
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
        base_model: dict,
        hidden_dim: int,
        num_classes: int,
        attention_dim: int,
        attention_heads: int,
        num_queries: int = 4,
        return_attention_scores: bool = False,
        device: str = "cuda",
        head_hidden_dims: list[int] | None = None,
        head_activation: str = "relu",
        head_dropout: float = 0.3,
        head_batch_norm: bool = False,
        head_type: str = "mlp",
        shared_backbone: bool = False,
        query_mode: str = "learned",
    ):
        super().__init__(
            base_model,
            num_classes,
            hidden_dim,
            device=device,
            head_hidden_dims=head_hidden_dims,
            head_activation=head_activation,
            head_dropout=head_dropout,
            head_batch_norm=head_batch_norm,
            head_type=head_type,
            shared_backbone=shared_backbone,
        )

        if query_mode not in {"learned", "axial"}:
            raise ValueError("query_mode must be 'learned' or 'axial'")

        if query_mode == "learned" and num_queries < 1:
            raise ValueError("num_queries must be positive")

        self._set_classifier_input_dim(attention_dim, device)

        self.return_attention_scores = return_attention_scores
        self.query_mode = query_mode

        self.input_projection = nn.Linear(self.feature_dim, attention_dim)
        query_count = num_queries if query_mode == "learned" else 1
        if query_mode == "learned":
            self.queries = nn.Parameter(torch.empty(1, query_count, attention_dim))
            nn.init.normal_(self.queries, std=0.02)
        else:
            self.register_parameter("queries", None)
        self.multi_head_attention = nn.MultiheadAttention(
            embed_dim=attention_dim,
            num_heads=attention_heads,
            dropout=0.3,
            batch_first=True,
        )
        self.output_projection = nn.Linear(query_count * attention_dim, attention_dim)
        self.to(device)

    def forward(
        self,
        ax: torch.Tensor,
        front: torch.Tensor,
        sag: torch.Tensor,
    ) -> torch.Tensor:
        ax_features, front_features, sag_features = self._branch_features(ax, front, sag)

        features = torch.stack([ax_features, front_features, sag_features], dim=1)

        projected = self.input_projection(features)
        queries = (
            projected[:, :1, :]
            if self.query_mode == "axial"
            else self.queries.expand(projected.size(0), -1, -1)
        )
        output, scores = self.multi_head_attention(
            queries,
            projected,
            projected,
            need_weights=self.return_attention_scores,
            average_attn_weights=False,
        )
        attention_features = self.output_projection(output.flatten(start_dim=1))

        if self.return_attention_scores:
            return self.clf_head(attention_features), tuple(scores.unbind(dim=2))

        return self.clf_head(attention_features)


class LegacyMultiBranchAttention(Baseline):
    """Historical three-branch attention model retained for reproduction runs."""

    def __init__(self, base_model, hidden_dim, num_classes, attention_dim,
                 attention_heads, aggregation="mean", device="cuda", **kwargs):
        super().__init__(
            base_model, num_classes, hidden_dim, device=device,
            head_hidden_dims=[hidden_dim], head_activation="relu",
            head_dropout=0.3, head_batch_norm=False, head_type="mlp",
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
        ax_features, front_features, sag_features = self._branch_features(ax, front, sag)
        stacked = torch.stack((ax_features, front_features, sag_features), dim=1)
        attended = [self._attend(feature, stacked) for feature in (ax_features, front_features, sag_features)]
        if self.aggregation == "cat":
            features = torch.cat(attended, dim=1)
        else:
            # Preserve the historical implementation: mean aggregation used the
            # branch features directly although attention outputs were computed.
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
        head_activation: str = "relu",
        head_dropout: float = 0.3,
        head_batch_norm: bool = False,
        head_type: str = "mlp",
    ) -> None:
        super().__init__(
            base_model,
            num_classes,
            hidden_dim,
            device=device,
            head_hidden_dims=head_hidden_dims,
            head_activation=head_activation,
            head_dropout=head_dropout,
            head_batch_norm=head_batch_norm,
            head_type=head_type,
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
        head_activation: str = "relu",
        head_dropout: float = 0.3,
        head_batch_norm: bool = False,
        head_type: str = "mlp",
        shared_backbone: bool = False,
    ) -> None:
        super().__init__(
            base_model,
            num_classes,
            hidden_dim,
            device=device,
            head_hidden_dims=head_hidden_dims,
            head_activation=head_activation,
            head_dropout=head_dropout,
            head_batch_norm=head_batch_norm,
            head_type=head_type,
            shared_backbone=shared_backbone,
        )
        self._set_classifier_input_dim(3 * self.feature_dim, device)

    def forward(
        self,
        ax: torch.Tensor,
        front: torch.Tensor,
        sag: torch.Tensor,
    ) -> torch.Tensor:
        ax_features, front_features, sag_features = self._branch_features(ax, front, sag)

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
        head_activation: str = "relu",
        head_dropout: float = 0.3,
        head_batch_norm: bool = False,
        head_type: str = "mlp",
    ) -> None:
        super().__init__(
            base_model,
            num_classes,
            hidden_dim,
            device=device,
            head_hidden_dims=head_hidden_dims,
            head_activation=head_activation,
            head_dropout=head_dropout,
            head_batch_norm=head_batch_norm,
            head_type=head_type,
        )

    def forward(
        self,
        ax: torch.Tensor,
        front: torch.Tensor,
        sag: torch.Tensor,
    ) -> torch.Tensor:
        ax_features, front_features, sag_features = self._branch_features(ax, front, sag)

        features = (ax_features + front_features + sag_features) / 3.0

        return self.clf_head(features)
