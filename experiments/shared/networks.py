"""Pooling networks shared by the studies, with independent policy and critic builders."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from typing import Any
from typing import Literal

from distrax import Block
from flax import nnx

from robayesed.critic import CriticHead
from robayesed.critic import create_pooling_critic_ensemble
from robayesed.policy import MLP
from robayesed.policy import GaussPoolingPolicy
from robayesed.policy import MultiHeadGaussDecoder
from robayesed.policy import PairTokenizer
from robayesed.policy import PoolingEncoder
from robayesed.policy import Tanh
from robayesed.policy import TransitionTokenizer

TokenizerKind = Literal["pair", "transition"]


@dataclass(frozen=True)
class PolicySettings:
    """Architecture and action-scale settings for a Gaussian pooling policy."""

    encoder_hidden: list[int]
    encoder_pooling: int
    head_hidden: list[int]
    init_log_std: float
    min_log_std: float
    max_log_std: float


@dataclass(frozen=True)
class CriticSettings:
    """Architecture settings for a pooling critic ensemble."""

    encoder_hidden: list[int]
    encoder_pooling: int
    head_hidden: list[int]
    ensemble_size: int


def pooling_encoder(settings: PolicySettings | CriticSettings, model, *, tokenizer: TokenizerKind, rngs: nnx.Rngs):
    """Build an encoder using the study's explicit history convention."""
    tokenizers = {"pair": PairTokenizer, "transition": TransitionTokenizer}
    return PoolingEncoder(
        tokenizer=tokenizers[tokenizer](
            obs_dim=model.obs_dim, design_dim=model.design_dim, normalizer=model.normalizer
        ),
        hidden_dim=settings.encoder_hidden,
        pooling_dim=settings.encoder_pooling,
        rngs=rngs,
    )


def build_policy(settings: PolicySettings, model, *, tokenizer: TokenizerKind, rngs: nnx.Rngs) -> GaussPoolingPolicy:
    """Build a policy without constructing training state or critics."""
    return GaussPoolingPolicy(
        encoder=pooling_encoder(settings, model, tokenizer=tokenizer, rngs=rngs),
        decoder=MultiHeadGaussDecoder(
            input_dim=settings.encoder_pooling + model.obs_dim + model.design_dim,
            hidden_dim=settings.head_hidden,
            output_dim=model.design_dim,
            init_log_std=settings.init_log_std,
            min_log_std=settings.min_log_std,
            max_log_std=settings.max_log_std,
            rngs=rngs,
        ),
        bijector=Block(Tanh(), ndims=1),
    )


def build_critics(settings: CriticSettings, model, *, tokenizer: TokenizerKind, rngs: nnx.Rngs):
    """Build critics, consuming the caller's RNG stream after policy initialization."""
    return create_pooling_critic_ensemble(
        encoder_factory=lambda rngs: pooling_encoder(settings, model, tokenizer=tokenizer, rngs=rngs),
        head_factory=lambda rngs: CriticHead(
            decoder=MLP(
                input_dim=settings.encoder_pooling + model.obs_dim + 2 * model.design_dim,
                hidden_dim=settings.head_hidden,
                output_dim=1,
                rngs=rngs,
            )
        ),
        num_heads=settings.ensemble_size,
        rngs=rngs,
    )


def policy_settings(values: Mapping[str, Any], *, prefix: str = "") -> PolicySettings:
    """Read architecture fields, including historical prefixed checkpoint keys."""
    return PolicySettings(**{name: values[prefix + name] for name in PolicySettings.__dataclass_fields__})


def critic_settings(values: Mapping[str, Any], *, prefix: str = "") -> CriticSettings:
    """Read critic architecture fields from one configuration section."""
    return CriticSettings(**{name: values[prefix + name] for name in CriticSettings.__dataclass_fields__})
