"""Pooling policy and critic builders configured from a study's ``policy`` and ``critic`` sections."""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any

from distrax import Block
from flax import nnx

from robayesed.critic import CriticHead
from robayesed.critic import PoolingCriticEnsemble
from robayesed.critic import create_pooling_critic_ensemble
from robayesed.policy import MLP
from robayesed.policy import GaussPoolingPolicy
from robayesed.policy import MultiHeadGaussDecoder
from robayesed.policy import PairTokenizer
from robayesed.policy import PoolingEncoder
from robayesed.policy import Tanh


def pooling_encoder(settings: Mapping[str, Any], model, *, rngs: nnx.Rngs) -> PoolingEncoder:
    """Build a pooled encoder over (observation, design) pairs.

    Args:
        settings: Mapping[str, Any]
            Section with ``encoder_hidden`` and ``encoder_pooling``.
        model
            Model providing ``obs_dim``, ``design_dim`` and ``normalizer``.
        rngs: nnx.Rngs
            Parameter RNG keys.

    Returns:
        PoolingEncoder
            Encoder over the history's (observation, design) pairs.
    """
    return PoolingEncoder(
        tokenizer=PairTokenizer(obs_dim=model.obs_dim, design_dim=model.design_dim, normalizer=model.normalizer),
        hidden_dim=settings["encoder_hidden"],
        pooling_dim=settings["encoder_pooling"],
        rngs=rngs,
    )


def build_policy(settings: Mapping[str, Any], model, *, rngs: nnx.Rngs) -> GaussPoolingPolicy:
    """Build a tanh-squashed Gaussian pooling policy.

    Args:
        settings: Mapping[str, Any]
            The ``policy`` section: encoder and head widths and the log-std bounds.
        model
            Model providing ``obs_dim``, ``design_dim`` and ``normalizer``.
        rngs: nnx.Rngs
            Parameter RNG keys.

    Returns:
        GaussPoolingPolicy
            Untrained policy.
    """
    return GaussPoolingPolicy(
        encoder=pooling_encoder(settings, model, rngs=rngs),
        decoder=MultiHeadGaussDecoder(
            input_dim=settings["encoder_pooling"] + model.obs_dim + model.design_dim,
            hidden_dim=settings["head_hidden"],
            output_dim=model.design_dim,
            init_log_std=settings["init_log_std"],
            min_log_std=settings["min_log_std"],
            max_log_std=settings["max_log_std"],
            rngs=rngs,
        ),
        bijector=Block(Tanh(), ndims=1),
    )


def build_critics(settings: Mapping[str, Any], model, *, rngs: nnx.Rngs) -> PoolingCriticEnsemble:
    """Build the critic ensemble, consuming the caller's RNG stream after the policy.

    Args:
        settings: Mapping[str, Any]
            The ``critic`` section: encoder and head widths and the ensemble size.
        model
            Model providing ``obs_dim``, ``design_dim`` and ``normalizer``.
        rngs: nnx.Rngs
            Parameter RNG keys, shared with the policy.

    Returns:
        PoolingCriticEnsemble
            Ensemble of pooling critics.
    """
    return create_pooling_critic_ensemble(
        encoder_factory=lambda rngs: pooling_encoder(settings, model, rngs=rngs),
        head_factory=lambda rngs: CriticHead(
            decoder=MLP(
                input_dim=settings["encoder_pooling"] + model.obs_dim + 2 * model.design_dim,
                hidden_dim=settings["head_hidden"],
                output_dim=1,
                rngs=rngs,
            )
        ),
        num_heads=settings["ensemble_size"],
        rngs=rngs,
    )
