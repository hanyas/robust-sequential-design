"""Public API of the critic package."""

from robayesed.critic.head import CriticHead
from robayesed.critic.pooling import PoolingCriticEnsemble
from robayesed.critic.pooling import create_pooling_critic_ensemble

__all__ = [
    "CriticHead",
    "PoolingCriticEnsemble",
    "create_pooling_critic_ensemble",
]

Critic = PoolingCriticEnsemble
