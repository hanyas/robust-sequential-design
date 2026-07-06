"""History-conditioned proposal modules and their training routines.

The MH kernels that *consume* these proposals live in ``rsed.inference``
(``LearnedIndependenceKernel`` in ``imh``, ``LearnedRandomWalkKernel`` in
``rwmh``), keeping this package a dependency-free leaf of neural proposal
modules.
"""

from .custom import make_cov_proposal
from .custom import make_iso_proposal
from .flow import HistoryFlowProposal
from .gauss import HistoryGaussProposal
from .training import pretrain_history_flow_proposal
from .training import pretrain_history_gauss_proposal
from .training import pretrain_history_proposal
from .training import train_history_flow_proposal
from .training import train_history_gauss_proposal
from .training import train_history_gauss_step
from .training import train_history_proposal
from .types import HistoryProposal

__all__ = [
    "HistoryFlowProposal",
    "HistoryGaussProposal",
    "HistoryProposal",
    "make_cov_proposal",
    "make_iso_proposal",
    "pretrain_history_flow_proposal",
    "pretrain_history_gauss_proposal",
    "pretrain_history_proposal",
    "train_history_flow_proposal",
    "train_history_gauss_proposal",
    "train_history_gauss_step",
    "train_history_proposal",
]
