"""MotorNet environments for embodied multitask learning."""

from .cclk_curved_reach import CClkCurvedReach
from .cclk_cycle import CClkCycle
from .clk_curved_reach import ClkCurvedReach
from .clk_cycle import ClkCycle
from .figure_eight import Figure8
from .inv_figure_eight import InvFigure8
from .inv_sinusoid import InvSinusoid
from .reach import Reach
from .reach_back import ReachBack
from .sinusoid import Sinusoid

__all__ = [
    "CClkCurvedReach",
    "CClkCycle",
    "ClkCurvedReach",
    "ClkCycle",
    "Figure8",
    "InvFigure8",
    "InvSinusoid",
    "Reach",
    "ReachBack",
    "Sinusoid",
]
