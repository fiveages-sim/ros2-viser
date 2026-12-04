"""ROS2 Viser - Robot visualization using Viser for ROS2 robots.

Heavy dependencies (viser, yourdfpy, rclpy) are imported lazily so the launch
entry point can start the Viser server before they load; ``from ros2_viser
import ROS2ViserVisualizer`` still works unchanged.
"""

from importlib import import_module
from typing import TYPE_CHECKING

if TYPE_CHECKING:  # pragma: no cover - typing only
    from .config import ROS2ViserConfig
    from .visualizer import ROS2ViserVisualizer

__all__ = ["ROS2ViserVisualizer", "ROS2ViserConfig"]
__version__ = "0.1.0"

_LAZY_EXPORTS = {
    "ROS2ViserVisualizer": ".visualizer",
    "ROS2ViserConfig": ".config",
}


def __getattr__(name: str):
    module_name = _LAZY_EXPORTS.get(name)
    if module_name is None:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
    module = import_module(module_name, __name__)
    return getattr(module, name)
