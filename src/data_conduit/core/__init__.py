"""Core tools for reading, organising and synchronising experimental data.

Subpackages load on first access. For example, ``core.timestamps`` exposes
timestamp collection without loading the virtual array accessors.
"""

from importlib import import_module
from types import ModuleType

__all__ = [
    "datetime",
    "globaltimes",
    "io",
    "segment",
    "sync",
    "timestamps",
    "utils",
    "virtualarrays",
]


def __getattr__(name: str) -> ModuleType:
    """Load a public subpackage when accessed through core."""
    if name in __all__:
        return import_module(f".{name}", __name__)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


def __dir__() -> list[str]:
    """Include unloaded subpackages in interactive discovery."""
    return sorted(set(globals()).union(__all__))
