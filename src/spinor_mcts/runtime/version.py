"""Version lookup that works from both source trees and installed wheels."""

from importlib.metadata import PackageNotFoundError, version


_FALLBACK_VERSION = "0.1.0.dev0"


try:
    __version__ = version("spinor-mcts")
except PackageNotFoundError:
    __version__ = _FALLBACK_VERSION


def version_payload() -> dict[str, str]:
    """Return stable machine-readable version metadata."""

    return {"package": "spinor-mcts", "version": __version__}

