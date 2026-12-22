"""App-level modes and the single place that maps them onto engine settings."""

from __future__ import annotations

from enum import StrEnum


class Quality(StrEnum):
    QUALITY = "Quality"
    PERFORMANCE = "Performance"


class View(StrEnum):
    PROCESSED = "Processed"
    ORIGINAL = "Original"
    SIDE_BY_SIDE = "Side by side"


def pipeline_settings(mode: Quality) -> dict[str, object]:
    """Engine attributes for a Quality/Performance mode. Change the mapping here only."""
    return {"det_width": 480 if mode == Quality.PERFORMANCE else 640}


def build_pipeline(mode: Quality, device: str = "auto", debug_masks: bool = False):
    """The default engine pipeline configured for ``mode``."""
    from ..pipeline import build_default

    pipe = build_default(device=device, debug_masks=debug_masks)
    apply_mode(pipe, mode)
    return pipe


def apply_mode(pipe, mode: Quality) -> None:
    for key, value in pipeline_settings(mode).items():
        setattr(pipe, key, value)


def ice_for_source(path: str | None, auto_ice: bool):
    """Create an independent tracker for this playback or export session."""
    from ..profiles import load_registered

    if not path:
        return None
    registered = load_registered(path)
    if registered is not None or not auto_ice:
        return registered
    from ..auto_ice import AutoIce

    return AutoIce()
