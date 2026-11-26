"""Static-track wrapper for a processed ScanNet++ root."""

from diffsynth.data.stream3r.dust3r.datasets_cut3r.scannetpp import ScanNetpp_Multi
from diffsynth.data.stream3r.dust3r.datasets_cut3r.static_track_mixin import StaticTrackMixin


class ScanNetpp_Multi_WithStaticTrack(StaticTrackMixin, ScanNetpp_Multi):
    """ScanNet++ with zero-motion tracks derived from its dense geometry."""


__all__ = ["ScanNetpp_Multi_WithStaticTrack"]
