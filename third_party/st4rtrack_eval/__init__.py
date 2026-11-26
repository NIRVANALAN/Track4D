"""
Minimal, self-contained evaluation utilities ported from St4RTrack.

Scope:
- Load TapVid3D-style benchmark `.npz` files used by St4RTrack.
- Compute APD / EPE metrics (global / per-traj / sim3-closed, optional sim3).

This is intentionally lightweight: it avoids training/inference code and only
keeps the metric + IO pieces needed to evaluate saved model predictions.
"""
