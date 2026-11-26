"""Modality Forcing for joint depth + 3D-track generation (Duisterhof et al., arXiv:2606.13676), adapted
to Track4D's VDM-conditioned JiT.

Recipe: noise EACH modality (depth, track) at an INDEPENDENT timestep during training, with per-modality
timestep conditioning + per-modality decode heads. At inference any permutation falls out of one model by
holding a modality clean (t=0):
  joint  -> denoise both          (depth + track from VDM features)
  d2t    -> hold depth at t=0      -> track conditioned on clean depth
  t2d    -> hold track at t=0      -> depth conditioned on clean track

Model = TrackJointJiT (split_at_layer>0 recommended) given a per-modality timestep pair.
"""
from .schedule import MFScheduleConfig, rollout_timesteps, sample_train_timesteps  # noqa: F401
