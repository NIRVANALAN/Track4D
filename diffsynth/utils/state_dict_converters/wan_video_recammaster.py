import re


def WanVideoReCamMasterStateDictConverter(
    state_dict,
    *,
    pose_encoder_name: str = "camera_pose_encoder",
    projector_name: str = "camera_projector",
):
    """
    Convert ReCamMaster official checkpoint keys to DiffSynth naming.

    ReCamMaster (official) uses:
      - blocks.*.cam_encoder (Linear(12 -> dim))
      - blocks.*.projector (Linear(dim -> dim))

    DiffSynth expects:
      - blocks.*.camera_pose_encoder (Linear(pose_dim -> dim)) for rt_projector mode
      - blocks.*.camera_projector (Linear(dim -> dim))
    """
    projector_pat = re.compile(r"^blocks\.(\d+)\.projector\.(weight|bias)$")
    cam_encoder_pat = re.compile(r"^blocks\.(\d+)\.cam_encoder\.(weight|bias)$")

    converted = {}
    for name, param in state_dict.items():
        match = projector_pat.match(name)
        if match is not None:
            block_id, suffix = match.groups()
            converted[f"blocks.{block_id}.{projector_name}.{suffix}"] = param
            continue

        match = cam_encoder_pat.match(name)
        if match is not None:
            block_id, suffix = match.groups()
            converted[f"blocks.{block_id}.{pose_encoder_name}.{suffix}"] = param
            continue

        converted[name] = param

    return converted
