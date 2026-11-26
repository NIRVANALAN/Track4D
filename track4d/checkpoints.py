"""Canonical public checkpoint identities and integrity metadata."""

from __future__ import annotations

HF_REPO_ID = "yslan/Track4D-2026"

CHECKPOINTS = {
    "mot_recovery1000": {
        "filename": "mot/track4d_mot_wan22_5b_recovery1000.safetensors",
        "bytes": 7_129_090_808,
        "sha256": "adb6584dee2d640c299dc8b9fc84ae1377ad46ba6a977960c55536dd7ca5bc26",
        "base_model": "Wan-AI/Wan2.2-TI2V-5B",
        "trainable_tensor_count": 1475,
        "tensor_groups": {
            "wan_world_lora": 588,
            "motion_expert": 822,
            "omega_dpt": 62,
            "xyz_encoder": 3,
        },
        "validated_backbone": "Wan2.2-TI2V-5B only; Wan2.1-14B and Wan2.2-A14B unsupported",
        "scorer_protocol": "WorldTrack/St4RTrack: query-0-visible trajectories; all 49 observations; one closed Sim3 fit; no per-frame visibility filter; APD thresholds 0.1, 0.3, 0.5, 1 m",
    },
    "ncmv": {
        "filename": "ncmv/wan21_t2v_14b_512x512x49_lora_r64_step4000.safetensors",
        "bytes": 613_530_920,
        "sha256": "602325eeb842d053f9479b2a54d9b79341c78bfe388fd2228b9ebf4a816976a8",
        "base_model": "Wan-AI/Wan2.1-T2V-14B",
    },
    "rtv_joint": {
        "filename": "rtv/joint_rtv_ncmv_wan21_i2v_14b_lora_r64_step5000.safetensors",
        "bytes": 615_026_176,
        "sha256": "6359b910008231a6ea2c035b2ae9e1b583120f7ed45c1bd5ac906c366c7e163a",
        "base_model": "Wan-AI/Wan2.1-I2V-14B-480P",
    },
    "rtv_only": {
        "filename": "rtv/rtv_only_noqi_wan21_i2v_14b_lora_r64_step9000.safetensors",
        "bytes": 615_015_936,
        "sha256": "334cc7dc899247eb6acf7f232a442f9ae9adae9d3c0486700a8c6aa662afe112",
        "base_model": "Wan-AI/Wan2.1-I2V-14B-480P",
    },
}
