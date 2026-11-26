import json
from pathlib import Path
import tomllib

import pytest
from omegaconf import OmegaConf

from scripts.train.launch_v2v import _train_args, _validate_dotlist_overrides
from track4d.hf import parse_hf_uri, resolve_hf_references
from track4d.checkpoints import CHECKPOINTS, HF_REPO_ID
from track4d.seeding import index_replay_videos, scoped_video_seed


ROOT = Path(__file__).resolve().parents[1]


def test_checkpoint_manifest_is_complete():
    assert HF_REPO_ID == "yslan/Track4D-2026"
    assert set(CHECKPOINTS) == {"mot_recovery1000", "ncmv", "rtv_joint", "rtv_only"}
    for spec in CHECKPOINTS.values():
        assert len(spec["sha256"]) == 64
        assert spec["bytes"] > 600_000_000
        assert spec["filename"].endswith(".safetensors")


def test_checkpoint_manifest_matches_python_contract():
    manifest = json.loads((ROOT / "checkpoint_manifest.json").read_text())
    assert manifest["repo_id"] == HF_REPO_ID
    for name, spec in CHECKPOINTS.items():
        manifest_spec = manifest["checkpoints"][name]
        assert {key: manifest_spec[key] for key in ("filename", "bytes", "sha256")} == {
            key: spec[key] for key in ("filename", "bytes", "sha256")
        }
        for metadata_key in (
            "base_model",
            "trainable_tensor_count",
            "tensor_groups",
            "validated_backbone",
            "scorer_protocol",
        ):
            if metadata_key in manifest_spec:
                assert manifest_spec[metadata_key] == spec[metadata_key]


def test_wan_runtime_source_is_distributed():
    required = (
        "diffsynth/models/wan_video_dit.py",
        "diffsynth/models/wan_video_dit_v2v.py",
        "diffsynth/models/wan_video_vae.py",
        "diffsynth/models/wan_video_text_encoder.py",
        "diffsynth/models/wan_video_image_encoder.py",
    )
    assert all((ROOT / relative_path).is_file() for relative_path in required)


def test_per_dataset_seed_restarts_independently():
    assert scoped_video_seed(
        42, global_video_index=50, dataset_video_index=0, seed_scope="global"
    ) == 92
    assert scoped_video_seed(
        42, global_video_index=50, dataset_video_index=0, seed_scope="per_dataset"
    ) == 42


def test_replay_slice_preserves_unsliced_seed_indices():
    videos = [
        ("adt_mini", "a", None),
        ("adt_mini", "b", None),
        ("po_mini", "c", None),
        ("po_mini", "d", None),
    ]
    shard = index_replay_videos(videos)[2:]
    assert [(global_idx, dataset_idx) for global_idx, dataset_idx, _ in shard] == [
        (2, 0),
        (3, 1),
    ]
    assert [
        scoped_video_seed(
            42,
            global_video_index=global_idx,
            dataset_video_index=dataset_idx,
            seed_scope="global",
        )
        for global_idx, dataset_idx, _ in shard
    ] == [44, 45]


def test_rtv_overwrite_dotlist_emits_argparse_flag():
    path = ROOT / "configs/experiments/infer_rtv_joint_wan21_i2v14b_short256x49.yaml"
    cfg = OmegaConf.merge(OmegaConf.load(path), OmegaConf.from_dotlist(["train.overwrite=true"]))
    train_args = _train_args(OmegaConf.to_container(cfg, resolve=True)["train"])
    assert train_args.count("--overwrite") == 1


def test_launcher_rejects_hydra_plus_prefix():
    with pytest.raises(ValueError, match="without Hydra's '\\+' prefix"):
        _validate_dotlist_overrides(["+train.overwrite=true"])


def test_hf_uri_parser_and_recursive_resolver(monkeypatch):
    ref = parse_hf_uri("hf://yslan/Track4D-2026@main/mot/adapter.safetensors")
    assert (ref.repo_id, ref.revision, ref.filename) == (
        "yslan/Track4D-2026",
        "main",
        "mot/adapter.safetensors",
    )
    monkeypatch.setattr("track4d.hf.hf_hub_download", lambda **kwargs: f"/cache/{kwargs['filename']}")
    resolved = resolve_hf_references({"resume": "hf://yslan/Track4D-2026/x/y.safetensors"})
    assert resolved == {"resume": "/cache/x/y.safetensors"}


def test_public_experiment_configs_resolve_without_private_paths(monkeypatch):
    monkeypatch.setenv("WAN21_T2V_ROOT", "models/t2v")
    monkeypatch.setenv("WAN21_I2V_ROOT", "models/i2v")
    monkeypatch.setenv("ST4RTRACK_ROOT", "data/worldtrack")
    monkeypatch.setenv("STREAM3R_PRED_ROOT", "data/stream3r")
    for path in sorted((ROOT / "configs" / "experiments").glob("*.yaml")):
        cfg = OmegaConf.to_container(OmegaConf.load(path), resolve=True)
        rendered = repr(cfg)
        assert "/vgg/" not in rendered
        assert "/scratch/" not in rendered
        assert "/lus/" not in rendered
        assert cfg["run"]["script"]
        assert cfg["train"]
        if path.name.startswith("train_"):
            assert cfg["train"].get("tokenizer_path")


def test_public_inference_configs_are_explicitly_local(monkeypatch):
    monkeypatch.setenv("WAN21_T2V_ROOT", "models/t2v")
    monkeypatch.setenv("WAN21_I2V_ROOT", "models/i2v")
    for path in sorted((ROOT / "configs" / "experiments").glob("infer_*.yaml")):
        cfg = OmegaConf.to_container(OmegaConf.load(path), resolve=True)
        assert cfg["run"]["env"]["DIFFSYNTH_LOCAL_FILES_ONLY"] == "true"
        assert cfg["run"]["env"]["DIFFSYNTH_SKIP_DOWNLOAD"] == "true"
        if path.name.startswith("infer_mot_"):
            # MoT is a clean-latent tracker with its own hosted checkpoint.
            assert cfg["run"]["direct"] is True
            assert cfg["train"]["checkpoint"] == (
                "hf://yslan/Track4D-2026/"
                "mot/track4d_mot_wan22_5b_recovery1000.safetensors"
            )
            assert cfg["train"]["tokenizer_path"]
            assert cfg["train"]["score"] == 0
            assert cfg["train"]["limit"] == 1
            continue
        assert cfg["train"]["redirect_common_files"] == 0
        assert cfg["train"].get("tokenizer_path") or cfg["train"].get("tokenizer_pattern")
        assert cfg["train"]["lora_checkpoint"].startswith("hf://yslan/Track4D-2026/")
        if path.name.startswith("infer_rtv_"):
            assert cfg["train"]["seed_scope"] == "global"
            assert cfg["train"]["data_types"] == [
                "adt_mini",
                "po_mini",
                "pstudio_mini",
                "ds_mini",
            ]
            assert cfg["train"]["resolution"] == [256, 256]
            assert cfg["train"]["diverse_resolution"] is True
            assert cfg["train"]["require_native_resolution_match"] is False
            assert cfg["train"]["supported_resolutions"] == ["256,256", "448,256"]
            assert "short256" in cfg["train"]["stream3r_pred_root"]
            assert cfg["train"]["start_index"] == 0
            assert cfg["train"]["end_index"] == 0
            expected_steps = 1 if "joint" in path.name else 50
            assert cfg["train"]["num_inference_steps"] == expected_steps


def test_mot_checkpoint_manifest_and_download_contract():
    spec = CHECKPOINTS["mot_recovery1000"]
    assert spec == {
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
    }
    cfg_path = ROOT / "configs/experiments/infer_mot_recovery1000_worldtrack49.yaml"
    cfg = OmegaConf.to_container(OmegaConf.load(cfg_path), resolve=True)
    assert cfg["train"]["checkpoint"] == (
        "hf://yslan/Track4D-2026/" + spec["filename"]
    )
    manifest = json.loads((ROOT / "checkpoint_manifest.json").read_text())
    assert manifest["checkpoints"]["mot_recovery1000"] == {
        key: spec[key] for key in manifest["checkpoints"]["mot_recovery1000"]
    }
    assert sum(spec["tensor_groups"].values()) == spec["trainable_tensor_count"]
    assert "WorldTrack/St4RTrack" in manifest["checkpoints"]["mot_recovery1000"]["scorer_protocol"]


def test_mot_checkpoint_local_override_is_preserved(monkeypatch):
    monkeypatch.setenv("MOT_CHECKPOINT", "/tmp/local/recovery1000.safetensors")
    cfg = OmegaConf.to_container(
        OmegaConf.load(ROOT / "configs/experiments/infer_mot_recovery1000_worldtrack49.yaml"),
        resolve=True,
    )
    assert cfg["train"]["checkpoint"] == "/tmp/local/recovery1000.safetensors"


def test_readme_exposes_both_release_paths():
    readme = (ROOT / "README.md").read_text()
    assert "NCMV inference" in readme
    assert "RTV inference and evaluation" in readme
    assert "https://huggingface.co/yslan/Track4D-2026" in readme
    assert "export WAN21_T2V_ROOT=" in readme
    assert "export WAN21_I2V_ROOT=" in readme
    assert "python scripts/download_eval_assets.py worldtrack stream3r" in readme
    assert "https://github.com/modelscope/DiffSynth-Studio" in readme
    assert "developed\nfrom [DiffSynth-Studio]" in readme


def test_pyproject_declares_direct_runtime_dependencies_and_package_data():
    pyproject = tomllib.loads((ROOT / "pyproject.toml").read_text())
    dependencies = {
        dependency.replace(" ", "").lower()
        for dependency in pyproject["project"]["dependencies"]
    }
    for required in ("torch>=2.5", "torchvision>=0.20", "typing_extensions>=4.10"):
        assert required in dependencies
    package_data = pyproject["tool"]["setuptools"]["package-data"]
    assert package_data["diffsynth.data.stream3r.dust3r.datasets.aria"] == [
        "vignette_imx577.png"
    ]


def test_default_ncmv_demo_is_bundled_and_directly_runnable():
    config_path = (
        ROOT
        / "configs/experiments/infer_ncmv_wan21_t2v14b_512x512x49.yaml"
    )
    config = OmegaConf.to_container(OmegaConf.load(config_path), resolve=True)
    assert config["train"]["source_specs"] == [
        "casual_figure2_window03::video::"
        "assets/ncmv/casual_figure2_window03_rgb_512x512x49.mp4"
    ]
    assert (
        ROOT / "assets/ncmv/casual_figure2_window03_rgb_512x512x49.mp4"
    ).is_file()
    assert (
        ROOT
        / "assets/ncmv/"
        "casual_figure2_window03_rgb_vs_ncmv_step004000_512x512x49.mp4"
    ).is_file()


def test_release_entrypoints_do_not_embed_private_machine_paths():
    source_paths = [
        *sorted((ROOT / "scripts").rglob("*.py")),
        *sorted((ROOT / "scripts").rglob("*.sh")),
        *sorted((ROOT / "configs").rglob("*.yaml")),
    ]
    forbidden = (
        "/vgg/",
        "/scratch/shared/beegfs/yushi/",
        "/datasets/engs",
        "/lus/",
    )
    for path in source_paths:
        text = path.read_text(errors="ignore")
        assert not any(token in text for token in forbidden), path
