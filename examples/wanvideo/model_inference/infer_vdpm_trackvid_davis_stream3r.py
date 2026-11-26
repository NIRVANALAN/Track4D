"""NCMV/TrackVid inference on RGB sequences with iterative denoising.

- Input: raw JPEG/PNG folders, legacy DAVIS Stream3R exports, or explicit
  ``label::kind::path`` source specifications.
- Output: one merged MP4 per sequence: <out_dir>/<seq>_strip_rgb_pred_trackvid.mp4

This is a video-to-video baseline (RGB -> trackvid RGB), no xyz conditioning.
"""

from __future__ import annotations

import argparse
import os
from pathlib import Path

os.environ.setdefault("TRACK4D_FLASH_ATTN_PROVIDER", "fa2")
os.environ.setdefault("DISABLE_FLASH_ATTN_3", "1")

from scripts.train.attention_provider import configure_attention_provider

configure_attention_provider()

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image
from tqdm import tqdm

from diffsynth.core import ModelConfig
from diffsynth.pipelines.wan_video_v2v import WanVideoPipeline
from diffsynth.utils.data import save_video

from inference_defaults import (
    DEFAULT_NEGATIVE_PROMPT,
    CFG_SCALE,
    NUM_INFERENCE_STEPS,
    SIGMA_SHIFT,
    DENOISING_STRENGTH,
    TILED,
    V2V_CONCAT_MODE_VDPM,
    V2V_CHANNEL_PATCH_EMBED_MODE_VDPM,
)
from inference_utils import load_lora_checkpoint
from ncmv_sources import (
    load_frame_directory as _load_raw_davis_sequence,
    load_stream3r_npz as _load_stream3r_npz,
    load_video_file as _load_video_file,
    parse_source_spec as _parse_source_spec,
)


def _video_tchw_float01_to_cthw_minus1_1(images_tchw: np.ndarray, *, height: int, width: int, device: str) -> torch.Tensor:
    if images_tchw.ndim != 4 or images_tchw.shape[1] != 3:
        raise ValueError(f"Expected images (T,3,H,W), got {images_tchw.shape}")
    vid_tchw = torch.from_numpy(np.asarray(images_tchw, dtype=np.float32)).to(device=device)
    vid_tchw = vid_tchw.clamp(0.0, 1.0)
    if tuple(vid_tchw.shape[2:]) != (int(height), int(width)):
        vid_tchw = F.interpolate(vid_tchw, size=(int(height), int(width)), mode="bilinear", align_corners=False)
    vid_tchw = vid_tchw * 2.0 - 1.0
    return vid_tchw.permute(1, 0, 2, 3).contiguous()  # (3,T,H,W)


def _cthw_minus1_1_to_pil_frames(video_cthw: torch.Tensor) -> list[Image.Image]:
    if video_cthw.ndim != 4 or int(video_cthw.shape[0]) != 3:
        raise ValueError(f"Expected (3,T,H,W), got {tuple(video_cthw.shape)}")
    vid = (video_cthw.permute(1, 2, 3, 0).detach().float().cpu() + 1.0) / 2.0
    vid = vid.clamp(0.0, 1.0)
    frames: list[Image.Image] = []
    for t in range(int(vid.shape[0])):
        arr = (vid[t].numpy() * 255.0 + 0.5).astype(np.uint8)
        frames.append(Image.fromarray(arr, mode="RGB"))
    return frames


def _concat_strip(frames_left: list[Image.Image], frames_right: list[Image.Image]) -> list[Image.Image]:
    if len(frames_left) != len(frames_right):
        raise ValueError("Frame count mismatch")
    out: list[Image.Image] = []
    for a, b in zip(frames_left, frames_right):
        w = a.width + b.width
        h = max(a.height, b.height)
        canvas = Image.new("RGB", (w, h))
        canvas.paste(a, (0, 0))
        canvas.paste(b, (a.width, 0))
        out.append(canvas)
    return out


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser()
    p.add_argument("--davis_stream3r_root", type=str, default="")
    p.add_argument("--davis_frames_root", type=str, default="")
    p.add_argument(
        "--source_specs",
        nargs="*",
        default=[],
        help="Explicit label::npz::file.npz, label::frames::frame_dir, or label::video::file.mp4 entries.",
    )
    p.add_argument("--output_dir", type=str, required=True)

    p.add_argument("--lora_checkpoint", type=str, required=True)
    p.add_argument("--lora_rank", type=int, default=64)
    p.add_argument("--lora_alpha", type=float, default=1.0)
    p.add_argument("--model_id", type=str, default="Wan-AI/Wan2.2-TI2V-5B")
    p.add_argument("--dit_pattern", type=str, default="diffusion_pytorch_model*.safetensors")
    p.add_argument("--t5_pattern", type=str, default="models_t5_umt5-xxl-enc-bf16.pth")
    p.add_argument("--vae_pattern", type=str, default="Wan2.2_VAE.pth")
    p.add_argument(
        "--tokenizer_pattern",
        type=str,
        default="",
        help="Optional tokenizer path within model_id; empty preserves the legacy pipeline default.",
    )
    p.add_argument(
        "--redirect_common_files",
        type=int,
        choices=(0, 1),
        default=1,
        help="Set to 0 for a self-contained local model directory.",
    )

    p.add_argument("--split", type=str, default="validation", choices=["train", "validation", "val", "test", "all"])
    p.add_argument("--num_frames", type=int, default=49)
    p.add_argument("--resolution", type=int, nargs=2, default=[256, 256], help="W H")
    p.add_argument("--resize_mode", choices=("center_crop", "stretch"), default="center_crop")

    p.add_argument("--prompt", type=str, default="Generate dense 3D point tracking for this video.")
    p.add_argument("--negative_prompt", type=str, default=DEFAULT_NEGATIVE_PROMPT)

    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--device", type=str, default="cuda")
    p.add_argument("--video_fps", type=int, default=16)
    p.add_argument("--video_quality", type=int, default=6, help="Quality for strip (RGB|pred) visualization video")
    p.add_argument("--trackvid_quality", type=int, default=10, help="Quality for standalone trackvid video (for 3D tracking)")

    p.add_argument("--num_inference_steps", type=int, default=NUM_INFERENCE_STEPS)
    p.add_argument("--cfg_scale", type=float, default=CFG_SCALE)
    p.add_argument(
        "--v2v_source_cfg_scale",
        type=float,
        default=1.0,
        help="Source-only CFG scale; the unconditional branch zeros RGB while keeping text fixed.",
    )
    p.add_argument("--sigma_shift", type=float, default=SIGMA_SHIFT)
    p.add_argument("--denoising_strength", type=float, default=DENOISING_STRENGTH)
    p.add_argument("--tiled", type=int, choices=(0, 1), default=int(TILED))
    p.add_argument("--sequence_names", nargs="*", default=[])
    p.add_argument("--limit", type=int, default=-1)
    p.add_argument("--parse_args_only", action="store_true")
    return p.parse_args()


@torch.no_grad()
def main() -> None:
    args = parse_args()
    roots = [
        bool(args.davis_frames_root),
        bool(args.davis_stream3r_root),
        bool(args.source_specs),
    ]
    if sum(roots) != 1:
        raise ValueError(
            "provide exactly one of --davis_frames_root, --davis_stream3r_root, "
            "or --source_specs"
        )
    if args.parse_args_only:
        source = (
            args.davis_frames_root
            or args.davis_stream3r_root
            or f"{len(args.source_specs)} explicit sources"
        )
        print(
            f"[parse_args_only] DAVIS source={source} resolution={args.resolution} "
            f"resize={args.resize_mode} frames={args.num_frames} "
            f"steps={args.num_inference_steps} text_cfg={args.cfg_scale} "
            f"source_cfg={args.v2v_source_cfg_scale} model={args.model_id} "
            f"checkpoint={args.lora_checkpoint}"
        )
        return

    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    # Build pipeline
    model_configs = [
        ModelConfig(model_id=args.model_id, origin_file_pattern=args.dit_pattern),
        ModelConfig(model_id=args.model_id, origin_file_pattern=args.t5_pattern),
        ModelConfig(model_id=args.model_id, origin_file_pattern=args.vae_pattern),
    ]
    pipeline_kwargs = {
        "torch_dtype": torch.bfloat16,
        "device": args.device,
        "model_configs": model_configs,
        "redirect_common_files": bool(args.redirect_common_files),
    }
    if args.tokenizer_pattern:
        pipeline_kwargs["tokenizer_config"] = ModelConfig(
            model_id=args.model_id,
            origin_file_pattern=args.tokenizer_pattern,
        )
    pipe = WanVideoPipeline.from_pretrained(**pipeline_kwargs)

    load_lora_checkpoint(
        pipe,
        lora_checkpoint_path=str(args.lora_checkpoint),
        lora_rank=int(args.lora_rank),
        lora_alpha=float(args.lora_alpha),
        require_control_patch_embedding=False,
    )

    sources: list[tuple[str, str, Path]] = []
    if args.source_specs:
        sources = [_parse_source_spec(spec) for spec in args.source_specs]
    else:
        root = Path(args.davis_frames_root or args.davis_stream3r_root).expanduser()
        if not root.is_dir():
            raise FileNotFoundError(f"RGB source root not found: {root}")
        source_kind = "frames" if args.davis_frames_root else "legacy_npz_dir"
        sources = [
            (path.name, source_kind, path)
            for path in sorted(root.iterdir())
            if path.is_dir()
        ]

    if args.sequence_names:
        selected = set(args.sequence_names)
        sources = [source for source in sources if source[0] in selected]
        missing = sorted(selected - {source[0] for source in sources})
        if missing:
            raise FileNotFoundError(f"sequences not found in selected sources: {missing}")
    if args.limit and int(args.limit) > 0:
        sources = sources[: int(args.limit)]

    width, height = int(args.resolution[0]), int(args.resolution[1])

    for seq, source_kind, source_path in tqdm(sources, desc="NCMV TrackVid"):
        out_strip_mp4 = out_dir / f"{seq}_strip_rgb_pred_trackvid.mp4"
        out_trackvid_mp4 = out_dir / f"{seq}_trackvid.mp4"
        if out_strip_mp4.is_file() and out_trackvid_mp4.is_file():
            continue

        if source_kind == "frames":
            images = _load_raw_davis_sequence(
                source_path,
                num_frames=int(args.num_frames),
                height=height,
                width=width,
                resize_mode=str(args.resize_mode),
            )
        elif source_kind == "video":
            images = _load_video_file(
                source_path,
                num_frames=int(args.num_frames),
                height=height,
                width=width,
                resize_mode=str(args.resize_mode),
            )
        else:
            npz_path = (
                source_path / "stream3r_pred.npz"
                if source_kind == "legacy_npz_dir"
                else source_path
            )
            if source_kind == "legacy_npz_dir" and not npz_path.is_file():
                continue
            images = _load_stream3r_npz(npz_path, num_frames=int(args.num_frames))

        input_cthw = _video_tchw_float01_to_cthw_minus1_1(images, height=height, width=width, device=args.device)

        gen_frames, pred_tensor = pipe(
            prompt=str(args.prompt),
            negative_prompt=str(args.negative_prompt),
            input_video=input_cthw,
            use_xyz_video_condition=False,
            v2v_concat_mode=V2V_CONCAT_MODE_VDPM,
            v2v_channel_patch_embed_mode=V2V_CHANNEL_PATCH_EMBED_MODE_VDPM,
            denoising_strength=float(args.denoising_strength),
            seed=int(args.seed),
            rand_device="cpu",
            height=int(height),
            width=int(width),
            num_frames=int(args.num_frames),
            cfg_scale=float(args.cfg_scale),
            v2v_source_cfg_scale=float(args.v2v_source_cfg_scale),
            num_inference_steps=int(args.num_inference_steps),
            sigma_shift=float(args.sigma_shift),
            tiled=bool(args.tiled),
            tile_size=(30, 52),
            tile_stride=(15, 26),
            return_decoded_tensor=True,
        )

        pred_cthw = pred_tensor[0].detach()  # (3,T,H,W)

        rgb_frames = _cthw_minus1_1_to_pil_frames(input_cthw)
        pred_frames = _cthw_minus1_1_to_pil_frames(pred_cthw)

        # High-quality standalone trackvid (for 3D tracking computation)
        save_video(pred_frames, str(out_trackvid_mp4), fps=int(args.video_fps), quality=int(args.trackvid_quality))
        # Low-quality strip [RGB | pred] (for visual inspection)
        strip = _concat_strip(rgb_frames, pred_frames)
        save_video(strip, str(out_strip_mp4), fps=int(args.video_fps), quality=int(args.video_quality))


if __name__ == "__main__":
    main()
