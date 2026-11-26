"""Portable recovery1000 MoT model, without research-worktree imports.

There are four trainable groups: Wan LoRA + expanded input projection,
the private motion expert, the spatial XYZ encoder, and Omega-DPT.
Checkpoint names intentionally match the research implementation.
"""
from __future__ import annotations

from pathlib import Path

import torch
from peft import LoraConfig, inject_adapter_in_model
from safetensors.torch import load_file
from torch import nn

from diffsynth.pipelines.wan_video import ModelConfig, WanVideoPipeline
from .pointmap_encoder import PointMapPatchEncoder
from .readout import TrackCraftOmegaDPTAdapter
from .transformer import TrackCraftMoT


def freeze_inactive_world_tail(dit, deepest_tap):
    """Freeze world-only operations after the last joint attention.

    At the deepest motion tap, the world attention output projection,
    cross-attention and FFN cannot reach the motion readout. Reference
    checkpoints intentionally omit these 14 inactive LoRA tensors. Q/K/V
    stay active because the motion group attends to the world keys/values.
    This is a graph contract, not a relaxed missing-key exception.
    """
    if deepest_tap != len(dit.blocks)-1:
        raise ValueError("this graph contract requires the deepest motion tap at the final world block")
    block = dit.blocks[deepest_tap]
    inactive = (block.self_attn.o, block.cross_attn, block.norm3, block.ffn)
    inactive_ids = {id(p) for module in inactive for p in module.parameters()}
    names = [name for name, parameter in dit.named_parameters()
             if parameter.requires_grad and id(parameter) in inactive_ids]
    for module in inactive:
        module.requires_grad_(False)
    return names


class AutocastAttention(nn.Module):
    """Preserve reference FA2 autocast with FP32 motion RMSNorm masters.

    This parameter-free adapter is scoped to MoT's attention operators; other
    public RTV/NCMV models and global attention dispatch are unchanged.
    """

    def __init__(self, attention):
        super().__init__()
        self.attention = attention

    def forward(self, q, k, v):
        if q.is_cuda and torch.is_autocast_enabled("cuda"):
            dtype = torch.get_autocast_dtype("cuda")
            q, k, v = (p.to(dtype) for p in (q, k, v))
        return self.attention(q, k, v)


class MoTTracker(nn.Module):
    """Wan2.2-5B world expert + private full-depth motion expert.

    `forward` predicts normalized residuals, not corrected depth or cameras.
    Absolute deployment tracks are `query_anchor + residual * route_radius`.
    Inference uses clean framewise RGB latents and timestep index -1: there
    is no iterative denoising, text CFG, or diffusion-noise sampling here.
    """

    def __init__(self, *, model_paths, tokenizer_path, lora_rank,
                 lora_targets, motion_hidden_dim, motion_ffn_dim, tap_layers,
                 max_depth, gradient_checkpointing=False):
        super().__init__()
        self.pipe = WanVideoPipeline.from_pretrained(
            device="cpu", torch_dtype=torch.bfloat16,
            model_configs=[ModelConfig(path=p) for p in model_paths],
            tokenizer_config=ModelConfig(path=tokenizer_path),
            redirect_common_files=False)
        if self.pipe.vae.upsampling_factor != 16 or self.pipe.vae.z_dim != 48:
            raise ValueError("recovery1000 requires the Wan2.2 /16, 48-channel VAE")
        dit = self.pipe.dit
        if dit.dim != 3072 or len(dit.blocks) != 30:
            raise ValueError("this checkpoint contract is Wan2.2-TI2V-5B, NOT 14B")
        self.pipe.scheduler.set_timesteps(1000, training=True)
        self.pipe.requires_grad_(False)
        inject_adapter_in_model(LoraConfig(r=lora_rank, lora_alpha=lora_rank,
            target_modules=lora_targets.split(",")), dit)
        for parameter in dit.parameters():
            if parameter.requires_grad:
                parameter.data = parameter.data.to(torch.bfloat16)
        old = dit.patch_embedding
        expanded = nn.Conv3d(96, old.out_channels, old.kernel_size, old.stride)
        with torch.no_grad():
            expanded.weight[:, :48].copy_(old.weight[:, :48])
            expanded.weight[:, 48:].copy_(old.weight[:, :48])
            expanded.bias.copy_(old.bias)
        dit.patch_embedding = expanded.to(torch.bfloat16)
        dit.has_image_input = False
        for block in dit.blocks:
            block.self_attn.attn = AutocastAttention(block.self_attn.attn)
            block.cross_attn.attn = AutocastAttention(block.cross_attn.attn)
        self.pointmap_patch_encoder = PointMapPatchEncoder()
        # The complete motion expert is strictly loaded below. Random versus
        # FastWAM initialization cannot affect a fully restored checkpoint.
        self.mot = TrackCraftMoT(dit, motion_hidden_dim=motion_hidden_dim,
            motion_ffn_dim=motion_ffn_dim, row_encoder="vae", query_patch_size=32,
            tap_layers=tap_layers, fastwam_init=False,
            gradient_checkpointing=gradient_checkpointing)
        self.omega_head = TrackCraftOmegaDPTAdapter(tap_dim=motion_hidden_dim,
            patch_size=32, visibility_head=True, separate_visibility_head=True,
            hard_zero_query=False, residual_activation="identity")
        dit.head.requires_grad_(False)
        self.inactive_world_tail = freeze_inactive_world_tail(dit, tap_layers[-1])
        if len(self.inactive_world_tail) != 14:
            raise ValueError(f"expected 14 inactive world-tail LoRA tensors: {self.inactive_world_tail}")
        self.max_depth = float(max_depth)
        self.register_buffer("null_context", None, persistent=False)

    def load_checkpoint(self, path):
        """Allow omitted frozen base weights; reject omitted trained tensors."""
        state = load_file(str(Path(path)), device="cpu")
        groups = {
            "mot": (self.mot, "mot."),
            "omega": (self.omega_head, "omega_head."),
            "pointmap": (self.pointmap_patch_encoder, "pointmap_patch_encoder."),
        }
        prefixes = tuple(prefix for _, prefix in groups.values())
        counts = {}
        for name, (module, prefix) in groups.items():
            values = {k[len(prefix):]: v for k, v in state.items() if k.startswith(prefix)}
            module.load_state_dict(values, strict=True)
            counts[name] = len(values)
        values = {k: v for k, v in state.items() if not k.startswith(prefixes)}
        result = self.pipe.dit.load_state_dict(values, strict=False)
        if result.unexpected_keys:
            raise RuntimeError(f"unexpected Wan tensors: {result.unexpected_keys}")
        missing = [name for name, p in self.pipe.dit.named_parameters()
                   if p.requires_grad and name not in values]
        if missing:
            raise RuntimeError(f"missing trained Wan tensors: {missing}")
        counts.update(dit=len(values), total=len(state))
        if counts != dict(mot=822, omega=62, pointmap=3, dit=588, total=1475):
            raise ValueError(f"wrong checkpoint topology: {counts}")
        return counts

    @torch.no_grad()
    def prepare_inference(self, device="cuda"):
        self.to(device).eval()
        self.pipe.device = torch.device(device)
        ids, mask = self.pipe.tokenizer("", return_mask=True, add_special_tokens=True)
        ids, mask = ids.to(device), mask.to(device)
        context = self.pipe.text_encoder(ids, mask)
        lengths = mask.gt(0).sum(1).long()
        for i, length in enumerate(lengths):
            context[i, length:] = 0
        self.null_context = context.to(torch.bfloat16)
        self.pipe.text_encoder.to("cpu")
        torch.cuda.empty_cache()

    def forward(self, rgb_latents, normalized_maps, context):
        """Return residual [B,3,T,H,W] and native confidence/visibility logits.

        Every target frame has a repeated query row. World and motion groups
        use private Q/K/V/FFN weights and one joint attention softmax per layer.
        Four motion taps feed the spatial-only DPT readout.
        """
        b, _, frames, h, w = normalized_maps.shape
        parameter = next(self.pointmap_patch_encoder.parameters())
        geometry = self.pointmap_patch_encoder(normalized_maps.to(parameter.dtype))
        geometry = geometry.to(self.pipe.torch_dtype)
        timestep = self.pipe.scheduler.timesteps[-1].unsqueeze(0).to(
            device=rgb_latents.device, dtype=self.pipe.torch_dtype)
        taps, shape = self.mot(self.pipe.dit, rgb_latents, geometry, context, timestep)
        if shape[0] != frames:
            raise ValueError("framewise latent and pointmap time dimensions differ")
        shape_only = torch.empty((1, 1, 1, 1, 1), device=rgb_latents.device).expand(b, frames, 3, h, w)
        dummy_anchor = torch.zeros((b, 3, h, w), device=rgb_latents.device)
        decoded = self.omega_head(taps, shape_only, dummy_anchor, query_index=0)
        return dict(residual=decoded["delta"].permute(0, 4, 1, 2, 3).float(),
            confidence_logits=decoded["confidence_logits"],
            visibility_logits=decoded["visibility_logits"])
