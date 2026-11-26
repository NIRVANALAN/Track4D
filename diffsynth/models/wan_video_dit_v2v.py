"""
V2V-aware Wan DiT model.

`WanModelV2V` is a strict superset of `WanModel` that adds a trainable domain embedding
used by the V2V pipeline to distinguish conditioning and target tokens after
concatenation.

The model keeps the same forward/patchify behavior as the base `WanModel`; V2V-specific
logic lives in `diffsynth.pipelines.wan_video_v2v.model_fn_wan_video_v2v`.
"""

import torch
import torch.nn as nn
from typing import Optional
import math

from .wan_video_dit import (
    WanModel as WanModelBase,
    sinusoidal_embedding_1d,
    scaled_temporal_freqs,
)
from pdb import set_trace as st


class TrackPatchLinearEmbedding(nn.Module):
    """Patch-wise linear embedding for geometry/depth-like tokens.

    This is intentionally written as reshape + ``nn.Linear`` rather than
    ``Conv3d``. With non-overlapping patches it is mathematically the same as a
    stride==kernel convolution, but the linear form makes the geometry contract
    explicit: no convolutional smoothing prior is applied to the track field.
    """

    def __init__(self, in_channels: int, dim: int, patch_size):
        super().__init__()
        self.in_channels = int(in_channels)
        self.out_channels = int(dim)
        self.patch_size = tuple(int(p) for p in patch_size)
        self.proj = nn.Linear(self.in_channels * math.prod(self.patch_size), self.out_channels)

    @property
    def weight(self):
        return self.proj.weight

    @property
    def bias(self):
        return self.proj.bias

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if x.ndim != 5:
            raise ValueError(f"track patch input must be BxCxFxHxW, got {tuple(x.shape)}")
        b, c, f, h, w = x.shape
        pt, ph, pw = self.patch_size
        if c != self.in_channels:
            raise ValueError(f"expected {self.in_channels} track channels, got {c}")
        if f % pt != 0 or h % ph != 0 or w % pw != 0:
            raise ValueError(
                f"track token grid {(f, h, w)} must be divisible by patch_size={self.patch_size}"
            )
        x = x.view(b, c, f // pt, pt, h // ph, ph, w // pw, pw)
        x = x.permute(0, 2, 4, 6, 3, 5, 7, 1).contiguous()
        x = x.view(b, f // pt, h // ph, w // pw, pt * ph * pw * c)
        x = self.proj(x)
        return x.permute(0, 4, 1, 2, 3).contiguous()


class WanModelV2V(WanModelBase):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.domain_embedding = nn.Parameter(torch.zeros(2, self.dim))
        nn.init.normal_(self.domain_embedding, std=0.02)
        self.v2v_channel_patch_embed_mode = "add"
        self.patch_embedding_v2v: Optional[nn.Conv3d] = None
        # Optional (lazy) control patch embedding (VideoX-Fun style):
        # created only when xyz-video control is enabled.
        self.control_patch_embedding: Optional[nn.Conv3d] = None
        # Channel-concat multi-modal patchify: Conv3d(N*in_dim, dim, ...)
        # Keyed by num_modalities. Created lazily via _ensure_patch_embedding_multimodal().
        self._multimodal_patch_embeddings: nn.ModuleDict = nn.ModuleDict()
        # Modality-forcing-style track pixel stream (depth-branch analog).
        # Installed lazily via install_track_pixel_stream().
        self.track_patch_embedding: Optional[nn.Conv3d] = None
        self.track_head = None
        self.track_channels: Optional[int] = None
        # Modality-forcing-style modality-only decoder (depth_decoder_blocks analog):
        # N track-only transformer blocks AFTER the shared joint stack, BEFORE the
        # head. Empty by default; populated by install_track_pixel_stream().
        self.track_decoder_blocks: nn.ModuleList = nn.ModuleList()
        self.track_decoder_num_layers: int = 0

    # ------------------------------------------------------------------
    # Modality-forcing-style track pixel stream (depth-branch analog)
    # ------------------------------------------------------------------
    def install_track_pixel_stream(
        self, track_channels: int, track_decoder_num_layers: int = 0,
        track_decoder_type: str = "linear", track_dual_stream_mode: str = "shared",
        track_latent_diffusion: bool = False,
        track_pixel_patch_size: Optional[int] = None,
        track_pixel_temporal_compression: int = 1,
    ) -> None:
        """Add a separate pixel-token diffusion stream, mirroring modality-forcing's
        depth branch (`depth_in` / `depth_decoder_blocks` / `depth_final_layer`).

        RGB keeps the pretrained ``in_dim``-channel VAE-latent ``patch_embedding`` +
        ``head``. The track stream gets its OWN ``track_channels``-in patch embedding
        and ``track_channels``-out head, so the DiT diffuses tracking **pixel tokens**
        (e.g. 16*16*3 = 768) jointly with RGB latents through the shared blocks.

        ``track_decoder_num_layers`` adds N **track-only** transformer decoder blocks
        AFTER the shared joint stack and BEFORE the head, mirroring modality-forcing's
        4-block depth-only decoder. 0 = bare head (the minimal variant).
        """
        from .wan_video_dit import Head, DiTBlock

        track_channels = int(track_channels)
        if track_channels <= 0:
            raise ValueError(f"track_channels must be > 0, got {track_channels}")
        eps = float(self.head.norm.eps)
        self.track_latent_diffusion = bool(track_latent_diffusion)
        track_pixel_temporal_compression = int(track_pixel_temporal_compression)
        if track_pixel_temporal_compression <= 0:
            raise ValueError(
                f"track_pixel_temporal_compression must be > 0, got {track_pixel_temporal_compression}"
            )
        self.track_pixel_temporal_compression = track_pixel_temporal_compression

        if self.track_latent_diffusion:
            # LATENT-space track: the track field is VAE-encoded to the SAME z_dim latent as RGB,
            # so it REUSES the pretrained patch_embedding + head (frozen; no fresh weights, no LoRA
            # on them). mmdit still clones the BLOCKS below. track_channels = VAE latent channels.
            self.track_channels = int(self.patch_embedding.in_channels)
            self.track_patch_embedding = self.patch_embedding   # reuse pretrained (frozen)
            self.track_head = self.head                          # reuse pretrained (frozen)
            self.track_pixel_patch = None
            self.track_pixel_temporal_compression = 1
        else:
            if track_pixel_patch_size is None:
                # Backward-compatible legacy path: old callers only supplied
                # patch^2*3 channels for per-frame pixel tokens.
                if track_pixel_temporal_compression != 1:
                    raise ValueError(
                        "track_pixel_patch_size must be provided when "
                        "track_pixel_temporal_compression != 1"
                    )
                track_pixel_patch_size = int(round((track_channels / 3.0) ** 0.5))
            track_pixel_patch_size = int(track_pixel_patch_size)
            if track_pixel_patch_size <= 0:
                raise ValueError(f"track_pixel_patch_size must be > 0, got {track_pixel_patch_size}")
            expected_channels = track_pixel_temporal_compression * track_pixel_patch_size ** 2 * 3
            if expected_channels != track_channels:
                raise ValueError(
                    f"track_channels={track_channels} must equal "
                    f"temporal_compression*patch^2*3="
                    f"{track_pixel_temporal_compression}*{track_pixel_patch_size}^2*3="
                    f"{expected_channels}"
                )
            self.track_patch_embedding = TrackPatchLinearEmbedding(track_channels, self.dim, self.patch_size)
            self.track_head = Head(self.dim, track_channels, self.patch_size, eps)
            # adaLN-zero on the final layer (FLUX LastLayer / modality-forcing depth_final_layer):
            # the freshly-created head is untrained, so default Kaiming init makes step-0
            # x-prediction pure noise. Zero the output projection so it predicts "0 residual"
            # at init (near-correct prior for a mostly-static scene) and learns from there.
            nn.init.zeros_(self.track_head.head.weight)
            nn.init.zeros_(self.track_head.head.bias)
            self.track_channels = track_channels
            self.track_pixel_patch = track_pixel_patch_size
        self.track_decoder_type = str(track_decoder_type or "linear").lower()

        # Modality-only decoder: N track-only single-stream blocks (Wan-native
        # analog of modality-forcing's depth-only SingleStreamBlock decoder).
        # These blocks self-attend over track tokens and have no text cross-attn.
        self.track_decoder_num_layers = int(track_decoder_num_layers)
        if self.track_decoder_num_layers > 0:
            b0 = self.blocks[0]
            self.track_decoder_blocks = nn.ModuleList(
                [
                    # JiT-style from-scratch decoder: single-stream (no text x-attn),
                    # SwiGLU FFN + RMSNorm + QK-norm (the last already in SelfAttention).
                    DiTBlock(self.has_image_input, self.dim, b0.num_heads, b0.ffn_dim, eps,
                             has_cross_attn=False, swiglu_ffn=True, use_rmsnorm=True)
                    for _ in range(self.track_decoder_num_layers)
                ]
            )
            # JiT adaLN-zero init: JiT zeroes adaLN_modulation[-1]; the Wan analog is
            # the learnable `modulation` param (added to t_mod). Zero it so the new
            # decoder blocks start with no learned modulation offset (only the shared
            # t_mod drives them). Pairs with track_head zero-init -> step-0 track out = 0.
            for blk in self.track_decoder_blocks:
                nn.init.zeros_(blk.modulation)
        else:
            self.track_decoder_blocks = nn.ModuleList()

        # MMDiT / MMJiT two-stream: give the track stream its OWN cloned copy of every
        # Wan block (separate q/k/v/o/FFN/modulation), WARM-STARTED from the pretrained
        # image stream (modality-forcing init). Self-attention stays JOINT over
        # [rgb; track] so cross-modal coupling is preserved. 'shared' (default) keeps the
        # single shared stack (RGB+track through the same weights, current behavior).
        # NOTE: assumes install runs AFTER weights load (same as the patch-embed tiling),
        # so the deepcopy captures the pretrained block weights.
        self.track_dual_stream_mode = str(track_dual_stream_mode or "shared").lower()
        if self.track_dual_stream_mode == "mmdit":
            import copy
            self.track_stream_blocks = nn.ModuleList([copy.deepcopy(b) for b in self.blocks])
        else:
            self.track_stream_blocks = None

        # Decode head: 'linear' = the Wan Head + reshape unpatchify (track_head, above);
        # 'dpt' = DPT-lite (vggt-omega DenseHead port) fusing the N decoder-block features
        # into a DENSE residual (conv fusion + bilinear -> no 16px seam). DPT needs 4 layers.
        self.track_dpt_head = None
        if self.track_decoder_type == "dpt":
            if getattr(self, "track_pixel_temporal_compression", 1) != 1:
                raise NotImplementedError(
                    "track_decoder_type='dpt' is only implemented for per-frame "
                    "pixel tokens (track_pixel_temporal_compression=1)."
                )
            if self.track_decoder_num_layers != 4:
                raise ValueError(
                    f"track_decoder_type='dpt' needs exactly 4 decoder layers, got {self.track_decoder_num_layers}"
                )
            from .track_dpt_head import TrackDPTHead
            dpt_patch = self.track_pixel_patch * int(self.patch_size[2])  # 16 * 2 = 32 px/token
            self.track_dpt_head = TrackDPTHead(dim_in=self.dim, dpt_patch_size=dpt_patch, out_dim=3)

        ref_weight = self.patch_embedding.weight
        if getattr(ref_weight.device, "type", None) != "meta":
            ref_device = ref_weight.device
            ref_dtype = ref_weight.dtype
            self.track_patch_embedding = self.track_patch_embedding.to(device=ref_device, dtype=ref_dtype)
            self.track_head = self.track_head.to(device=ref_device, dtype=ref_dtype)
            self.track_decoder_blocks = self.track_decoder_blocks.to(device=ref_device, dtype=ref_dtype)
            if self.track_dpt_head is not None:
                # Keep the DPT head in FP32 (vggt-omega runs DenseHead autocast-disabled,
                # fp32 params + fp32 input). Moving it to bf16 -> "mixed dtype" LayerNorm crash.
                self.track_dpt_head = self.track_dpt_head.to(device=ref_device)

    def forward_dual_stream(
        self,
        rgb_latents: torch.Tensor,
        track_tokens: torch.Tensor,
        timestep: torch.Tensor,
        context: torch.Tensor,
        use_gradient_checkpointing: bool = False,
        **kwargs,
    ):
        """Joint RGB-latent + track-pixel-token forward (modality-forcing dual stream).

        Args:
            rgb_latents:  (B, in_dim, F, H, W) Wan VAE latent (token/latent space).
            track_tokens: (B, track_channels, F, H, W) pixel tokens (pixel space).
        Returns:
            track_pred unpatchified to track_channels. RGB is condition-only
            (never generated), so there is NO RGB output head and NO second DiT:
            RGB tokens (clean) only condition the track via the single shared
            block stack's joint attention -- the same "joint attention" your
            width-concat already does, just with a per-modality input projection.
        """
        if self.track_patch_embedding is None:
            raise RuntimeError("call install_track_pixel_stream() before forward_dual_stream()")
        if getattr(self, "track_dual_stream_mode", "shared") == "mmdit":
            return self.forward_dual_stream_mmdit(
                rgb_latents, track_tokens, timestep, context, use_gradient_checkpointing)
        dtype = rgb_latents.dtype
        # Per-modality timestep (modality-forcing i2d): the track walks from noise
        # at `timestep`, while RGB is the clean condition held at t=0. Each stream
        # gets its own AdaLN modulation (DiTBlock/Head already accept per-token t_mod).
        t_track = self.time_embedding(sinusoidal_embedding_1d(self.freq_dim, timestep).to(dtype))
        t_mod_track = self.time_projection(t_track).unflatten(1, (6, self.dim))
        t_rgb = self.time_embedding(
            sinusoidal_embedding_1d(self.freq_dim, torch.zeros_like(timestep)).to(dtype)
        )
        t_mod_rgb = self.time_projection(t_rgb).unflatten(1, (6, self.dim))
        context = self.text_embedding(context)

        rgb = self.patch_embedding(rgb_latents)            # (B, dim, f, h, w)
        track = self.track_patch_embedding(track_tokens)   # (B, dim, f, h, w)
        if track.shape[2:] != rgb.shape[2:]:
            raise ValueError(
                f"track token grid {tuple(track.shape[2:])} must match rgb latent grid {tuple(rgb.shape[2:])}"
            )
        _b, _c, f, h, w = rgb.shape
        rgb = rgb.flatten(2).transpose(1, 2)               # (B, N, dim)
        track = track.flatten(2).transpose(1, 2)           # (B, N, dim)
        # Domain embeddings distinguish the two streams. This is REQUIRED under
        # co-located RoPE: an RGB token and a track token at pixel p otherwise
        # share identical positions and would be indistinguishable. Matches the
        # V2V contract (domain 0 = source/condition RGB, 1 = target track).
        if getattr(self, "domain_embedding", None) is None or self.domain_embedding.shape[0] < 2:
            raise RuntimeError("forward_dual_stream requires domain_embedding with >=2 domains")
        rgb = rgb + self.domain_embedding[0].to(dtype=rgb.dtype)
        track = track + self.domain_embedding[1].to(dtype=track.dtype)
        n = rgb.shape[1]
        n_track = track.shape[1]
        x = torch.cat([rgb, track], dim=1)                 # (B, 2N, dim)
        # Per-token AdaLN: RGB tokens modulated at t=0, track tokens at `timestep`.
        t_mod = torch.cat([
            t_mod_rgb.unsqueeze(1).expand(-1, n, -1, -1),
            t_mod_track.unsqueeze(1).expand(-1, n_track, -1, -1),
        ], dim=1)                                          # (B, 2N, 6, dim)

        freqs_grid = torch.cat([
            scaled_temporal_freqs(self.freqs[0], f, getattr(self, "frame_independent_rope_temporal_scale", 1.0)).view(f, 1, 1, -1).expand(f, h, w, -1),
            self.freqs[1][:h].view(1, h, 1, -1).expand(f, h, w, -1),
            self.freqs[2][:w].view(1, 1, w, -1).expand(f, h, w, -1),
        ], dim=-1).reshape(f * h * w, 1, -1).to(x.device)
        # RGB and track share the same spatial positions (as in modality-forcing).
        freqs = torch.cat([freqs_grid, freqs_grid], dim=0)

        for block in self.blocks:
            if self.training and use_gradient_checkpointing:
                x = torch.utils.checkpoint.checkpoint(
                    block, x, context, t_mod, freqs, use_reentrant=False
                )
            else:
                x = block(x, context, t_mod, freqs)

        # RGB is condition-only -> take the track positions only (no RGB head, no
        # second DiT). RGB still influences track through the joint attention above.
        track_x = x[:, n:]

        # Modality-only decoder (modality-forcing depth_decoder_blocks analog): N
        # track-only single-stream blocks. Track tokens only -> single-grid RoPE
        # (freqs_grid) and the track timestep modulation. No text cross-attn here.
        decoder_feats = []
        if len(self.track_decoder_blocks) > 0:
            t_mod_track_seq = t_mod_track.unsqueeze(1).expand(-1, n_track, -1, -1)
            for block in self.track_decoder_blocks:
                # has_cross_attn=False -> context is accepted but ignored (no text
                # cross-attn in the modality-only decoder).
                if self.training and use_gradient_checkpointing:
                    track_x = torch.utils.checkpoint.checkpoint(
                        block, track_x, context, t_mod_track_seq, freqs_grid, use_reentrant=False
                    )
                else:
                    track_x = block(track_x, context, t_mod_track_seq, freqs_grid)
                decoder_feats.append(track_x)  # per-layer features for the DPT-lite head

        if getattr(self, "track_dpt_head", None) is not None:
            # DPT-lite: fuse the 4 decoder-layer features -> DENSE residual (no seam),
            # then patchify back to (B, track_channels, f, hp, wp) so the diffusion
            # bookkeeping (loss/sampler in token space) is unchanged. unpatchify of these
            # tokens reproduces the continuous dense map -> no 16px checkerboard.
            from ..diffusion.track_pixel_tokens import _patchify_spatial
            # vggt-omega runs DenseHead autocast-disabled in FP32 (fp32 params + fp32 input).
            with torch.autocast(device_type=rgb_latents.device.type, enabled=False):
                feats_fp32 = [t.float() for t in decoder_feats]
                dense = self.track_dpt_head(feats_fp32, (f, h, w))     # (B, 3, f, H, W) fp32
            tokens = _patchify_spatial(dense, self.track_pixel_patch)  # (B, f, hp, wp, patch^2*3)
            track_pred = tokens.permute(0, 4, 1, 2, 3).contiguous().to(dtype)  # back to model dtype
        else:
            track_pred = self.unpatchify(self.track_head(track_x, t_track), (f, h, w))
        return track_pred

    def forward_dual_stream_mmdit(
        self, rgb_latents, track_tokens, timestep, context,
        use_gradient_checkpointing: bool = False,
    ):
        """MMDiT/MMJiT two-stream forward. RGB and track each run through their OWN
        cloned Wan blocks (separate q/k/v/o/FFN/modulation, warm-started from the
        pretrained image stream); self-attention is JOINT over [rgb; track] so the two
        modalities still exchange information (cross-stream mixer == the joint attention).
        RGB is the clean condition (t=0); track walks from noise at `timestep`. Track
        skips text cross-attn (3D geometry has no caption). Decoder blocks + head are
        identical to the shared path.
        """
        from .wan_video_dit import modulate, rope_apply, flash_attention
        if self.track_stream_blocks is None:
            raise RuntimeError("forward_dual_stream_mmdit requires track_dual_stream_mode='mmdit'")
        dtype = rgb_latents.dtype
        num_heads = self.blocks[0].self_attn.num_heads
        t_track = self.time_embedding(sinusoidal_embedding_1d(self.freq_dim, timestep).to(dtype))
        t_mod_track = self.time_projection(t_track).unflatten(1, (6, self.dim))
        t_rgb = self.time_embedding(
            sinusoidal_embedding_1d(self.freq_dim, torch.zeros_like(timestep)).to(dtype))
        t_mod_rgb = self.time_projection(t_rgb).unflatten(1, (6, self.dim))
        context = self.text_embedding(context)

        rgb = self.patch_embedding(rgb_latents)
        track = self.track_patch_embedding(track_tokens)
        if track.shape[2:] != rgb.shape[2:]:
            raise ValueError(
                f"track token grid {tuple(track.shape[2:])} must match rgb latent grid {tuple(rgb.shape[2:])}")
        _b, _c, f, h, w = rgb.shape
        rgb = rgb.flatten(2).transpose(1, 2)
        track = track.flatten(2).transpose(1, 2)
        # NO domain_embedding here (unlike the shared path): MMDiT gives each stream its OWN
        # q/k/v/o/FFN weights, so RGB and track are already distinguishable by which projection
        # produced them. The domain bias was only needed when the two shared one weight set under
        # co-located RoPE (same position + same weights -> indistinguishable). (MMJiT has none either.)
        n = rgb.shape[1]

        freqs_grid = torch.cat([
            scaled_temporal_freqs(self.freqs[0], f, getattr(self, "frame_independent_rope_temporal_scale", 1.0)).view(f, 1, 1, -1).expand(f, h, w, -1),
            self.freqs[1][:h].view(1, h, 1, -1).expand(f, h, w, -1),
            self.freqs[2][:w].view(1, 1, w, -1).expand(f, h, w, -1),
        ], dim=-1).reshape(f * h * w, 1, -1).to(rgb.device)

        t_mod_rgb_seq = t_mod_rgb.unsqueeze(1).expand(-1, n, -1, -1)
        t_mod_track_seq = t_mod_track.unsqueeze(1).expand(-1, n, -1, -1)

        def _mod6(block, t_mod_seq):
            m = (block.modulation.to(dtype=t_mod_seq.dtype, device=t_mod_seq.device) + t_mod_seq).chunk(6, dim=2)
            return [c.squeeze(2) for c in m]

        def _mmdit_block(rb, tb, rgb, track):
            sr = _mod6(rb, t_mod_rgb_seq)
            st = _mod6(tb, t_mod_track_seq)
            # ---- JOINT self-attention: separate q/k/v/o per stream, attend together ----
            in_r = modulate(rb.norm1(rgb), sr[0], sr[1])
            in_t = modulate(tb.norm1(track), st[0], st[1])
            ra, ta = rb.self_attn, tb.self_attn
            qr = rope_apply(ra.norm_q(ra.q(in_r)), freqs_grid, num_heads)
            kr = rope_apply(ra.norm_k(ra.k(in_r)), freqs_grid, num_heads)
            vr = ra.v(in_r)
            qt = rope_apply(ta.norm_q(ta.q(in_t)), freqs_grid, num_heads)
            kt = rope_apply(ta.norm_k(ta.k(in_t)), freqs_grid, num_heads)
            vt = ta.v(in_t)
            q = torch.cat([qr, qt], dim=1)
            k = torch.cat([kr, kt], dim=1)
            v = torch.cat([vr, vt], dim=1)
            attn = flash_attention(q, k, v, num_heads=num_heads)
            rgb = rb.gate(rgb, sr[2], ra.o(attn[:, :n]))
            track = tb.gate(track, st[2], ta.o(attn[:, n:]))
            # ---- cross-attn: RGB -> text; track (geometry) skips it ----
            if rb.has_cross_attn:
                rgb = rgb + rb.cross_attn(rb.norm3(rgb), context)
            # ---- FFN (per stream) ----
            rgb = rb.gate(rgb, sr[5], rb.ffn(modulate(rb.norm2(rgb), sr[3], sr[4])))
            track = tb.gate(track, st[5], tb.ffn(modulate(tb.norm2(track), st[3], st[4])))
            return rgb, track

        for rb, tb in zip(self.blocks, self.track_stream_blocks):
            if self.training and use_gradient_checkpointing:
                rgb, track = torch.utils.checkpoint.checkpoint(
                    _mmdit_block, rb, tb, rgb, track, use_reentrant=False)
            else:
                rgb, track = _mmdit_block(rb, tb, rgb, track)

        track_x = track
        # Track-only decoder blocks + head (identical to the shared path).
        decoder_feats = []
        if len(self.track_decoder_blocks) > 0:
            for block in self.track_decoder_blocks:
                if self.training and use_gradient_checkpointing:
                    track_x = torch.utils.checkpoint.checkpoint(
                        block, track_x, context, t_mod_track_seq, freqs_grid, use_reentrant=False)
                else:
                    track_x = block(track_x, context, t_mod_track_seq, freqs_grid)
                decoder_feats.append(track_x)

        if getattr(self, "track_dpt_head", None) is not None:
            from ..diffusion.track_pixel_tokens import _patchify_spatial
            with torch.autocast(device_type=rgb_latents.device.type, enabled=False):
                feats_fp32 = [t.float() for t in decoder_feats]
                dense = self.track_dpt_head(feats_fp32, (f, h, w))
            tokens = _patchify_spatial(dense, self.track_pixel_patch)
            track_pred = tokens.permute(0, 4, 1, 2, 3).contiguous().to(dtype)
        else:
            track_pred = self.unpatchify(self.track_head(track_x, t_track), (f, h, w))
        return track_pred

    # ------------------------------------------------------------------
    # Channel-concat multi-modal patchify (N modalities)
    # ------------------------------------------------------------------

    def _ensure_patch_embedding_multimodal(self, num_modalities: int) -> nn.Conv3d:
        """Create or retrieve a Conv3d that handles ``num_modalities * in_dim`` input channels.

        The weights are initialized by tiling the base ``patch_embedding.weight``
        across modality channels so that each modality starts with the same
        spatial receptive field as the pre-trained single-modality model.
        """
        key = str(num_modalities)
        if key in self._multimodal_patch_embeddings:
            return self._multimodal_patch_embeddings[key]

        conv = nn.Conv3d(
            self.in_dim * num_modalities,
            self.dim,
            kernel_size=self.patch_size,
            stride=self.patch_size,
            bias=self.patch_embedding.bias is not None,
        )

        ref_weight = self.patch_embedding.weight
        if getattr(ref_weight.device, "type", None) != "meta":
            conv = conv.to(device=ref_weight.device, dtype=ref_weight.dtype)
            with torch.no_grad():
                for m in range(num_modalities):
                    conv.weight[:, m * self.in_dim : (m + 1) * self.in_dim].copy_(ref_weight)
                if conv.bias is not None and self.patch_embedding.bias is not None:
                    conv.bias.copy_(self.patch_embedding.bias * num_modalities)

        self._multimodal_patch_embeddings[key] = conv
        return conv

    def expand_multimodal_patch_embedding(self, old_num: int, new_num: int) -> nn.Conv3d:
        """Expand an existing N-modal patch embedding to M-modal (M > N).

        The first ``old_num * in_dim`` channels are copied from the existing
        embedding; additional channels are **zero-initialized** so the new
        modalities start with zero contribution (stable fine-tuning).
        """
        if new_num <= old_num:
            raise ValueError(f"new_num ({new_num}) must be > old_num ({old_num})")
        old_conv = self._ensure_patch_embedding_multimodal(old_num)

        conv = nn.Conv3d(
            self.in_dim * new_num,
            self.dim,
            kernel_size=self.patch_size,
            stride=self.patch_size,
            bias=old_conv.bias is not None,
        )
        if getattr(old_conv.weight.device, "type", None) != "meta":
            conv = conv.to(device=old_conv.weight.device, dtype=old_conv.weight.dtype)

        with torch.no_grad():
            nn.init.zeros_(conv.weight)
            conv.weight[:, : old_num * self.in_dim].copy_(old_conv.weight)
            if conv.bias is not None and old_conv.bias is not None:
                conv.bias.copy_(old_conv.bias)

        key = str(new_num)
        self._multimodal_patch_embeddings[key] = conv
        return conv

    # ------------------------------------------------------------------

    def _ensure_patch_embedding_v2v(self) -> nn.Conv3d:
        if self.patch_embedding_v2v is not None:
            return self.patch_embedding_v2v

        conv = nn.Conv3d(
            self.in_dim * 2,
            self.dim,
            kernel_size=self.patch_size,
            stride=self.patch_size,
            bias=self.patch_embedding.bias is not None,
        )

        ref_weight = self.patch_embedding.weight
        if getattr(ref_weight.device, "type", None) != "meta":
            conv = conv.to(device=ref_weight.device, dtype=ref_weight.dtype)
            with torch.no_grad():
                conv.weight[:, : self.in_dim].copy_(self.patch_embedding.weight)
                conv.weight[:, self.in_dim :].copy_(self.patch_embedding.weight)
                if conv.bias is not None and self.patch_embedding.bias is not None:
                    conv.bias.copy_(self.patch_embedding.bias * 2)

        self.patch_embedding_v2v = conv
        return conv

    def ensure_control_patch_embedding(self, in_channels: Optional[int] = None) -> nn.Conv3d:
        """
        Ensure the zero-init control patch embedding exists.

        This layer is only needed when `control_latents_input` is provided (xyz-video control).
        Keeping it lazy avoids introducing redundant parameters for other tasks (e.g., camera control).
        """
        if in_channels is None:
            in_channels = int(self.in_dim)
        in_channels = int(in_channels)

        if self.control_patch_embedding is not None:
            if int(getattr(self.control_patch_embedding, "in_channels", -1)) == in_channels:
                return self.control_patch_embedding

            old = self.control_patch_embedding
            conv = nn.Conv3d(
                in_channels,
                self.dim,
                kernel_size=self.patch_size,
                stride=self.patch_size,
                bias=old.bias is not None,
            )

            ref_weight = old.weight
            if getattr(ref_weight.device, "type", None) != "meta":
                conv = conv.to(device=ref_weight.device, dtype=ref_weight.dtype)

            with torch.no_grad():
                nn.init.zeros_(conv.weight)
                if conv.bias is not None:
                    if old.bias is not None and getattr(old.bias.device, "type", None) != "meta":
                        conv.bias.copy_(old.bias)
                    else:
                        nn.init.zeros_(conv.bias)

                copy_c = min(int(old.in_channels), int(in_channels))
                if getattr(ref_weight.device, "type", None) != "meta":
                    conv.weight[:, :copy_c].copy_(old.weight[:, :copy_c])

            self.control_patch_embedding = conv
            return conv

        conv = nn.Conv3d(
            in_channels,
            self.dim,
            kernel_size=self.patch_size,
            stride=self.patch_size,
            bias=self.patch_embedding.bias is not None,
        )

        ref_weight = self.patch_embedding.weight
        if getattr(ref_weight.device, "type", None) != "meta":
            conv = conv.to(device=ref_weight.device, dtype=ref_weight.dtype)

        with torch.no_grad():
            nn.init.zeros_(conv.weight)
            if conv.bias is not None:
                nn.init.zeros_(conv.bias)

        self.control_patch_embedding = conv
        return conv

    def set_v2v_channel_patch_embed_mode(self, mode: str) -> None:
        mode = "cat" if mode == "concat" else mode
        if mode not in ("add", "cat"):
            raise ValueError(f"Invalid v2v_channel_patch_embed_mode: {mode}. Expected 'add' or 'cat'.")
        if mode == "cat":
            self._ensure_patch_embedding_v2v()
        self.v2v_channel_patch_embed_mode = mode

    def patchify(
        self,
        x: torch.Tensor,
        control_camera_latents_input: Optional[torch.Tensor] = None,
        v2v_concat_mode: Optional[str] = None,
        multimodality_nvs: bool = False,
        control_latents_input: Optional[torch.Tensor] = None,
    ):
        # Handle camera control in V2V mode: add control features to both source and target
        has_camera_control = self.control_adapter is not None and control_camera_latents_input is not None

        if int(x.shape[1]) == int(self.in_dim):
            # Standard mode: single input OR width/frame concat (not channel concat)
            if control_latents_input is not None:
                if int(control_latents_input.shape[0]) != int(x.shape[0]):
                    raise ValueError(
                        f"control_latents_input batch must match x. "
                        f"Got control_latents_input={tuple(control_latents_input.shape)} vs x={tuple(x.shape)}."
                    )
                if tuple(control_latents_input.shape[2:]) != tuple(x.shape[2:]):
                    raise ValueError(
                        f"control_latents_input (T,H,W) must match x. "
                        f"Got control_latents_input={tuple(control_latents_input.shape)} vs x={tuple(x.shape)}."
                    )

            x = self.patch_embedding(x)
            # assert control_latents_input is not None # just to debug
            if control_latents_input is not None:
                control_patch_embedding = self.ensure_control_patch_embedding(int(control_latents_input.shape[1]))
                x = x + control_patch_embedding(control_latents_input)
            if has_camera_control:
                y_camera = self.control_adapter(control_camera_latents_input) # B dim T H W

                # For frame/width-concat modes, camera control needs to be repeated
                # ``multimodality_nvs`` is historically a bool, but V2V callers may
                # now pass an explicit integer domain count for >3-domain layouts.
                if isinstance(multimodality_nvs, bool):
                    num_domains = 3 if multimodality_nvs else 2
                else:
                    num_domains = int(multimodality_nvs)
                    if num_domains < 2:
                        raise ValueError(f"Expected multimodality domain count >= 2, got {num_domains}")
                if v2v_concat_mode == "width":
                    # x has concatenated width: (B, dim, T', H', num_domains*W')
                    # y_camera has original width: (B, dim, T', H', W')
                    # Repeat y_camera along width dimension to match
                    y_camera = y_camera.repeat(1, 1, 1, 1, num_domains)
                elif v2v_concat_mode == "frame":
                    # x has concatenated frames: (B, dim, num_domains*T', H', W')
                    # y_camera has original frames: (B, dim, T', H', W')
                    # Repeat y_camera along frame dimension to match
                    y_camera = y_camera.repeat(1, 1, num_domains, 1, 1)

                x = x + y_camera

        elif int(x.shape[1]) == int(self.in_dim) * 2:
            # V2V mode: channel wise concatenated source + target (legacy 2-modal)
            if control_latents_input is not None:
                raise NotImplementedError("control_latents_input is not supported when x is already channel-concatenated (2*in_dim).")
            mode = getattr(self, "v2v_channel_patch_embed_mode", "add")
            mode = "cat" if mode == "concat" else mode

            if mode == "add":
                x_cond, x_target = x.chunk(2, dim=1)
                x_cond_patched = self.patch_embedding(x_cond)
                x_target_patched = self.patch_embedding(x_target)

                # Add camera control to BOTH source and target halves
                # This is crucial for width-concat mode where tokens from both
                # source and target appear side-by-side and need consistent conditioning
                if has_camera_control:
                    y_camera = self.control_adapter(control_camera_latents_input)
                    x_cond_patched = x_cond_patched + y_camera
                    x_target_patched = x_target_patched + y_camera

                # Combine source and target
                x = x_cond_patched + x_target_patched

            elif mode == "cat":
                if self.patch_embedding_v2v is None:
                    raise RuntimeError(
                        "v2v_channel_patch_embed_mode='cat' requires patch_embedding_v2v to be initialized. "
                        "Call set_v2v_channel_patch_embed_mode('cat') before running forward (training/inference)."
                    )
                x = self.patch_embedding_v2v(x)
                # In cat mode, camera control is added to entire concatenated features
                if has_camera_control:
                    y_camera = self.control_adapter(control_camera_latents_input)
                    x = x + y_camera
            else:
                raise ValueError(f"Invalid v2v_channel_patch_embed_mode: {mode}. Expected 'add' or 'cat'.")

        elif int(x.shape[1]) > int(self.in_dim) and int(x.shape[1]) % int(self.in_dim) == 0:
            # Channel-concat multi-modal mode (N modalities, N > 2).
            # Each view (source, target) has N modalities channel-concatenated;
            # source and target are then width-concatenated (2 domains).
            # Patchify: Conv3d(N*in_dim, dim, patch_size, stride=patch_size).
            num_modalities = int(x.shape[1]) // int(self.in_dim)
            conv = self._ensure_patch_embedding_multimodal(num_modalities)
            x = conv(x)

            # control_latents_input (query-frame impulse): not supported yet
            # for N-modal channel-concat; the impulse pathway assumes C_vae channels.
            if control_latents_input is not None:
                raise NotImplementedError(
                    f"control_latents_input is not supported for {num_modalities}-modal "
                    f"channel-concat ({num_modalities}*in_dim={int(x.shape[1])})."
                )

            # Camera control (Plucker ray SimpleAdapter) — repeat for width-concat domains
            if has_camera_control:
                y_camera = self.control_adapter(control_camera_latents_input)
                if isinstance(multimodality_nvs, bool):
                    num_domains = 3 if multimodality_nvs else 2
                else:
                    num_domains = int(multimodality_nvs)
                if v2v_concat_mode == "width":
                    y_camera = y_camera.repeat(1, 1, 1, 1, num_domains)
                elif v2v_concat_mode == "frame":
                    y_camera = y_camera.repeat(1, 1, num_domains, 1, 1)
                x = x + y_camera

        else:
            raise ValueError(
                f"Unexpected input channel count for V2V patchify: got C={int(x.shape[1])}, "
                f"expected C={self.in_dim} (standard), C={self.in_dim * 2} (2-modal channel concat), "
                f"or C=N*{self.in_dim} (N-modal channel concat)."
            )

        return x


__all__ = ["WanModelV2V", "sinusoidal_embedding_1d"]
