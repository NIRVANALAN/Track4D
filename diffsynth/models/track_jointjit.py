"""TrackJointJiT — JOINT depth + 3D-track diffusion in one model, cross-attention conditioned on VDM.

User's design: generate depth AND 3D track in parallel (two output "streams"), with the VDM condition
injected by CROSS-ATTENTION (xjit-style, not mmjit's joint dual-stream), and FACTORIZED self-attention
(spatial<->temporal) so it scales to 49 frames.

Reuses TrackCrossJiT's blocks verbatim (`_CrossStreamBlock` = factorized self-attn + cross-attn to the
aligned VDM + SwiGLU; `_PreambleBlock`, `_NoiseRefinerBlock`, `_DPTDecodeHead`). The two modalities share
ONE token stream (per-pixel tokens carry the noised [depth(1) | track(3)] = in_dim 4), so the joint
generation falls straight out of the shared self/cross-attention; the "two streams" are the TWO decode
heads (depth 1ch + track 3ch) tapping the same backbone features. x-pred: the heads predict the targets
directly (contracted depth + K-space track), no output activation; decode to metric happens in the loss.

forward(x, timestep, vdm_features, *, local_rgb=None, ...) -> (B, 4, f, H, W) = [depth | track_xyz].
Select with `--track_jit_arch jointjit`.
"""
from __future__ import annotations

import torch
import torch.nn as nn
from einops import rearrange

from .wan_video_dit import precompute_freqs_cis_3d, sinusoidal_embedding_1d, RMSNorm
from .track_mmjit import _PreambleBlock, _NoiseRefinerBlock, _DPTDecodeHead
from .track_xjit import _CrossStreamBlock

DEPTH_CH, TRACK_CH = 1, 3
JOINT_IN_DIM = DEPTH_CH + TRACK_CH  # 4


class TrackJointJiT(nn.Module):
    def __init__(
        self,
        in_dim: int = JOINT_IN_DIM,
        out_dim: int | None = None,           # ignored; depth(1)+track(3) heads are fixed
        vdm_feature_dim: int = 3072,
        dim: int = 768,
        ffn_dim: int = 3072,
        num_heads: int = 8,
        num_layers: int = 12,
        patch_size: tuple[int, int, int] = (1, 1, 1),
        txt_preamble_depth: int = 2,
        noise_refiner_depth: int = 0,
        freq_dim: int = 256,
        eps: float = 1e-6,
        decode_head: str = "dpt",             # joint uses per-pixel heads; "dpt" recommended
        decode_head_time_condition: bool = True,
        use_local_rgb_vdm_condition: bool = False,
        attn_factorized: bool = True,         # default factorized (scales to 49f)
        split_at_layer: int = 0,              # 0=fully shared+two heads; N>0=share first N blocks then split
        early_separate_layers: int = 0,       # N>0: depth/track as SEPARATE streams (own params) for the
    ):                                        #   first N blocks, then FUSE -> shared trunk (modality-forcing)
        super().__init__()
        if int(in_dim) != JOINT_IN_DIM:
            raise ValueError(f"TrackJointJiT is depth(1)+track(3); in_dim must be {JOINT_IN_DIM}, got {in_dim}")
        if str(decode_head) != "dpt":
            raise ValueError("TrackJointJiT only supports decode_head='dpt' (per-pixel dual heads).")
        self.attn_factorized = bool(attn_factorized)
        self.dim = dim
        self.in_dim = JOINT_IN_DIM
        self.out_dim = JOINT_IN_DIM
        self.vdm_feature_dim = int(vdm_feature_dim)
        self.patch_size = tuple(patch_size)
        self._patch_numel = int(self.patch_size[0] * self.patch_size[1] * self.patch_size[2])
        self.freq_dim = freq_dim
        self.use_local_rgb_vdm_condition = bool(use_local_rgb_vdm_condition)

        head_dim = dim // num_heads
        _split = (head_dim - 2 * (head_dim // 3)) // 2 + 2 * ((head_dim // 3) // 2)
        if _split != head_dim // 2:
            raise ValueError(f"head_dim={head_dim} does not split for 3D RoPE; pick num_heads so head_dim is 48/96/128.")

        self.early_sep = int(early_separate_layers)
        if self.early_sep == 0:                                   # only the active path's embedder is registered
            self.track_embedder = nn.Linear(JOINT_IN_DIM * self._patch_numel, dim)   # patchify+Linear (3D, not RGB conv)
        self.vdm_embedder = nn.Linear(vdm_feature_dim, dim)
        if self.use_local_rgb_vdm_condition:
            # local RGB condition is RGB (3ch), NOT the 4ch joint target -> Conv3d(3,...) (GPT review fix).
            self.rgb_local_embedder = nn.Conv3d(3, dim, kernel_size=self.patch_size, stride=self.patch_size)
            self.vdm_local_embedder = nn.Linear(vdm_feature_dim, dim)
            self.local_condition_norm = RMSNorm(dim, eps=eps)
        self.t_embedder = nn.Sequential(nn.Linear(freq_dim, dim), nn.SiLU(), nn.Linear(dim, dim))
        self.txt_preamble = nn.ModuleList([_PreambleBlock(dim, num_heads, ffn_dim, eps) for _ in range(int(txt_preamble_depth))])
        self.noise_refiner = nn.ModuleList([_NoiseRefinerBlock(dim, num_heads, ffn_dim, eps) for _ in range(int(noise_refiner_depth))])
        scopes = (["spatial" if i % 2 == 0 else "temporal" for i in range(num_layers)]
                  if self.attn_factorized else ["global"] * num_layers)
        def _blk(s):
            return _CrossStreamBlock(dim, num_heads, ffn_dim, eps, attn_scope=s)
        self.split_at = int(split_at_layer) if 0 < int(split_at_layer) < num_layers else 0
        if self.split_at:
            # modality-forcing: share the first `split_at` blocks, then a SEPARATE depth + track stream
            # (each runs the remaining blocks on its own copy of the tokens -> diverging representations).
            self.cross_blocks = nn.ModuleList([_blk(s) for s in scopes[:self.split_at]])
            self.depth_blocks = nn.ModuleList([_blk(s) for s in scopes[self.split_at:]])
            self.track_blocks = nn.ModuleList([_blk(s) for s in scopes[self.split_at:]])
        else:
            self.cross_blocks = nn.ModuleList([_blk(s) for s in scopes])
        # EARLY-SEPARATE streams (modality-forcing "double" stage): first N blocks process depth & track as
        # two SEPARATE token streams (own params, own per-modality timestep), each cross-attn to VDM, then
        # FUSE (add+norm) -> the shared cross_blocks trunk. Gives each modality dedicated early capacity.
        if self.early_sep > 0:
            esc = (["spatial" if i % 2 == 0 else "temporal" for i in range(self.early_sep)]
                   if self.attn_factorized else ["global"] * self.early_sep)
            self.depth_in = nn.Linear(DEPTH_CH * self._patch_numel, dim)             # patchify+Linear per-modality
            self.track_in = nn.Linear(TRACK_CH * self._patch_numel, dim)
            self.depth_early = nn.ModuleList([_blk(s) for s in esc])
            self.track_early = nn.ModuleList([_blk(s) for s in esc])
            self.fuse_norm = RMSNorm(dim, eps=eps)
        # TWO decode heads tapping 4 backbone layers -> the "two streams" at output.
        self.dpt_tap_idx = [num_layers // 4 - 1, num_layers // 2 - 1, 3 * num_layers // 4 - 1, num_layers - 1]
        tdim = dim if bool(decode_head_time_condition) else None
        self.depth_head = _DPTDecodeHead(dim, DEPTH_CH, int(self.patch_size[1]), time_dim=tdim)
        self.track_head = _DPTDecodeHead(dim, TRACK_CH, int(self.patch_size[1]), time_dim=tdim)
        self.freqs = precompute_freqs_cis_3d(dim // num_heads)
        self.initialize_weights()
        self._register_load_state_dict_pre_hook(self._reshape_conv_embed_for_load)

    @staticmethod
    def _reshape_conv_embed_for_load(state_dict, prefix, *args):
        # backward-compat: old checkpoints embedded with Conv3d (weight [out,in,kt,kh,kw]); the model now uses
        # Linear (weight [out, in*kt*kh*kw]). A patch-conv (kernel=stride) IS a per-patch linear, so flatten.
        for nm in ("track_embedder", "depth_in", "track_in"):
            k = prefix + nm + ".weight"
            w = state_dict.get(k)
            if w is not None and w.dim() == 5:
                state_dict[k] = w.reshape(w.shape[0], -1)

    def initialize_weights(self):
        def _basic_init(m):
            if isinstance(m, nn.Linear):
                nn.init.xavier_uniform_(m.weight)
                if m.bias is not None:
                    nn.init.constant_(m.bias, 0)
        self.apply(_basic_init)
        # track_embedder / depth_in / track_in are nn.Linear -> handled by _basic_init (xavier + bias 0).
        if self.use_local_rgb_vdm_condition:
            w = self.rgb_local_embedder.weight.data
            nn.init.xavier_uniform_(w.view(w.shape[0], -1)); nn.init.constant_(self.rgb_local_embedder.bias, 0)
        nn.init.normal_(self.t_embedder[0].weight, std=0.02)
        nn.init.normal_(self.t_embedder[2].weight, std=0.02)
        _all_blocks = list(self.cross_blocks) + (list(self.depth_blocks) + list(self.track_blocks) if self.split_at else [])
        if self.early_sep > 0:
            _all_blocks += list(self.depth_early) + list(self.track_early)
        for blk in _all_blocks:
            nn.init.zeros_(blk.adaLN[-1].weight); nn.init.constant_(blk.adaLN[-1].bias, 0)
        for blk in self.noise_refiner:
            nn.init.zeros_(blk.adaLN[-1].weight); nn.init.constant_(blk.adaLN[-1].bias, 0)
        for hd in (self.depth_head, self.track_head):            # small-std start (nonzero grad to taps)
            nn.init.normal_(hd.proj.weight, std=0.02); nn.init.constant_(hd.proj.bias, 0)

    def _local_condition_tokens(self, local_rgb, vdm_features, f, h, w):
        if not self.use_local_rgb_vdm_condition:
            return None
        if local_rgb is None:
            raise ValueError("TrackJointJiT local RGB+VDM conditioning enabled but local_rgb not provided.")
        rgb = self.rgb_local_embedder(local_rgb)
        if tuple(rgb.shape[2:]) != (int(f), int(h), int(w)):
            raise ValueError(f"local_rgb grid {tuple(rgb.shape[2:])} != track grid {(int(f),int(h),int(w))}")
        rgb = rearrange(rgb, "b c f h w -> b (f h w) c")
        return self.local_condition_norm(rgb + self.vdm_local_embedder(vdm_features))

    def forward(self, x, timestep, vdm_features, *, local_rgb=None, use_gradient_checkpointing: bool = False):
        # MODALITY FORCING: timestep may be a per-modality pair (t_depth, t_track) -> separate adaLN per
        # branch/head; a single (B,) timestep applies to both (standard joint). vec_shared sees both noise levels.
        def _emb(t):
            return self.t_embedder(sinusoidal_embedding_1d(self.freq_dim, t).to(x.dtype))
        if isinstance(timestep, (tuple, list)) or (torch.is_tensor(timestep) and timestep.ndim == 2 and timestep.shape[-1] == 2):
            t_d = timestep[0] if isinstance(timestep, (tuple, list)) else timestep[:, 0]
            t_t = timestep[1] if isinstance(timestep, (tuple, list)) else timestep[:, 1]
            vec_d, vec_t = _emb(t_d), _emb(t_t)
            vec_shared = vec_d + vec_t
        else:
            vec_d = vec_t = vec_shared = _emb(timestep)
        vdm = self.vdm_embedder(vdm_features)
        pt, ph, pw = int(self.patch_size[0]), int(self.patch_size[1]), int(self.patch_size[2])
        def _patchify(v):   # (B,C,F,H,W) -> (B, f*h*w, C*pt*ph*pw)
            return rearrange(v, "b c (f pt) (h ph) (w pw) -> b (f h w) (c pt ph pw)", pt=pt, ph=ph, pw=pw)
        b, f, h, w = x.shape[0], x.shape[2], x.shape[3] // ph, x.shape[4] // pw
        hw = h * w
        freqs = torch.cat([
            self.freqs[0][:f].view(f, 1, 1, -1).expand(f, h, w, -1),
            self.freqs[1][:h].view(1, h, 1, -1).expand(f, h, w, -1),
            self.freqs[2][:w].view(1, 1, w, -1).expand(f, h, w, -1),
        ], dim=-1).reshape(f * h * w, 1, -1).to(x.device)
        freqs_sp = freqs_t = None
        if self.attn_factorized:
            freqs_sp = torch.cat([
                self.freqs[0][0:1].view(1, 1, 1, -1).expand(1, h, w, -1),
                self.freqs[1][:h].view(1, h, 1, -1).expand(1, h, w, -1),
                self.freqs[2][:w].view(1, 1, w, -1).expand(1, h, w, -1),
            ], dim=-1).reshape(h * w, 1, -1).to(x.device)
            freqs_t = torch.cat([
                self.freqs[0][:f].view(f, 1, 1, -1).expand(f, 1, 1, -1),
                self.freqs[1][0:1].view(1, 1, 1, -1).expand(f, 1, 1, -1),
                self.freqs[2][0:1].view(1, 1, 1, -1).expand(f, 1, 1, -1),
            ], dim=-1).reshape(f, 1, -1).to(x.device)
        if vdm.shape[1] != f * hw:
            raise ValueError(f"shared RoPE q(track)/k(VDM); VDM tokens ({vdm.shape[1]}) must equal track "
                             f"tokens ({f * hw}). Align the grids.")
        for blk in self.txt_preamble:
            vdm = blk(vdm, freqs)
        _freqs = {"global": freqs, "spatial": freqs_sp, "temporal": freqs_t} if self.attn_factorized else {"global": freqs}
        def _run(blk, t, fr, vc):
            if self.training and use_gradient_checkpointing:
                return torch.utils.checkpoint.checkpoint(blk, t, vdm, vc, fr, f, hw, use_reentrant=False)  # pass blk directly (consistent w/ the closure-bind fix)
            return blk(t, vdm, vc, fr, f, hw)
        # build the fused token stream `img` (skip track_embedder entirely in the early-separate path so no
        # param is left unused under DDP).
        if self.early_sep > 0:                                    # modality-forcing: separate depth/track streams
            xd = self.depth_in(_patchify(x[:, 0:1])); xt = self.track_in(_patchify(x[:, 1:4]))   # per-modality patch-Linear
            for db, tb in zip(self.depth_early, self.track_early):
                xd = _run(db, xd, _freqs[db.attn_scope], vec_d)
                xt = _run(tb, xt, _freqs[tb.attn_scope], vec_t)
            img = self.fuse_norm(xd + xt)                         # FUSE -> shared trunk
        else:
            img = self.track_embedder(_patchify(x))
            local = self._local_condition_tokens(local_rgb, vdm_features, f, h, w)
            if local is not None:
                img = img + local
        for blk in self.noise_refiner:
            img = blk(img, vec_shared, freqs)
        shared_taps = []
        for _i, blk in enumerate(self.cross_blocks):              # shared trunk (all blocks if split_at==0)
            img = _run(blk, img, _freqs[blk.attn_scope], vec_shared)
            if _i in self.dpt_tap_idx:
                shared_taps.append(img)
        if self.split_at:                                         # diverge into separate depth/track streams
            d_img, t_img = img, img
            d_taps, t_taps = list(shared_taps), list(shared_taps)
            for _j, (db, tb) in enumerate(zip(self.depth_blocks, self.track_blocks)):
                d_img = _run(db, d_img, _freqs[db.attn_scope], vec_d)
                t_img = _run(tb, t_img, _freqs[tb.attn_scope], vec_t)
                if self.split_at + _j in self.dpt_tap_idx:
                    d_taps.append(d_img); t_taps.append(t_img)
        else:
            d_taps, t_taps = shared_taps, shared_taps
        depth = self.depth_head(d_taps, f, h, w, t_emb=vec_d)     # (B,1,f,H,W)
        track = self.track_head(t_taps, f, h, w, t_emb=vec_t)     # (B,3,f,H,W)
        return torch.cat([depth, track], dim=1)                   # (B,4,f,H,W) = [depth | track_xyz]


# "-B" config (matches TrackXJiT-B): head_dim = 768/8 = 96.
TRACK_JOINTJIT_B_CONFIG = dict(dim=768, ffn_dim=3072, num_heads=8, num_layers=12, patch_size=(1, 1, 1), txt_preamble_depth=2)
