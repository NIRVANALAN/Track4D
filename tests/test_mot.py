import os
os.environ.setdefault("TRACK4D_FLASH_ATTN_PROVIDER", "fa2")
os.environ.setdefault("DISABLE_FLASH_ATTN_3", "1")
from scripts.train.attention_provider import configure_attention_provider
configure_attention_provider()

import numpy as np
import pytest
import torch
from track4d.mot.pointmap_encoder import PointMapPatchEncoder
from track4d.mot.protocol import load_cache, normalize, windows
from track4d.mot.readout import TrackCraftOmegaDPTAdapter
from track4d.mot.transformer import TrackCraftMoT


def test_interleave_membership():
    count = np.zeros(49, int)
    for ids in windows():
        assert ids[0] == 0 and len(ids) in (10, 11)
        count[ids] += 1
    np.testing.assert_array_equal(count, [5]+[1]*48)
    with pytest.raises(ValueError):
        windows(50)


def test_pointmap_encoder_spatial_only_and_gradient():
    model = PointMapPatchEncoder()
    x = torch.randn(1, 3, 2, 32, 64, requires_grad=True)
    y = model(x)
    assert y.shape == (1, 48, 2, 2, 4)
    y.sum().backward()
    assert model.patch_projection.weight.grad.abs().sum() > 0
    with torch.no_grad():
        changed = x.clone()
        changed[:, :, 1] += 1
        torch.testing.assert_close(model(changed)[:, :, 0], y[:, :, 0])


def test_normalization_inverse_in_valid_depth_range():
    points = torch.randn(3, 3, 16, 16)
    points[2] = points[2].abs()+1
    maps, mean, radius = normalize(points, 80)
    torch.testing.assert_close(maps[0]*radius+mean[:, None, None, None], points)


def test_validity_weighted_cache(tmp_path):
    path = tmp_path/"source.npz"
    xyz = np.ones((3, 49, 2, 2), np.float32)
    xyz[:, :, 0, 0] = 999
    valid = np.ones((1, 49, 2, 2), np.uint8)
    valid[:, :, 0, 0] = 0
    np.savez(path, xyz_video_cond=xyz, xyz_video_valid_mask=valid,
             images=np.zeros((49, 3, 2, 2), np.float32), common_scale=np.float32(2))
    _, resized, mask, scale = load_cache(path, (4, 4))
    assert scale == 2 and torch.all(resized[mask.expand_as(resized)] <= 1.00001)
    assert torch.all(resized[~mask.expand_as(resized)] == 0)


def test_readout_checkpoint_visibility_topology():
    head = TrackCraftOmegaDPTAdapter(tap_dim=32, patch_size=32,
        visibility_head=True, separate_visibility_head=True,
        hard_zero_query=False, residual_activation="identity")
    assert len(head.state_dict()) == 62
    assert head.hard_zero_query is False


def test_private_expert_forward_backward_on_tiny_world(monkeypatch):
    """Exercise real joint-attention logic cheaply; CPU uses native SDPA."""
    from diffsynth.models import wan_video_dit as wan
    from torch.nn import functional as F
    def cpu_attention(q, k, v, num_heads, compatibility_mode=False):
        def heads(x):
            return x.reshape(x.shape[0], x.shape[1], num_heads, -1).transpose(1, 2)
        result = F.scaled_dot_product_attention(heads(q), heads(k), heads(v))
        return result.transpose(1, 2).reshape(q.shape)
    monkeypatch.setattr(wan, "flash_attention", cpu_attention)
    dit = wan.WanModel(dim=32, in_dim=96, ffn_dim=64, out_dim=48,
        text_dim=32, freq_dim=16, eps=1e-6, patch_size=(1, 2, 2),
        num_heads=4, num_layers=4, has_image_input=False)
    mot = TrackCraftMoT(dit, motion_hidden_dim=16, motion_ffn_dim=32,
        row_encoder="vae", query_patch_size=32, tap_layers=(0, 1, 2, 3),
        fastwam_init=False, gradient_checkpointing=False)
    taps, shape = mot(dit, torch.randn(1, 48, 2, 4, 4),
        torch.randn(1, 48, 2, 4, 4), torch.randn(1, 8, 32), torch.ones(1))
    assert shape == (2, 2, 2)
    assert len(taps) == 4 and taps[-1].shape == (1, 2, 4, 16)
    taps[-1].square().mean().backward()
    assert torch.isfinite(mot.motion.blocks[0].self_attn.q.weight.grad).all()
    assert mot.motion.blocks[0].self_attn.q.weight.grad.abs().sum() > 0
    assert dit.blocks[0].self_attn.q.weight.grad.abs().sum() > 0
    assert mot.motion.blocks[0].self_attn.q.weight is not dit.blocks[0].self_attn.q.weight


def test_inactive_world_tail_is_frozen_not_ignored_by_loader():
    from peft import LoraConfig, inject_adapter_in_model
    from diffsynth.models.wan_video_dit import WanModel
    from track4d.mot.model import freeze_inactive_world_tail
    dit = WanModel(dim=32, in_dim=96, ffn_dim=64, out_dim=48,
        text_dim=32, freq_dim=16, eps=1e-6, patch_size=(1, 2, 2),
        num_heads=4, num_layers=4, has_image_input=False)
    dit.requires_grad_(False)
    inject_adapter_in_model(LoraConfig(r=2, lora_alpha=2,
        target_modules=["q", "k", "v", "o", "ffn.0", "ffn.2"]), dit)
    frozen = freeze_inactive_world_tail(dit, 3)
    assert len(frozen) == 14 and all(n.startswith("blocks.3.") for n in frozen)
    parameters = dict(dit.named_parameters())
    assert all(not parameters[n].requires_grad for n in frozen)
    assert dit.blocks[3].self_attn.q.lora_A.default.weight.requires_grad
    assert dit.blocks[3].self_attn.k.lora_A.default.weight.requires_grad
    assert dit.blocks[3].self_attn.v.lora_A.default.weight.requires_grad
