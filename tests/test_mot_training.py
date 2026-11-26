import os

os.environ.setdefault("TRACK4D_FLASH_ATTN_PROVIDER", "fa2")
os.environ.setdefault("DISABLE_FLASH_ATTN_3", "1")
from scripts.train.attention_provider import configure_attention_provider

configure_attention_provider()

import itertools
import json
import numpy as np
import pytest
import torch
from track4d.mot.training import WindowDataset, InfiniteWindowSampler, objective


def test_infinite_sampler_rank_shards_and_resume():
    for size in (1, 2, 7):
        full = list(itertools.islice(InfiniteWindowSampler(size, 42), 40))
        ranks = [
            list(itertools.islice(InfiniteWindowSampler(size, 42, r, 2), 20))
            for r in (0, 1)
        ]
        assert [v for pair in zip(*ranks) for v in pair] == full
        for r in (0, 1):
            continued = list(
                itertools.islice(InfiniteWindowSampler(size, 42, r, 2, 5), 15)
            )
            assert continued == ranks[r][5:]


def test_training_objective_gt_anchor_and_both_heads():
    target = torch.randn(1, 3, 11, 4, 4)
    valid = torch.ones(1, 11, 4, 4, dtype=torch.bool)
    residual = (target - target[:, :, :1]).clone().requires_grad_()
    confidence = torch.zeros(1, 11, 4, 4, requires_grad=True)
    visibility = torch.zeros_like(confidence, requires_grad=True)
    outputs = dict(
        residual=residual, confidence_logits=confidence, visibility_logits=visibility
    )
    kwargs = dict(
        alpha=0.2,
        dynamic_multiplier=10.0,
        dynamic_threshold=0.05,
        visibility_weight=1.0,
    )
    loss, parts = objective(outputs, target, valid, valid, valid, **kwargs)
    shifted, parts2 = objective(outputs, target + 100, valid, valid, valid, **kwargs)
    torch.testing.assert_close(loss, shifted, atol=3e-5, rtol=0)
    loss.backward()
    assert (
        residual.grad is not None
        and confidence.grad.abs().sum() > 0
        and visibility.grad.abs().sum() > 0
    )


def test_window_dataset_rejects_eval_and_bad_shapes(tmp_path):
    manifest = tmp_path / "manifest.json"
    spec = dict(
        schema="track4d-mot-window-v1",
        split="eval",
        coordinate_system="camera_first",
        samples=["a.npz"],
    )
    manifest.write_text(json.dumps(spec))
    with pytest.raises(ValueError, match="train-split"):
        WindowDataset(manifest)
    spec["split"] = "train"
    manifest.write_text(json.dumps(spec))
    np.savez(
        tmp_path / "a.npz",
        rgb=np.zeros((11, 3, 32, 32), np.float32),
        geometry=np.zeros((3, 11, 32, 32), np.float32),
        target=np.zeros((3, 11, 32, 32), np.float32),
        valid=np.ones((11, 32, 32), bool),
        visible=np.ones((11, 32, 32), bool),
        visibility_known=np.ones((11, 32, 32), bool),
        frame_ids=np.arange(11),
    )
    sample = WindowDataset(manifest)[0]
    assert sample["rgb"].shape == (11, 3, 32, 32) and sample["valid"].all()
