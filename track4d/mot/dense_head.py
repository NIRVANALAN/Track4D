"""Construct the already-vendored Omega DPT head in the normal package namespace."""
from .vendor.vggt_omega_dense_head import DenseHead


def build_dense_head(*, dim_in, patch_size, features, out_channels,
                     visibility_head, separate_visibility_head=False):
    return DenseHead(dim_in=dim_in, patch_size=patch_size, features=features,
        out_channels=list(out_channels), intermediate_layer_idx=[0, 1, 2, 3],
        out_dim=3, activation="identity",
        confidence_activation="identity" if visibility_head else "exp_plus_one",
        separate_visibility_head=separate_visibility_head)
