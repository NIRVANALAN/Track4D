"""
Utilities for working with Stream3R datasets in inference/validation contexts.

This module provides helper functions to set up Stream3R dataloaders with
proper configuration and error handling.
"""

from pathlib import Path
from omegaconf import OmegaConf
from torch.utils.data import DataLoader


def setup_stream3r_dataloader(
    config_path: str,
    default_prompt: str = "A 3D scene with multiple views",
    depth_to_disparity: bool = True,
    normalize_depth: bool = True,
    depth_mode: str = "log_depth",
    logdepth_stats_path: str = None,
    pointmap_stats_path: str = None,
    num_workers: int = 0,
    batch_size: int = 1,
    shuffle: bool = False,
    use_val_datasets: bool = True,
    prediction_type: str = "depth",
):
    """
    Setup Stream3R dataloader from config file.

    This is a shared utility used by inference and visualization scripts to avoid
    code duplication. It handles:
    - Loading Stream3R config YAML
    - Creating base Stream3R dataset
    - Wrapping with Stream3RDatasetAdapter
    - Creating DataLoader with proper collate_fn
    - Calling set_epoch() to avoid sampling errors

    Args:
        config_path: Path to Stream3R dataset YAML config file
        default_prompt: Default prompt for samples without prompt
        depth_to_disparity: Convert depth to disparity (1/depth)
        normalize_depth: Normalize depth/disparity to [-1, 1]
        depth_mode: Depth processing mode ("disparity", "depth", or "log_depth")
                   NOTE: When prediction_type="pointmap", depth_mode is auto-set to "depth"
        logdepth_stats_path: Path to global log-depth statistics JSON (required for log_depth mode)
        pointmap_stats_path: Path to global pointmap statistics JSON (required for pointmap prediction)
        num_workers: Number of dataloader workers (0 recommended to avoid set_epoch() issues)
        batch_size: Batch size (typically 1 for Wan training/inference)
        shuffle: Whether to shuffle the dataset
        use_val_datasets: If True, use val_datasets; otherwise use train_datasets
        prediction_type: "depth" (predict depth/disparity) or "pointmap" (predict 3D points)

    Returns:
        tuple: (dataloader, adapted_dataset)
            - dataloader: PyTorch DataLoader with Stream3R data
            - adapted_dataset: The underlying Stream3RDatasetAdapter (useful for direct indexing)

    Example:
        >>> # For depth prediction
        >>> dataloader, dataset = setup_stream3r_dataloader(
        ...     config_path="configs/geo4d_datasets_480_49.yaml",
        ...     depth_mode="log_depth",
        ...     logdepth_stats_path="outputs/logdepth_stats.json",
        ...     prediction_type="depth",
        ... )
        >>> # For pointmap prediction
        >>> dataloader, dataset = setup_stream3r_dataloader(
        ...     config_path="configs/geo4d_datasets_480_49.yaml",
        ...     pointmap_stats_path="outputs/pointmap_stats.json",
        ...     prediction_type="pointmap",
        ... )
        >>> for batch in dataloader:
        ...     video = batch["video"]  # List of PIL images
        ...     disp_video = batch["disp_video"]  # List of PIL images (depth reference)
        ...     pointmap = batch.get("pointmap")  # Tensor (3, T, H, W) if available
    """
    # Load config
    config_path = Path(config_path).expanduser()
    if not config_path.exists():
        raise FileNotFoundError(f"Stream3R config not found: {config_path}")

    stream3r_cfg = OmegaConf.load(str(config_path))
    stream3r_cfg = OmegaConf.to_container(stream3r_cfg, resolve=True)

    # Get datasets (val or train)
    dm_cfg = stream3r_cfg.get("data_module") or {}
    if use_val_datasets:
        datasets = dm_cfg.get("validation_datasets") or stream3r_cfg.get("val_datasets")
        if not datasets:
            raise ValueError("Config must provide 'val_datasets' or 'validation_datasets'")
        dataset_type = "validation"
    else:
        datasets = dm_cfg.get("train_datasets") or stream3r_cfg.get("train_datasets")
        if not datasets:
            raise ValueError("Config must provide 'train_datasets'")
        dataset_type = "training"

    print(f"Loaded config from: {config_path}")
    print(f"{dataset_type.capitalize()} datasets: {len(datasets)} entries")

    # Build Stream3R DataLoader
    from diffsynth.data.stream3r.dust3r.datasets_cut3r import get_data_loader
    datasets_concat = " + ".join(datasets)

    base_loader = get_data_loader(
        datasets_concat,
        batch_size=batch_size,
        num_workers=num_workers,
        pin_mem=True,
        shuffle=shuffle,
        drop_last=False,
    )

    # Wrap with Stream3RDatasetAdapter
    from diffsynth.core.data.stream3r_adapter import Stream3RDatasetAdapter, wan_collate_fn

    base_dataset = base_loader.dataset

    # IMPORTANT: Stream3R dataset requires set_epoch() to be called before use
    # This is required by ResizedDataset to avoid assertion errors
    if hasattr(base_dataset, 'set_epoch'):
        base_dataset.set_epoch(0)

    adapted_dataset = Stream3RDatasetAdapter(
        base_dataset,
        default_prompt=default_prompt,
        depth_to_disparity=depth_to_disparity,
        normalize_depth=normalize_depth,
        depth_mode=depth_mode,
        logdepth_stats_path=logdepth_stats_path,
        pointmap_stats_path=pointmap_stats_path,
        repeat=1,
        prediction_type=prediction_type,
    )

    # Clean up base_loader to avoid resource leaks
    try:
        if hasattr(base_loader, '_iterator') and base_loader._iterator is not None:
            base_loader._iterator._shutdown_workers()
    except:
        pass
    del base_loader

    # Create new dataloader with adapted dataset
    # IMPORTANT: Use wan_collate_fn to properly handle PIL images
    # The default PyTorch collate_fn cannot handle PIL.Image objects
    dataloader = DataLoader(
        adapted_dataset,
        batch_size=batch_size,
        num_workers=num_workers,
        pin_memory=True,
        shuffle=shuffle,
        collate_fn=wan_collate_fn,  # Handle PIL images properly
    )

    return dataloader, adapted_dataset
