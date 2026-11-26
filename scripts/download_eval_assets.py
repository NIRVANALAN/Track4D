#!/usr/bin/env python
"""Download reproducible Track4D evaluation assets from Hugging Face."""

from __future__ import annotations

import argparse
from pathlib import Path

from huggingface_hub import snapshot_download


REPO_ID = "yslan/Track4D-2026"
GROUPS = {
    "worldtrack": "evaluation/worldtrack_release/**",
    "stream3r": "evaluation/stream3r_short256_49f/**",
}


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Download selected NPZ/JSON/MP4 evaluation groups into one stable tree."
    )
    parser.add_argument("groups", nargs="+", choices=sorted(GROUPS) + ["all"])
    parser.add_argument("--output-dir", type=Path, default=Path("data"))
    parser.add_argument("--repo-id", default=REPO_ID)
    args = parser.parse_args()

    groups = sorted(GROUPS) if "all" in args.groups else list(dict.fromkeys(args.groups))
    patterns = [GROUPS[group] for group in groups]
    root = snapshot_download(
        repo_id=args.repo_id,
        allow_patterns=patterns,
        local_dir=args.output_dir,
    )
    print(f"[ok] groups={','.join(groups)} root={root}")


if __name__ == "__main__":
    main()
