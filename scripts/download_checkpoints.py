#!/usr/bin/env python
"""Download Track4D adapters from Hugging Face and verify their identities."""

from __future__ import annotations

import argparse
import hashlib
import shutil
from pathlib import Path

from huggingface_hub import hf_hub_download

from track4d.checkpoints import CHECKPOINTS, HF_REPO_ID


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(8 * 1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("names", nargs="*", choices=sorted(CHECKPOINTS), default=sorted(CHECKPOINTS))
    parser.add_argument("--output-dir", type=Path, default=Path("checkpoints"))
    parser.add_argument("--repo-id", default=HF_REPO_ID)
    args = parser.parse_args()

    names = args.names or sorted(CHECKPOINTS)
    for name in names:
        spec = CHECKPOINTS[name]
        destination = args.output_dir / spec["filename"]
        destination.parent.mkdir(parents=True, exist_ok=True)
        cached = Path(hf_hub_download(repo_id=args.repo_id, filename=spec["filename"]))
        if destination.resolve() != cached.resolve():
            shutil.copy2(cached, destination)
        actual_size = destination.stat().st_size
        actual_hash = sha256(destination)
        if actual_size != spec["bytes"] or actual_hash != spec["sha256"]:
            raise RuntimeError(f"integrity check failed for {name}: {destination}")
        print(f"[ok] {name}: {destination} ({actual_hash})")


if __name__ == "__main__":
    main()
