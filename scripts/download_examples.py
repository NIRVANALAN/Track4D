"""Download pinned examples or scoring tensors, without model weights or GPUs."""

import argparse
from concurrent.futures import ThreadPoolExecutor
import hashlib
import json
from pathlib import Path
import shutil
from huggingface_hub import hf_hub_download


def digest(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as f:
        for b in iter(lambda: f.read(8 << 20), b""):
            h.update(b)
    return h.hexdigest()


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument(
        "groups",
        nargs="+",
        choices=["ncmv", "rtv", "reg", "metrics", "training", "all"],
    )
    p.add_argument("--output-dir", default="data/examples", type=Path)
    p.add_argument(
        "--manifest",
        type=Path,
        default=Path(__file__).resolve().parents[1] / "examples/release.json",
    )
    args = p.parse_args()
    spec = json.loads(args.manifest.read_text())
    groups = set(
        ["ncmv", "rtv", "reg", "metrics", "training"]
        if "all" in args.groups
        else args.groups
    )
    root = args.output_dir.resolve()
    root.mkdir(parents=True, exist_ok=True)
    records = {}

    def remote(name):
        return Path(
            hf_hub_download(
                spec["repo_id"], spec["prefix"] + "/" + name, revision=spec["revision"]
            )
        )

    def install(source, name, expected):
        path = Path(name)
        if path.is_absolute() or ".." in path.parts:
            raise ValueError(f"Invalid artifact path: {name}")
        dest = root / path
        if dest.exists():
            if digest(dest) != expected:
                raise ValueError(
                    f"Existing file has wrong SHA256; move it aside: {dest}"
                )
            return
        if digest(source) != expected:
            raise ValueError(f"Hub file has wrong SHA256: {name}")
        dest.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(source, dest)

    for folder in ("demos", "scoring", "train_debug"):
        if folder == "demos" and not groups.intersection(["ncmv", "rtv", "reg"]):
            continue
        if folder == "scoring" and "metrics" not in groups:
            continue
        if folder == "train_debug" and "training" not in groups:
            continue
        path = remote(folder + "/manifest.json")
        expected = spec["manifest_sha256"][folder]
        install(path, folder + "/manifest.json", expected)
        manifest = json.loads(path.read_text())
        if folder == "scoring":
            for variant in manifest["variants"].values():
                for ds in variant["datasets"].values():
                    for case in ds["cases"]:
                        records[folder + "/" + case["file"]] = case["sha256"]
        else:
            for name, item in manifest["files"].items():
                if folder == "train_debug" or name.split("/")[0] in groups:
                    records[folder + "/" + name] = item["sha256"]

    def fetch(item):
        name, expected = item
        dest = root / name
        if dest.exists():
            if digest(dest) != expected:
                raise ValueError(f"Existing file has wrong SHA256: {dest}")
            return
        install(remote(name), name, expected)

    with ThreadPoolExecutor(max_workers=4) as pool:
        list(pool.map(fetch, records.items()))
    print(f'[verified] {len(records)} files at {root}; HF revision {spec["revision"]}')
    if "metrics" in groups:
        print(
            f"Next: python scripts/eval/replay_scoring_bundle.py --root {root}/scoring --check"
        )


if __name__ == "__main__":
    main()
