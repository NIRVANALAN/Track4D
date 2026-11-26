"""Resolve explicit ``hf://`` file references through the Hub cache."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Callable

from huggingface_hub import hf_hub_download


@dataclass(frozen=True)
class HFReference:
    repo_id: str
    filename: str
    revision: str | None = None


def parse_hf_uri(value: str) -> HFReference:
    """Parse ``hf://owner/repo[@revision]/path`` into a Hub reference."""
    if not value.startswith("hf://"):
        raise ValueError(f"not an hf:// URI: {value}")
    parts = value[5:].split("/")
    if len(parts) < 3 or not all(parts[:2]) or not "/".join(parts[2:]):
        raise ValueError(
            "hf:// references must be hf://owner/repo/path/to/file, got "
            f"{value!r}"
        )
    repo_name, separator, revision = parts[1].partition("@")
    return HFReference(
        repo_id=f"{parts[0]}/{repo_name}",
        filename="/".join(parts[2:]),
        revision=revision if separator else None,
    )


def resolve_hf_uri(value: str) -> str:
    """Return a local path, downloading only when ``value`` is an hf URI."""
    if not value.startswith("hf://"):
        return value
    ref = parse_hf_uri(value)
    return hf_hub_download(
        repo_id=ref.repo_id,
        filename=ref.filename,
        revision=ref.revision,
    )


def resolve_hf_references(
    value: Any,
    *,
    on_resolve: Callable[[str, str], None] | None = None,
) -> Any:
    """Recursively resolve hf URIs in an argparse-ready config container."""
    if isinstance(value, str) and value.startswith("hf://"):
        resolved = resolve_hf_uri(value)
        if on_resolve is not None:
            on_resolve(value, resolved)
        return resolved
    if isinstance(value, dict):
        return {
            key: resolve_hf_references(item, on_resolve=on_resolve)
            for key, item in value.items()
        }
    if isinstance(value, list):
        return [resolve_hf_references(item, on_resolve=on_resolve) for item in value]
    if isinstance(value, tuple):
        return tuple(resolve_hf_references(item, on_resolve=on_resolve) for item in value)
    return value
