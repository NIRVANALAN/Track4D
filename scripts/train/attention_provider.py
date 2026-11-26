"""Select one FlashAttention provider before framework imports.

Some environments install standalone FlashAttention-3 while xFormers also
ships a private FA3 extension. Importing both extensions in one process aborts
in C++ because they register the same Torch namespace. Entry points must call
``configure_attention_provider`` before importing Torch, Accelerate,
Diffusers, Transformers, or xFormers.
"""

from __future__ import annotations

import importlib.util
import os
import sys
from collections.abc import Iterable
from pathlib import Path


_ORIGINAL_FIND_SPEC = importlib.util.find_spec
_HIDDEN_PREFIXES: tuple[str, ...] = ()
_CONFIGURED_POLICY: str | None = None


def _matches_prefix(fullname: str, prefixes: Iterable[str]) -> bool:
    return any(fullname == prefix or fullname.startswith(f"{prefix}.") for prefix in prefixes)


def _find_spec_without_hidden_modules(fullname: str, package: str | None = None):
    if _matches_prefix(fullname, _HIDDEN_PREFIXES):
        return None
    return _ORIGINAL_FIND_SPEC(fullname, package)


def _hide_modules(prefixes: tuple[str, ...]) -> None:
    global _HIDDEN_PREFIXES
    _HIDDEN_PREFIXES = tuple(dict.fromkeys((*_HIDDEN_PREFIXES, *prefixes)))
    importlib.util.find_spec = _find_spec_without_hidden_modules
    # ``find_spec`` covers optional-dependency probes. The None sentinel also
    # makes a direct ``import <prefix>`` fail before its extension is loaded.
    for prefix in prefixes:
        if prefix in sys.modules and sys.modules[prefix] is not None:
            raise RuntimeError(
                f"cannot hide attention provider {prefix!r}: it was imported before "
                "configure_attention_provider()"
            )
        sys.modules[prefix] = None


def _auto_policy_for_installed_extensions() -> str:
    """Choose a non-conflicting default without importing either extension."""
    standalone_fa3 = (
        _ORIGINAL_FIND_SPEC("flash_attn_interface") is not None
        or _ORIGINAL_FIND_SPEC("flash_attn_3") is not None
    )
    xformers_spec = _ORIGINAL_FIND_SPEC("xformers")
    xformers_bundled_fa3 = False
    if xformers_spec is not None:
        for location in xformers_spec.submodule_search_locations or ():
            if (Path(location) / "flash_attn_3").exists():
                xformers_bundled_fa3 = True
                break
    if standalone_fa3 and xformers_bundled_fa3:
        return "fa2"
    return "auto"


def configure_attention_provider(policy: str | None = None) -> str:
    """Apply the process-wide provider policy and return its normalized name.

    ``auto`` preserves historical behavior unless both standalone FA3 and xFormers bundled FA3 are installed; that unsafe combination automatically selects FA2. ``standalone_fa3`` prevents
    xFormers (and its bundled FA3 extension) from entering this process, so
    DiffSynth can safely use ``flash_attn_interface``. ``fa2`` hides standalone
    FA3 and leaves the existing ``flash_attn`` fallback available.
    """

    global _CONFIGURED_POLICY
    normalized = (
        policy
        if policy is not None
        else os.environ.get("TRACK4D_FLASH_ATTN_PROVIDER", "auto")
    ).strip().lower()
    aliases = {
        "standalone_fa3": "standalone_fa3",
        "fa3": "standalone_fa3",
        "flash_attn_3": "standalone_fa3",
        "flash_attn3": "standalone_fa3",
        "fa2": "fa2",
        "flash_attn_2": "fa2",
        "flash_attn2": "fa2",
        "auto": "auto",
    }
    if normalized not in aliases:
        raise ValueError(
            "TRACK4D_FLASH_ATTN_PROVIDER must be one of "
            "{auto, standalone_fa3, fa3, fa2}; "
            f"got {normalized!r}"
        )
    if policy is not None:
        os.environ["TRACK4D_FLASH_ATTN_PROVIDER"] = normalized
    normalized = aliases[normalized]
    if normalized == "auto":
        normalized = _auto_policy_for_installed_extensions()
    if _CONFIGURED_POLICY is not None:
        if normalized != _CONFIGURED_POLICY:
            raise RuntimeError(
                "attention provider was already configured as "
                f"{_CONFIGURED_POLICY!r}, cannot change it to {normalized!r}"
            )
        return normalized

    if normalized == "standalone_fa3":
        _hide_modules(("xformers",))
        os.environ.pop("DISABLE_FLASH_ATTN_3", None)
        detail = "standalone FA3 enabled; xformers and bundled FA3 hidden"
    elif normalized == "fa2":
        os.environ["DISABLE_FLASH_ATTN_3"] = "1"
        _hide_modules(("flash_attn_3", "flash_attn_interface"))
        detail = "standalone FA3 hidden; DiffSynth FA2 fallback enabled"
    else:
        detail = "historical automatic selection"

    _CONFIGURED_POLICY = normalized
    print(f"[AttentionProvider] policy={normalized}; {detail}", flush=True)
    return normalized
