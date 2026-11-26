# Repository-wide safety net for optional attention extensions. Executable
# entrypoints still configure this explicitly before importing Torch, but any
# direct ``import diffsynth`` in this checkout must obey the same process-wide
# policy before ``core`` can transitively import xFormers/FA3.
try:
    from scripts.train.attention_provider import configure_attention_provider
except ImportError:
    # Keep DiffSynth importable when installed outside the Track4D repository,
    # where the repository-local ``scripts`` package is intentionally absent.
    configure_attention_provider = None

if configure_attention_provider is not None:
    configure_attention_provider()

from .core import *
