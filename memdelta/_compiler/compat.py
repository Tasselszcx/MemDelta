# Adapted from Quark-Medical/RPMem (9b73f99e7ed4) under Apache-2.0.
# See NOTICE and licenses/RPMem-Apache-2.0.txt for upstream attribution.

"""Loading of trusted compiler checkpoints without requiring an external rpmem install."""

from __future__ import annotations

import pickle
from types import SimpleNamespace

import torch

from memdelta._compiler import config


class _CompilerConfigUnpickler(pickle.Unpickler):
    """Remap legacy memlora.config and rpmem.config dataclasses to bundled classes."""

    _CONFIG_CLASSES = {
        "MemLoRAConfig": config.RPMemConfig,
        "RPMemConfig": config.RPMemConfig,
        "LoRAConfig": config.LoRAConfig,
        "PerceiverConfig": config.PerceiverConfig,
        "HeadConfig": config.HeadConfig,
        "GateConfig": config.GateConfig,
    }

    def find_class(self, module: str, name: str):
        if module in ("memlora.config", "rpmem.config") and name in self._CONFIG_CLASSES:
            return self._CONFIG_CLASSES[name]
        return super().find_class(module, name)


_compat_pickle = SimpleNamespace(
    __name__="memdelta_compiler_pickle",
    Unpickler=_CompilerConfigUnpickler,
    load=pickle.load,
    loads=pickle.loads,
)


def load_compiler_checkpoint(path, *, map_location="cpu") -> dict:
    """Read a trusted single-session compiler checkpoint (dict or legacy config objects)."""
    value = torch.load(
        path,
        map_location=map_location,
        weights_only=False,
        pickle_module=_compat_pickle,
    )
    if not isinstance(value, dict):
        raise TypeError("compiler checkpoint must contain a dictionary")
    return value
