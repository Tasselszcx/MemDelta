"""Portable writer-only checkpoints. Keep session data and compiler weights separate."""

from __future__ import annotations

import hashlib
import json
from dataclasses import asdict, dataclass
from pathlib import Path

import torch
from safetensors import safe_open
from safetensors.torch import save_file

from .writer import MemDelta


@dataclass(frozen=True)
class Run:
    compiler_sha256: str
    benchmark: str
    seed: int
    variant: str | None = None
    test_user: int | None = None


def digest(path: Path) -> str:
    sha = hashlib.sha256()
    with path.open("rb") as source:
        for chunk in iter(lambda: source.read(8 << 20), b""):
            sha.update(chunk)
    return sha.hexdigest()


def save_writer(path: Path, model: MemDelta, run: Run, stage: str, steps: int) -> None:
    if path.suffix != ".safetensors":
        raise ValueError("Writer files must end in .safetensors")
    if path.exists():
        raise FileExistsError(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    config = {
        "d_latent": model.writer.d_latent,
        "projection": model.writer.projection,
        "variant": model.writer.variant,
        "gated": model.gate is not None,
    }
    header = {
        "format": "memdelta-v1",
        "run": asdict(run),
        "model": config,
        "stage": stage,
        "steps": steps,
    }
    tensors = {k: v.detach().cpu().contiguous() for k, v in model.state_dict().items()}
    save_file(tensors, str(path), metadata={"memdelta": json.dumps(header, sort_keys=True)})


def load_writer(path: Path, *, compiler_sha256: str, device="cpu") -> tuple[MemDelta, Run, str]:
    with safe_open(str(path), framework="pt", device="cpu") as reader:
        header = json.loads((reader.metadata() or {}).get("memdelta", "{}"))
        if header.get("format") != "memdelta-v1":
            raise ValueError("Expected a MemDelta writer checkpoint")
        run = Run(**header["run"])
        if run.compiler_sha256 != compiler_sha256:
            raise ValueError("The writer and compiler digests do not match")
        model = MemDelta(**header["model"])
        keys = reader.keys()
        model.load_state_dict({name: reader.get_tensor(name) for name in keys}, strict=True)
    return model.to(device).eval(), run, header["stage"]


def start_stage(
    stage: str,
    run: Run,
    *,
    d_latent: int,
    source: Path | None = None,
    projection: bool = True,
    variant: str = "standard",
    device="cpu",
) -> MemDelta:
    """Branch from an initial writer or resume the frozen-gate adaptation stage."""
    torch.manual_seed(run.seed + (run.test_user or 0))
    if stage == "initial":
        if source is not None:
            raise ValueError("Initial training does not take a source writer")
        return MemDelta(d_latent, projection=projection, gated=False, variant=variant).to(device)
    if source is None or stage not in ("gate", "adapt", "continue"):
        raise ValueError("Select a training stage and provide its source checkpoint")
    if variant != "standard" or not projection:
        raise ValueError("Set architecture options only for the initial fit")
    writer, source_run, previous = load_writer(source, compiler_sha256=run.compiler_sha256)
    if source_run != run or writer.writer.d_latent != d_latent:
        raise ValueError("Source writer belongs to a different run or model")
    required = "gate" if stage == "adapt" else "initial"
    if previous != required or (writer.gate is not None) != (required == "gate"):
        raise ValueError(f"{stage} requires a checkpoint from {required}")
    if stage == "gate":
        if writer.writer.variant != "standard":
            raise ValueError("Train a gate only on the standard writer, with or without projection")
        model = MemDelta(d_latent, projection=writer.writer.projection, gated=True)
        model.writer.load_state_dict(writer.writer.state_dict())
        return model.to(device)
    return writer.to(device)
