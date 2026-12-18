"""Adapter readout and session preprocessing via the pinned RPMem checkout."""

from __future__ import annotations

import os
import subprocess
import sys
from pathlib import Path

import torch

from .checkpoint import digest

RPMEM_REVISION = "9b73f99e7ed45f67cf30bdb3ea8b0f5b4a745fc0"


def select_upstream(root: Path) -> None:
    root = root.resolve()
    if not (root / "rpmem" / "model.py").is_file() or not (root / "experiments").is_dir():
        raise ValueError("Set --upstream to the RPMem source checkout (see README)")
    if (root / ".git").exists():
        rev = subprocess.check_output(["git", "-C", str(root), "rev-parse", "HEAD"], text=True)
        if rev.strip() != RPMEM_REVISION:
            raise ValueError(f"Use RPMem revision {RPMEM_REVISION}")
    sys.path.insert(0, str(root))
    import rpmem

    if Path(rpmem.__file__).resolve().parent != root / "rpmem":
        raise RuntimeError("A different RPMem runtime was imported before --upstream")


def encode(args) -> None:
    """Launch the benchmark's own encoder with the original segmentation defaults."""
    script = args.upstream / "experiments" / args.benchmark / "precompute_phase2_latents.py"
    env = os.environ.copy()
    env["PYTHONPATH"] = os.pathsep.join(
        part for part in (str(args.upstream.resolve()), env.get("PYTHONPATH")) if part
    )
    perma = args.benchmark == "perma"
    if perma:
        env["PERMA_DATA_ROOT"] = str(args.data.resolve())
    cmd = [sys.executable, str(script.resolve()), "--checkpoint", str(args.compiler.resolve())]
    cmd.extend(["--variant", args.variant] if perma else ["--data-root", str(args.data.resolve())])

    def flag(name):
        return "--" + (name if perma else name.replace("_", "-"))

    cmd.extend(
        [
            flag("checkpoint_sha256"),
            digest(args.compiler),
            flag("output_dir"),
            str(args.latents.resolve()),
            "--no-use_flash_attn" if perma else "--no-use-flash-attn",
        ]
    )
    for attr in ("base_model", "ctx_encoder"):
        if value := getattr(args, attr):
            cmd.extend([flag(attr + "_path"), value])
    if args.latents.exists() and any(args.latents.iterdir()):
        raise FileExistsError("Choose a fresh latent directory for this compiler and split")
    subprocess.run(cmd, env=env, check=True)


def load_reader(args):
    from rpmem import RPMemModel

    return (
        RPMemModel.from_checkpoint(
            str(args.compiler),
            device=args.device,
            base_model_path=args.base_model,
            ctx_encoder_path=args.ctx_encoder,
            use_flash_attn=False,
            first_session_rule="gate_zero_state",
        )
        .requires_grad_(False)
        .eval()
    )


class Reader:
    """Bind one history for a single differentiable multiple-choice forward pass."""

    def __init__(self, model):
        self.model = model

    def __call__(self, state: torch.Tensor, input_ids: torch.Tensor) -> torch.Tensor:
        # The reader parameters are frozen. Autograd must still reach the writer.
        try:
            self.model.apply_memory(state)
            output = self.model.base_model(
                input_ids=input_ids.to(self.model.device), use_cache=False
            )
            return output.logits[0, -1].float()
        finally:
            self.model.reset()


@torch.inference_mode()
def answer(model, writer, sessions, query: str, max_new_tokens: int) -> str:
    state = None
    for text in sessions:
        state = writer.update(state, model.encode_session(text, max_tokens=4096))
    if state is None:
        raise ValueError("Supply at least one session")
    try:
        model.apply_memory(state)
        return model.generate(query, max_new_tokens=max_new_tokens)
    finally:
        model.reset()
