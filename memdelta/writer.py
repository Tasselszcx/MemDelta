"""MemDelta's recurrent writer and slot-level selective write gate.

Memory is an explicit tensor owned by the caller. Session encodings have shape
[layers, slots, d], [batch, layers, slots, d] or, with an additional module
axis, [batch, layers, modules, slots, d]. All maps share weights across slots.
"""

from __future__ import annotations

from collections.abc import Iterable

import torch
from torch import Tensor, nn
from torch.nn import functional as F


def _compare(state: Tensor, event: Tensor) -> tuple[Tensor, Tensor, Tensor]:
    """Return the normalized event, slot alignments, and interaction features."""
    shape = (event.shape[-1],)
    h = F.layer_norm(state.float(), shape)
    q = F.layer_norm(event.float(), shape)
    product = h * q
    return q, product.mean(-1), torch.cat((h, q, q - h, product), dim=-1)


def _zero_head(layer: nn.Linear, bias: float = 0.0) -> None:
    nn.init.zeros_(layer.weight)
    nn.init.constant_(layer.bias, bias)


def _subtract(state: Tensor, keys: Tensor, strengths: Tensor) -> Tensor:
    """Subtract projections sequentially. The learned directions may overlap."""
    for key, beta in zip(keys.chunk(2, dim=-1), strengths.chunk(2, dim=-1)):
        direction = F.normalize(key, dim=-1, eps=1e-6).to(state)
        component = (state * direction).sum(dim=-1, keepdim=True)
        state = state - beta * component * direction
    return state


class DeltaWriter(nn.Module):
    """Propose a candidate by revising the old state and merging new content.

    The standard writer supports projection subtraction on or off. The three
    capacity controls use projection=False. "wide" expands the residual MLP,
    "rpmem" uses coordinate interpolation alone, and "rpmem_wide" corrects
    only the retention logits.
    """

    def __init__(self, d_latent: int = 512, projection: bool = True, *, variant: str = "standard"):
        super().__init__()
        widths = {"standard": 64, "wide": 120, "rpmem": 0, "rpmem_wide": 144}
        if variant not in widths:
            raise ValueError(f"Unknown writer variant: {variant}")
        if variant != "standard" and projection:
            raise ValueError(f"{variant} requires projection=False")
        if d_latent < 1:
            raise ValueError("d_latent must be positive")
        self.d_latent = d_latent
        self.projection = projection
        self.variant = variant
        self.gate = nn.Linear(2 * d_latent, d_latent)
        _zero_head(self.gate, -2.0)

        # Extra heads should not change the training RNG stream for ablations.
        width = widths[variant]
        with torch.random.fork_rng(devices=[]):
            if width:
                self.in_proj = nn.Linear(4 * d_latent, width)
                if variant != "rpmem_wide":
                    self.out_q = nn.Linear(width, d_latent)
                    _zero_head(self.out_q)
                self.out_g = nn.Linear(width, d_latent)
                _zero_head(self.out_g)
            if projection:
                self.key_h = nn.Linear(d_latent, width)
                self.key_out = nn.Linear(width, 2 * d_latent)
                self.beta_out = nn.Linear(width, 2)
                _zero_head(self.beta_out, -3.5)

    def forward(self, state: Tensor | None, event: Tensor) -> Tensor:
        if event.ndim < 2 or event.size(-1) != self.d_latent:
            raise ValueError(f"Expected [..., slots, {self.d_latent}] session encoding")
        if state is not None and state.shape != event.shape:
            raise ValueError("State and event must have the same shape")
        q = event.to(self.gate.weight)
        h = torch.zeros_like(q) if state is None else state.to(q)
        proposal = q
        offset = 0.0
        if self.variant != "rpmem":
            q_norm, _, features = _compare(h, q)
            u = F.gelu(self.in_proj(features.to(q)))
            if self.variant != "rpmem_wide":
                rms = q.detach().float().square().mean(dim=-1, keepdim=True).sqrt()
                proposal = q + (rms * self.out_q(u).tanh()).to(q)
            if self.projection and state is not None:
                keys = self.key_out(F.gelu(self.key_h(q_norm.to(q))))
                h = _subtract(h, keys, self.beta_out(u).sigmoid().to(q))
            offset = (2 * self.out_g(u).tanh()).to(q)
        keep = torch.sigmoid(self.gate(torch.cat((h, proposal), dim=-1)) + offset)
        return keep * h + (1 - keep) * proposal

    def update(self, state: Tensor | None, event: Tensor) -> Tensor:
        """Support the session-by-session RPMem writer interface."""
        return self(state, event)


class SelectiveWriteGate(nn.Module):
    """Predict one acceptance weight per slot using local and session features."""

    def __init__(self, d_latent: int = 512):
        super().__init__()
        with torch.random.fork_rng(devices=[]):
            self.skip_in = nn.Linear(4 * d_latent, 32)
            self.skip_mlp = nn.Sequential(nn.Linear(71, 32), nn.GELU(), nn.Linear(32, 1))
            self.skip_local = nn.Linear(32, 1)
            _zero_head(self.skip_mlp[-1])
            _zero_head(self.skip_local)

    def forward(self, state: Tensor, event: Tensor, candidate: Tensor) -> Tensor:
        if state.shape != event.shape or candidate.shape != event.shape:
            raise ValueError("State, event, and candidate must have the same shape")
        _, alignment, features = _compare(state, event)
        local = F.gelu(self.skip_in(features.to(self.skip_in.weight)))
        # Pool layer, module and slot dimensions independently for each user.
        first_axis = 1 if event.ndim >= 4 else 0
        axes = tuple(range(first_axis, event.ndim - 1))

        def rms(x: Tensor) -> Tensor:
            return x.float().square().mean(-1).mean(axes).sqrt().unsqueeze(-1)

        # Only the five scale and drift statistics are detached on the CE path.
        with torch.no_grad():
            h_scale = rms(state)
            drift = rms(candidate - state) / h_scale.clamp_min(1e-5)
            cosine = F.normalize(candidate.float(), dim=-1) * F.normalize(state.float(), dim=-1)
            stats = (
                rms(event),
                h_scale,
                rms(event - state),
                drift,
                cosine.sum(-1).mean(axes).unsqueeze(-1),
            )
        session = torch.cat(
            (
                local.mean(axes),
                (local.var(axes, unbiased=False) + 1e-6).sqrt(),
                alignment.mean(axes).unsqueeze(-1),
                alignment.amax(axes).unsqueeze(-1),
                *stats,
            ),
            dim=-1,
        )
        logit = self.skip_mlp(session.to(self.skip_in.weight))
        logit = logit.reshape(*event.shape[:first_axis], *([1] * (len(axes) + 1)))
        return torch.sigmoid(logit + 0.25 * self.skip_local(local)).to(event)


class MemDelta(nn.Module):
    """Update an explicit memory state from a sequence of session encodings.

    Use None for a fresh history. The initial event passes through the writer
    with a zero previous state, then the whole candidate is accepted. Later
    sessions use the learned selective gate unless gated=False.
    """

    def __init__(
        self,
        d_latent: int = 512,
        projection: bool = True,
        gated: bool = True,
        *,
        variant: str = "standard",
    ):
        super().__init__()
        if variant != "standard" and gated:
            raise ValueError(f"{variant} requires gated=False")
        self.writer = DeltaWriter(d_latent, projection=projection, variant=variant)
        self.gate = SelectiveWriteGate(d_latent) if gated else None

    def step(self, state: Tensor | None, event: Tensor) -> tuple[Tensor, Tensor]:
        """Return the new state and acceptance weights, with gradients intact."""
        candidate = self.writer(state, event)
        if state is None or self.gate is None:
            return candidate, torch.ones_like(candidate[..., :1])
        h = state.to(candidate)
        pi = self.gate(h, event.to(candidate), candidate)
        return (1 - pi) * h + pi * candidate, pi

    def step_pi(self, state: Tensor | None, event: Tensor) -> Tensor | None:
        """Mean gate weight for the Stage 1 penalty, skipping the initial event.

        Detach the previous state only for this auxiliary pass. The task loss
        must use step() or update() to backpropagate through earlier writes.
        """
        if state is None or self.gate is None:
            return None
        h = state.detach()
        with torch.no_grad():
            candidate = self.writer(h, event)
        return self.gate(h.to(candidate), event.to(candidate), candidate).float().mean()

    def update(self, state: Tensor | None, event: Tensor) -> Tensor:
        """Write a single session. No previous activations are stored on the model."""
        return self.step(state, event)[0]

    def forward(self, events: Iterable[Tensor]) -> Tensor:
        """Consolidate a chronological iterable or a time-major tensor."""
        state = None
        for event in events:
            state = self.update(state, event)
        if state is None:
            raise ValueError("At least one session is required")
        return state
