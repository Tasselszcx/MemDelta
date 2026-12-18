"""Tensor-only regression tests for the writer, controls and gate."""

import pytest
import torch
from torch.nn import functional as F

from memdelta.writer import DeltaWriter, MemDelta, _subtract


@pytest.mark.parametrize(
    "variant,projection,gated,parameters",
    [
        ("rpmem", False, False, 524_800),
        ("rpmem_wide", False, False, 894_096),
        ("wide", False, False, 894_584),
        ("standard", False, False, 722_496),
        ("standard", False, True, 790_434),
        ("standard", True, False, 822_018),
        ("standard", True, True, 889_956),
    ],
)
def test_parameter_counts(variant, projection, gated, parameters):
    model = MemDelta(projection=projection, gated=gated, variant=variant)
    assert sum(p.numel() for p in model.parameters()) == parameters


def test_sequential_projections():
    # The second direction overlaps the first, so it must use the revised state.
    h = torch.tensor([[2.0, 1.0, 3.0]])
    keys = torch.tensor([[1.0, -1.0, 0.0, 1.0, 0.0, 0.0]])
    revised = _subtract(h, keys, torch.tensor([[0.5, 0.5]]))
    torch.testing.assert_close(revised, torch.tensor([[0.875, 1.25, 3.0]]))
    assert torch.linalg.vector_norm(revised) <= torch.linalg.vector_norm(h)
    torch.testing.assert_close(_subtract(h, keys * 0, torch.ones(1, 2)), h)


def test_first_session_and_gate_initialization():
    model = MemDelta(d_latent=8)
    event = torch.randn(2, 3, 1, 4, 8)
    first, pi = model.step(None, event)
    assert pi.shape == event.shape[:-1] + (1,)
    torch.testing.assert_close(pi, torch.ones_like(pi))
    torch.testing.assert_close(first, torch.sigmoid(torch.tensor(2.0)) * event)
    state, pi = model.step(first, event)
    torch.testing.assert_close(pi, torch.full_like(pi, 0.5))
    torch.testing.assert_close(state, (first + model.writer(first, event)) / 2)
    assert model.step_pi(None, event) is None


@pytest.mark.parametrize("variant", ["rpmem", "rpmem_wide"])
def test_coordinate_controls(variant):
    model = MemDelta(8, projection=False, gated=False, variant=variant)
    # Even after training, neither control changes the two interpolation endpoints.
    with torch.no_grad():
        for p in model.parameters():
            p.normal_(std=0.1)
    h, q = torch.randn(2, 3, 4, 8)
    out, pi = model.step(h, q)
    assert torch.all(out <= torch.maximum(h, q))
    assert torch.all(out >= torch.minimum(h, q))
    torch.testing.assert_close(pi, torch.ones_like(pi))


def test_manual_candidate_update():
    writer = DeltaWriter(8)
    with torch.no_grad():
        for p in writer.parameters():
            p.normal_(std=0.1)
    h, q = torch.randn(2, 3, 4, 8)
    hn, qn = F.layer_norm(h, (8,)), F.layer_norm(q, (8,))
    u = F.gelu(writer.in_proj(torch.cat([hn, qn, qn - hn, qn * hn], dim=-1)))
    keys = writer.key_out(F.gelu(writer.key_h(qn))).unflatten(-1, (2, 8))
    keys = F.normalize(keys, dim=-1, eps=1e-6)
    betas = writer.beta_out(u).sigmoid()
    revised = h
    for i in range(2):
        key = keys[..., i, :]
        revised = revised - (revised * key).sum(-1, True) * betas[..., i, None] * key
    proposal = q + q.square().mean(-1, True).sqrt() * writer.out_q(u).tanh()
    keep = torch.sigmoid(
        writer.gate(torch.cat([revised, proposal], -1)) + 2 * writer.out_g(u).tanh()
    )
    torch.testing.assert_close(writer(h, q), keep * revised + (1 - keep) * proposal)


def test_explicit_state_and_batch_independence():
    model = MemDelta(8)
    with torch.no_grad():
        for p in model.gate.parameters():
            p.normal_(std=0.1)
    events = torch.randn(4, 2, 3, 1, 4, 8)
    snapshot = model(events[:3])
    previous = snapshot.clone()
    expected = model(events)
    torch.testing.assert_close(model.update(snapshot, events[3]), expected)
    torch.testing.assert_close(snapshot, previous)
    for b in range(events.size(1)):
        single = model(events[:, b, :, 0])  # [time, layers, slots, width]
        torch.testing.assert_close(single, expected[b, :, 0])
    torch.testing.assert_close(model(events.flip(-2)), expected.flip(-2))


def test_penalty_detaches_previous_state_only_on_auxiliary_path():
    model = MemDelta(8)
    model.writer.requires_grad_(False)
    with torch.no_grad():
        model.gate.skip_local.weight.fill_(0.1)
        model.gate.skip_mlp[-1].weight.fill_(0.1)
    a, b, c = torch.randn(3, 1, 2, 1, 4, 8)
    previous = model([a, b])
    previous.retain_grad()
    state, pi = model.step(previous, c)
    penalty = model.step_pi(previous, c)
    torch.testing.assert_close(penalty, pi.mean())
    penalty.backward()
    assert previous.grad is None
    assert model.gate.skip_local.weight.grad.abs().sum() > 0
    model.zero_grad(set_to_none=True)
    state.square().mean().backward()
    assert previous.grad.abs().sum() > 0
    assert all(p.grad is None for p in model.writer.parameters())


def test_writer_receives_gradients_with_frozen_gate():
    model = MemDelta(8)
    model.gate.requires_grad_(False)
    model(torch.randn(3, 1, 2, 1, 4, 8)).square().mean().backward()
    assert all(p.grad is None for p in model.gate.parameters())
    assert model.writer.key_out.weight.grad.abs().sum() > 0
    assert model.writer.out_q.weight.grad.abs().sum() > 0


def test_invalid_inputs():
    model = MemDelta(8)
    with pytest.raises(ValueError, match="At least one"):
        model([])
    with pytest.raises(ValueError, match="same shape"):
        model.update(torch.randn(1, 8), torch.randn(2, 8))
    with pytest.raises(ValueError, match="projection"):
        MemDelta(8, variant="rpmem", gated=False)
    with pytest.raises(ValueError, match="gated"):
        MemDelta(8, projection=False, variant="wide")
