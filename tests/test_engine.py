"""CPU checks for the downstream objectives and choice scorer, using synthetic sessions."""

from copy import deepcopy
from dataclasses import dataclass
from math import log

import pytest
import torch

from memdelta.engine import evaluate, stage_steps, train_stage
from memdelta.writer import MemDelta


@dataclass
class Sample:
    item_id: str = "sample"
    group: str = "example"
    gold_index: int = 0
    length: int = 3
    history_id: str | None = None
    label_ids: tuple[int, ...] = (1, 3)

    @property
    def input_ids(self):
        return torch.tensor([[0]])

    def events(self):
        generator = torch.Generator().manual_seed(2)
        return [torch.randn(1, 2, 1, 2, 4, generator=generator) for _ in range(self.length)]


def reader(state, ids):
    return state.mean(dim=(0, 1, 2, 3))


def test_stage_budgets():
    assert stage_steps("prefeval", "initial", 7380) == 36900
    for bench, expected in [
        ("prefeval", [2000, 7380, 9380]),
        ("personamem_v2", [3500, 5000, 8500]),
        ("perma", [24, 24, 48]),
    ]:
        actual = [stage_steps(bench, stage, 12) for stage in ("gate", "adapt", "continue")]
        assert actual == expected
    with pytest.raises(ValueError):
        stage_steps("prefeval", "gate", 1, steps=2, epochs=1)


@pytest.mark.parametrize("stage", ["initial", "gate", "adapt", "continue"])
def test_gradient_scope_and_objective(stage):
    model = MemDelta(d_latent=4)
    ex = Sample()
    old = {k: v.detach().clone() for k, v in model.named_parameters()}
    state = None
    for event in ex.events():
        if stage in {"gate", "adapt"}:
            state = model.update(state, event)
        else:
            state = model.writer(state, event)
    expected = torch.nn.functional.cross_entropy(reader(state, ex.input_ids), torch.tensor(1))
    # Only two non-initial weights enter the mean. Both start at 0.5.
    if stage == "gate":
        expected = expected + 0.06 * 0.5
    report = train_stage(model, reader, [ex], stage=stage, benchmark="prefeval", steps=1)
    assert report["steps"] == 1
    assert report["loss"] == pytest.approx(expected.item())
    active = "gate." if stage == "gate" else "writer."
    changed = {k for k, v in model.named_parameters() if not torch.equal(v, old[k])}
    assert changed and all(k.startswith(active) for k in changed)
    for key, value in model.named_parameters():
        assert value.requires_grad == key.startswith(active)
        if not value.requires_grad:
            assert value.grad is None


def test_penalty_keeps_answer_gradient_through_prior_writes():
    model = MemDelta(d_latent=4)
    with torch.no_grad():
        model.gate.skip_local.weight.fill_(0.2)
    manual = deepcopy(model)
    manual.writer.requires_grad_(False)
    ex = Sample(length=4)
    h = None
    weights = []
    for event in ex.events():
        if h is not None:
            weights.append(manual.step(h.detach(), event)[1].mean())
        h = manual.update(h, event)
    ce = torch.nn.functional.cross_entropy(reader(h, ex.input_ids), torch.tensor(1))
    (ce + 0.06 * torch.stack(weights).mean()).backward()
    torch.nn.utils.clip_grad_norm_(manual.gate.parameters(), 1.0)
    train_stage(
        model, reader, [ex], benchmark="prefeval", stage="gate", steps=1, activation_checkpoint=True
    )
    for actual, expected in zip(model.gate.parameters(), manual.gate.parameters()):
        torch.testing.assert_close(actual.grad, expected.grad)


def test_full_vocab_training_and_restricted_evaluation():
    model = MemDelta(d_latent=4, gated=False)
    ex = Sample(gold_index=1)

    def biased_reader(state, ids):
        # The highest scoring token is not a legal answer.
        return torch.tensor([5.0, 0.0, 0.0, 1.0]) + state.sum() * 0

    metrics = train_stage(
        model, biased_reader, [ex], stage="initial", benchmark="prefeval", steps=1
    )
    assert metrics["loss"] == pytest.approx(log(torch.exp(torch.tensor(5.0)) + 2 + torch.e) - 1)
    records = []
    report = evaluate(
        model, biased_reader, [ex], benchmark="prefeval", on_prediction=records.append
    )
    assert report["accuracy"] == 100 and report["n"] == 1
    assert records[0]["prediction"] == 1


def test_perma_single_sessions_and_cosine_continuation():
    model = MemDelta(d_latent=4, gated=False)
    data = [Sample("single", length=1), Sample("multi")]
    fit = train_stage(model, reader, data, stage="initial", benchmark="perma", epochs=1)
    assert fit["steps"] == 2
    records = []
    control = train_stage(
        model, reader, data, stage="continue", benchmark="perma", on_step=records.append
    )
    assert control["steps"] == control["skipped"] == 4
    rates = [row["lr"] for row in records]
    assert rates[0] == 2.5e-4 and rates[0] > rates[1] > rates[2] > rates[3] > 2e-5
    with pytest.raises(ValueError, match="requires"):
        train_stage(model, reader, data, stage="gate", benchmark="perma")


def test_no_query_feedback_or_cross_history_reuse():
    state_log = []

    def recording_reader(state, ids):
        state_log.append(state)
        return reader(state, ids)

    examples = [
        Sample("a", history_id="one"),
        Sample("b", history_id="one"),
        Sample("c", history_id="two"),
    ]
    evaluate(MemDelta(4), recording_reader, examples, benchmark="personamem_v2")
    assert state_log[0] is state_log[1] and state_log[2] is not state_log[1]


def test_fail_closed_on_duplicate_or_invalid_labels():
    model = MemDelta(4)
    with pytest.raises(ValueError, match="Duplicate"):
        evaluate(model, reader, [Sample(), Sample()], benchmark="prefeval")
    with pytest.raises(ValueError, match="Invalid"):
        evaluate(model, reader, [Sample(label_ids=(1, 1))], benchmark="prefeval")
    with pytest.raises(ValueError, match="empty"):
        evaluate(model, reader, [], benchmark="prefeval")


def test_evaluation_reports_native_slices_and_per_user_accuracy():
    def choose_first(state, ids):
        return state.new_tensor([0.0, 1.0, 0.0, -1.0])

    model = MemDelta(4)
    examples = [Sample("a", "one"), Sample("b", "one"), Sample("c", "two", gold_index=1)]
    for ex, turns in zip(examples, [10, 70, 300]):
        ex.turn_count = turns
        ex.is_self = turns == 70
        ex.is_current = turns != 300

    pref = evaluate(model, choose_first, examples, benchmark="prefeval")
    assert pref["by_turn"]["300"]["correct"] == 0
    assert pref["accuracy"] == pytest.approx(200 / 3)
    pm = evaluate(model, choose_first, examples, benchmark="personamem_v2")
    assert pm["by_slice"]["self"]["n"] == 1
    assert pm["by_slice"]["current"]["correct"] == 2
    assert pm["by_slice"]["withdrawn"]["n"] == 1
    perma = evaluate(model, choose_first, examples, benchmark="perma")
    assert perma["correct"] == 2 and perma["accuracy"] == 50


def test_explicit_step_budget_counts_updates():
    model = MemDelta(4)
    examples = [Sample("a", length=1), Sample("b")]
    out = train_stage(model, reader, examples, stage="gate", benchmark="perma", steps=2)
    assert out["steps"] == 2 and out["skipped"] > 0
    with pytest.raises(ValueError, match="multi-session"):
        train_stage(model, reader, examples[:1], stage="adapt", benchmark="perma", steps=2)
