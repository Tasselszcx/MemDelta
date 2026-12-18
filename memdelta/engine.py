"""Train and evaluate a task-specific memory writer with a frozen answer reader.

The reader is a callable returning one vocabulary logit vector for (state, input_ids).
Its weights must be frozen while its forward pass still propagates gradients to state.
Each example loads its ordered session tensors lazily via events().
"""

from __future__ import annotations

import hashlib
import math
import random
from collections import defaultdict

import torch
import torch.nn.functional as F
from torch.utils.checkpoint import checkpoint

# Initial learning rate and final cosine learning rate. The initial fit is constant.
_LR = {
    "initial": (1e-3, 1e-3),
    "gate": (1.5e-3, 1e-4),
    "adapt": (2.5e-4, 2e-5),
    "continue": (2.5e-4, 2e-5),
}
_UPDATES = {
    "prefeval": {"gate": 2000, "adapt": 7380, "continue": 9380},
    "personamem_v2": {"gate": 3500, "adapt": 5000, "continue": 8500},
}
_PERMA_EPOCHS = {"gate": 2, "adapt": 2, "continue": 4}


def stage_steps(benchmark, stage, n_examples, *, steps=None, epochs=None):
    """Scheduled budget before dropping single-session PERMA continuation rows."""
    if benchmark not in (*_UPDATES, "perma") or stage not in _LR:
        raise ValueError(f"Unknown benchmark or stage: {benchmark}, {stage}")
    if n_examples < 1:
        raise ValueError("Training requires at least one example")
    if steps is not None and epochs is not None:
        raise ValueError("Specify either steps or epochs")
    if steps is not None or epochs is not None:
        count = steps if steps is not None else epochs
        if type(count) is not int or count <= 0:
            raise ValueError("The training budget must be a positive integer")
        return steps if steps is not None else epochs * n_examples
    if stage == "initial":
        return 5 * n_examples
    if benchmark == "perma":
        return _PERMA_EPOCHS[stage] * n_examples
    return _UPDATES[benchmark][stage]


def _training_order(examples, benchmark, stage, seed, test_user):
    """Yield shuffled passes, keeping PersonaMem questions from one history together."""
    indices = list(range(len(examples)))
    rng = random.Random(seed)
    by_history = defaultdict(list)
    if benchmark == "personamem_v2":
        for i, ex in enumerate(examples):
            by_history[ex.history_id].append(i)

    epoch = 0
    while True:
        if benchmark == "personamem_v2":
            histories = sorted(by_history)
            if stage == "initial":
                shuffle_seed = seed + (epoch + 1) * 1_000_003
                prefix = f"{seed}:{epoch + 1}"
            else:
                offset, tag = (202, "s2") if stage == "adapt" else (101, "s1")
                shuffle_seed = seed + offset + epoch * 1_000_003
                prefix = f"{tag}:{seed}" if epoch == 0 else f"{tag}:{seed}:{epoch}"
            random.Random(shuffle_seed).shuffle(histories)
            for history in histories:
                rows = by_history[history].copy()
                digest = hashlib.sha256(f"{prefix}:{history}".encode()).digest()
                random.Random(int.from_bytes(digest[:8], "big")).shuffle(rows)
                yield from rows
        elif benchmark == "perma" and stage == "initial":
            rng.shuffle(indices)
            yield from indices
        else:
            order = indices.copy()
            if benchmark == "perma":
                # The matched branch follows the same two passes as each gated stage.
                offset = 500 if stage == "adapt" else 0
                if stage == "continue" and epoch >= 2:
                    offset = 300
                shuffle_seed = seed + int(test_user or 0) + offset + 100 * epoch
            else:
                shuffle_seed = seed + (epoch + 1) * 1_000_003
            random.Random(shuffle_seed).shuffle(order)
            yield from order
        epoch += 1


def _rollout(model, events, *, gated, regularize=False, activation_checkpoint=False):
    """Keep the answer gradient through the entire history."""
    state = None
    penalties = []
    update = model.update if gated else model.writer
    for event in events:
        if regularize and state is not None:
            # Only this auxiliary path stops the gradient to the previous state.
            penalties.append(model.step_pi(state.detach(), event))
        if activation_checkpoint:
            state = checkpoint(update, state, event, use_reentrant=False, preserve_rng_state=False)
        else:
            state = update(state, event)
    if state is None:
        raise ValueError("A question requires a nonempty history")
    return state, torch.stack(penalties).mean() if penalties else None


def _answer(reader, state, example):
    """Return full vocabulary logits and the predicted index in the legal choices."""
    logits = reader(state, example.input_ids).float()
    if logits.ndim != 1:
        raise ValueError("reader must return a one-dimensional vocabulary logit vector")
    labels = example.label_ids
    if (
        len(labels) < 2
        or len(set(labels)) != len(labels)
        or not 0 <= example.gold_index < len(labels)
        or min(labels) < 0
        or max(labels) >= logits.numel()
    ):
        raise ValueError("Invalid choice labels or answer index")
    choices = logits[list(labels)]
    if not torch.isfinite(choices).all():
        raise FloatingPointError("Non-finite choice logits")
    return logits, int(choices.argmax().item())


def train_stage(
    model,
    reader,
    examples,
    *,
    stage,
    benchmark,
    seed=42,
    steps=None,
    epochs=None,
    lr=None,
    min_lr=None,
    penalty=0.06,
    test_user=None,
    on_step=None,
    activation_checkpoint=False,
):
    """Fit one stage in place, using one optimizer update per eligible question.

    Supply an ungated writer for the initial fit or matched continuation. If the
    model also has a gate, these two stages bypass it. For gate and adapt, the
    caller first loads the preceding checkpoint. PERMA uses an epoch budget and
    skips single-session rows after the initial fit.
    """
    budget = stage_steps(benchmark, stage, len(examples), steps=steps, epochs=epochs)
    gated = stage in {"gate", "adapt"}
    if gated and model.gate is None:
        raise ValueError(f"Stage {stage} requires a selective write gate")
    start, floor = _LR[stage]
    start = start if lr is None else lr
    floor = floor if min_lr is None else min_lr
    if not math.isfinite(start) or start <= 0 or not math.isfinite(penalty) or penalty < 0:
        raise ValueError("Invalid learning rate or penalty")
    if stage != "initial" and not 0 <= floor <= start:
        raise ValueError("min_lr must lie between zero and lr")

    model.zero_grad(set_to_none=True)
    model.requires_grad_(False).train()
    model.writer.train(stage != "gate")
    if model.gate is not None:
        model.gate.train(stage == "gate")
    active = model.gate if stage == "gate" else model.writer
    params = list(active.requires_grad_(True).parameters())
    optimizer = torch.optim.AdamW(params, lr=start, weight_decay=0.01)
    scheduler = None
    if stage != "initial":
        scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, budget, eta_min=floor)

    order = _training_order(examples, benchmark, stage, seed, test_user)
    updates = skipped = correct = 0
    total_loss = 0.0
    # PERMA's continuation schedule counts one pass through *all* rows as an
    # epoch, including the single-session rows that have no gate gradient.
    fixed_passes = steps is None and (benchmark == "perma" or epochs is not None)
    consecutive_skips = 0
    while updates + (skipped if fixed_passes else 0) < budget:
        example = examples[next(order)]
        events = example.events()
        if len(events) == 1 and stage != "initial":
            skipped += 1
            consecutive_skips += 1
            if consecutive_skips >= 2 * len(examples):
                raise ValueError("No multi-session training examples")
            continue
        consecutive_skips = 0
        optimizer.zero_grad(set_to_none=True)
        state, mean_pi = _rollout(
            model,
            events,
            gated=gated,
            regularize=stage == "gate",
            activation_checkpoint=activation_checkpoint,
        )
        logits, predicted = _answer(reader, state, example)
        target = torch.tensor(example.label_ids[example.gold_index], device=logits.device)
        loss = F.cross_entropy(logits, target)
        if mean_pi is not None:
            loss = loss + penalty * mean_pi
        if not torch.isfinite(loss):
            raise FloatingPointError("Non-finite training loss")
        loss.backward()
        torch.nn.utils.clip_grad_norm_(params, 1.0, error_if_nonfinite=True)
        step_lr = optimizer.param_groups[0]["lr"]
        optimizer.step()
        if scheduler is not None:
            scheduler.step()
        updates += 1
        correct += int(predicted == example.gold_index)
        value = loss.item()
        total_loss += value
        if on_step is not None:
            on_step(
                {
                    "stage": stage,
                    "step": updates,
                    "budget": budget,
                    "lr": step_lr,
                    "loss": value,
                    "mean_pi": None if mean_pi is None else mean_pi.item(),
                }
            )
        del events, state, logits, loss, mean_pi
    if not updates:
        raise ValueError("No eligible examples in this training stage")
    model.eval()
    return {
        "stage": stage,
        "steps": updates,
        "skipped": skipped,
        "loss": total_loss / updates,
        "accuracy": 100 * correct / updates,
    }


@torch.no_grad()
def evaluate(model, reader, examples, *, benchmark, on_prediction=None, gated=None):
    """Score independent questions without writing questions or answers to memory."""
    if benchmark not in (*_UPDATES, "perma"):
        raise ValueError(f"Unknown benchmark: {benchmark}")
    model.eval()
    if gated is None:
        gated = model.gate is not None
    if gated and model.gate is None:
        raise ValueError("This writer has no selective write gate")
    seen = set()
    by_group = defaultdict(lambda: {"n": 0, "correct": 0})
    slices = defaultdict(lambda: {"n": 0, "correct": 0})
    correct = 0
    state = history = None
    for example in examples:
        if example.item_id in seen:
            raise ValueError("Duplicate evaluation question")
        seen.add(example.item_id)
        # A history can have several questions, but one persona can have several histories.
        key = example.history_id if benchmark == "personamem_v2" else None
        if key is None or key != history:
            state, _ = _rollout(model, example.events(), gated=gated)
            history = key
        _, pred = _answer(reader, state, example)
        hit = pred == example.gold_index
        rows = [by_group[example.group]]
        if benchmark == "prefeval" and getattr(example, "turn_count", None) is not None:
            rows.append(slices[str(example.turn_count)])
        elif benchmark == "personamem_v2":
            if getattr(example, "is_self", False):
                rows.append(slices["self"])
            if getattr(example, "is_current", None) is not None:
                rows.append(slices["current" if example.is_current else "withdrawn"])
        for row in rows:
            row["n"] += 1
            row["correct"] += int(hit)
        correct += int(hit)
        if on_prediction is not None:
            on_prediction(
                {
                    "item_id": example.item_id,
                    "group": example.group,
                    "prediction": pred,
                    "gold_index": example.gold_index,
                    "correct": hit,
                }
            )
    if not seen:
        raise ValueError("Cannot score an empty evaluation set")
    for row in (*by_group.values(), *slices.values()):
        row["accuracy"] = 100 * row["correct"] / row["n"]
    accuracy = 100 * correct / len(seen)
    if benchmark == "perma":
        accuracy = sum(row["accuracy"] for row in by_group.values()) / len(by_group)
    report = {"accuracy": accuracy, "correct": correct, "n": len(seen), "by_group": dict(by_group)}
    if slices:
        report["by_turn" if benchmark == "prefeval" else "by_slice"] = dict(slices)
    return report
