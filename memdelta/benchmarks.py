"""Question-independent memory inputs for the three RPMem benchmarks.

Run the upstream precomputation with a compiler digest. Only this module
depends on RPMem's experiment helpers, imported lazily from its checkout.
"""

from __future__ import annotations

import json
import re
from collections.abc import Callable, Iterator, Sequence
from dataclasses import dataclass, field
from functools import lru_cache, partial
from pathlib import Path

import torch
from torch import Tensor


@dataclass(frozen=True)
class Example:
    """One question. Only events() should be visible to the memory writer."""

    item_id: str
    group: str
    gold_index: int
    label_ids: list[int]
    num_sessions: int  # Number of writer steps after compiler segmentation.
    events: Callable[[], list[Tensor]] = field(repr=False)
    _render: Callable[[], Tensor] = field(repr=False)
    history_id: str | None = None
    turn_count: int | None = None
    is_self: bool | None = None
    is_current: bool | None = None

    @property
    def input_ids(self) -> Tensor:
        return self._render()


def _read_event(path: Path) -> Tensor:
    event = torch.load(path, map_location="cpu", weights_only=True)
    if (
        not isinstance(event, Tensor)
        or not event.is_floating_point()
        or event.ndim != 5
        or event.shape[0] != 1
        or not event.numel()
        or not torch.isfinite(event).all()
    ):
        raise ValueError(f"Invalid session encoding in {path}")
    return event.detach()


def _events(paths, read, device) -> list[Tensor]:
    values = [read(path).to(device) for path in paths]
    if any(v.shape != values[0].shape for v in values):
        raise ValueError("Inconsistent session shapes within a history")
    return values


def _segments(root: Path, **expected) -> tuple[Path, ...]:
    """Validate identity and exact segment order before any training starts."""
    meta = json.loads((root / "meta.json").read_text(encoding="utf-8"))
    for key, value in expected.items():
        if meta.get(key) != value:
            raise ValueError(f"Latent cache mismatch for {key} in {root}")
    if "asset_id" in expected:
        prefix, digits, size_key = "segment", 4, "segments"
    else:
        prefix, digits, size_key = "memory_segment", 5, "num_memory_segments"
    paths = tuple(sorted(root.glob(f"{prefix}_*.pt")))
    if (
        not paths
        or len(paths) != meta.get(size_key)
        or any(p.name != f"{prefix}_{i:0{digits}d}.pt" for i, p in enumerate(paths))
    ):
        raise ValueError(f"Incomplete or misnumbered memory segments in {root}")
    return paths


def _prefeval(data, latents, sha, split, seed, make) -> Iterator[Example]:
    from experiments.prefeval import formal_contract as contract
    from experiments.prefeval import formal_data as pref
    from experiments.prefeval import phase2_utils as assets

    freeze, examples, noise = pref.validate_dataset_root(data)
    for key in ("examples", "noise_sessions"):
        if pref.sha256_file(data / freeze[f"{key}_file"]) != freeze[f"{key}_sha256"]:
            raise ValueError(f"PrefEval checksum mismatch for {key}")

    def asset(key):
        return _segments(
            latents / "assets" / assets.asset_cache_key(key),
            asset_id=key,
            format=contract.LATENT_FORMAT,
            checkpoint_sha256=sha,
            dataset_sha256=freeze["dataset_sha256"],
            segmentation=contract.segmentation_contract(),
        )

    noise_paths = [asset(assets.noise_asset_id(s)) for s in noise[: max(pref.PRIMARY_TURN_COUNTS)]]
    prefixes = {
        n: tuple(p for seq in noise_paths[:n] for p in seq) for n in pref.PRIMARY_TURN_COUNTS
    }
    for base in examples:
        if base["split"] != split:
            continue
        if base["topic"] not in (pref.TRAIN_TOPICS if split == "train" else pref.TEST_TOPICS):
            raise ValueError("PrefEval topic appears on the wrong split")
        pref_paths = asset(assets.preference_asset_id(base))
        # Expand one form at a time. Keep only paths, never the full text of
        # all distractor prefixes for all questions.
        for row in pref.materialized_rows([base], noise, split=split):
            options, gold = pref.shuffled_options(row, seed=seed)
            n = row["turn_count"]
            yield make(
                row["instance_id"],
                row["source_example_id"],
                row["question"],
                options,
                gold,
                pref_paths + prefixes[n],
                turn_count=n,
            )


def _persona(data, latents, sha, split, make) -> Iterator[Example]:
    from experiments.personamem_v2 import evaluation_utils as mcq
    from experiments.personamem_v2 import formal_contract as contract
    from experiments.personamem_v2 import formal_data

    freeze, split_rows = formal_data.validate_dataset_root(data)
    key = "train_text" if split == "train" else "benchmark_text"
    if (
        formal_data.sha256_file(data / freeze["normalized_files"][key])
        != freeze["normalized_sha256"][key]
    ):
        raise ValueError(f"PersonaMem-v2 checksum mismatch for {key}")
    histories = mcq.group_rows_by_history(split_rows[key])
    for history, rows in sorted(histories.items()):
        persona = str(rows[0]["persona_id"])
        paths = _segments(
            latents / mcq.history_cache_key(history),
            latent_format=contract.LATENT_FORMAT,
            checkpoint_sha256=sha,
            dataset_sha256=freeze["dataset_sha256"],
            segmentation=contract.segmentation_contract(),
            memory_selection="all",
            history_file=history,
            persona_id=persona,
        )
        for row in rows:
            if str(row["persona_id"]) != persona:
                raise ValueError("A history is associated with multiple personas")
            options, gold = mcq.shuffled_options(row)
            attrs = row.get("attributes", {})
            yield make(
                row["instance_id"],
                persona,
                row["question"],
                options,
                gold,
                paths,
                history_id=history,
                is_self=str(attrs.get("who", "")).lower() == "self",
                is_current=str(attrs.get("updated", "")).lower() == "false",
            )


def _perma(data, latents, sha, split, variant, test_user, make) -> Iterator[Example]:
    from experiments.perma import data_adapter, perma_segments
    from experiments.perma.build_phase1_data import build_prompt

    if variant not in data_adapter.PERMA_VARIANTS:
        raise ValueError("Choose a PERMA variant")
    held_out = [test_user] if isinstance(test_user, int) else list(test_user or [])
    all_users = set(data_adapter.ALL_USER_IDS)
    if len(set(held_out)) != len(held_out) or not set() < set(held_out) < all_users:
        raise ValueError("Choose distinct PERMA test users and leave at least one training user")
    users = set(held_out) if split == "test" else all_users.difference(held_out)
    suffix = data_adapter.PERMA_VARIANTS[variant]
    policy = perma_segments.segmentation_contract(max_context_tokens=4096, event_overlap=1)
    for uid in sorted(users, key=str):
        user = f"user{uid}"
        task_file = data / "tasks" / user / f"input_data{suffix}.json"
        tasks = json.loads(task_file.read_text(encoding="utf-8"))["overall"]
        if not tasks:
            raise ValueError(f"Missing PERMA tasks for {user}")

        # Follow the upstream directory order. A task ID may occur with
        # multiple task types and must be resolved together with its type.
        def folder(task):
            return f"{task['task_id']}_type{int(task['type'])}"

        for task in sorted(tasks, key=folder):
            tid, kind = task["task_id"], int(task["type"])
            if Path(str(tid)).name != str(tid) or str(tid) in ("", ".."):
                raise ValueError("Invalid PERMA task ID")
            path = data / "evaluation" / user / "meta" / "overall" / f"{tid}_{kind}.json"
            info = json.loads(path.read_text(encoding="utf-8"))
            options = data_adapter._parse_options(info["options"])
            label = info["gold_label"]
            if not isinstance(label, str) or len(label) != 1:
                raise ValueError("Expected a single PERMA answer letter")
            paths = _segments(
                latents / user / folder(task),
                latent_format="memlora_perma_segment_latents_v2",
                checkpoint_sha256=sha,
                segmentation=policy,
                memory_selection="all",
                user_id=uid,
                variant=variant,
                task_id=tid,
                task_type=kind,
                question=info["question"],
                options=options,
                gold_label=label,
                num_sessions=len(task["context"]),
            )
            yield make(
                f"{variant}:{uid}:{tid}:{kind}",
                str(uid),
                info["question"],
                options,
                ord(label) - ord("A"),
                paths,
                prompt=build_prompt,
            )


def load_examples(
    benchmark: str,
    *,
    split: str,
    data_root: str | Path,
    latent_root: str | Path,
    checkpoint_sha256: str,
    tokenizer,
    device: str | torch.device,
    variant: str | None = None,
    test_user: int | Sequence[int] | None = None,
    seed: int = 42,
) -> list[Example]:
    """Read a formal split and prepare lazy, chronological session readers.

    Pass the output directory of the corresponding RPMem precompute command
    as latent_root. PERMA uses a separate cache per variant. The seed controls
    PrefEval option ordering only. PersonaMem-v2 uses an instance hash and
    PERMA keeps the supplied order.
    """
    if split not in ("train", "test"):
        raise ValueError("split must be train or test")
    if benchmark not in ("perma", "prefeval", "personamem_v2"):
        raise ValueError(f"Unknown benchmark: {benchmark}")
    if benchmark != "perma" and (variant is not None or test_user is not None):
        raise ValueError("Only PERMA accepts a variant or held-out user")
    if not re.fullmatch("[0-9a-f]{64}", checkpoint_sha256):
        raise ValueError("Precompute latents with the compiler checkpoint SHA-256 digest")

    from experiments.personamem_v2 import evaluation_utils as mcq

    # Keep recurring noise and recent histories in CPU memory, scoped to
    # this cache. Avoid retaining any GPU state between questions.
    read = lru_cache(maxsize=512)(_read_event)

    @lru_cache(maxsize=26)
    def labels(n):
        ids = [mcq.label_token_id(tokenizer, mcq.option_label(i)) for i in range(n)]
        if len(set(ids)) != n:
            raise ValueError("Choice labels must have distinct token IDs")
        return ids

    def make(
        item, group, question, options, gold, paths, *, prompt=mcq.build_question_prompt, **fields
    ):
        if len(options) < 2 or not 0 <= gold < len(options):
            raise ValueError("Invalid multiple-choice label or options")
        return Example(
            item_id=str(item),
            group=str(group),
            gold_index=gold,
            label_ids=labels(len(options)).copy(),
            num_sessions=len(paths),
            events=partial(_events, paths, read, device),
            _render=partial(
                mcq.render_prompt_ids, tokenizer, prompt(str(question), options), device
            ),
            **fields,
        )

    args = (Path(data_root), Path(latent_root), checkpoint_sha256, split)
    if benchmark == "prefeval":
        rows = list(_prefeval(*args, seed, make))
    elif benchmark == "personamem_v2":
        rows = list(_persona(*args, make))
    else:
        rows = list(_perma(*args, variant, test_user, make))
    if not rows or len({row.item_id for row in rows}) != len(rows):
        raise ValueError(f"Empty split or duplicate {benchmark} question IDs")
    return rows
