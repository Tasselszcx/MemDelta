"""Small synthetic caches. Set PYTHONPATH to a pinned RPMem checkout for integration tests."""

import hashlib
import json

import pytest
import torch

from memdelta.benchmarks import _read_event, load_examples

DIGEST = hashlib.sha256(b"synthetic compiler").hexdigest()
DATA = hashlib.sha256(b"synthetic data").hexdigest()


class Tokenizer:
    chat_template = "test"

    def encode(self, label, add_special_tokens=False):
        return [ord(label)]

    def apply_chat_template(
        self, messages, *, add_generation_prompt, return_tensors, enable_thinking
    ):
        assert add_generation_prompt and return_tensors == "pt" and not enable_thinking
        self.prompt = messages[0]["content"]
        return torch.tensor([[1, 2, 3]])


def args(root):
    return {
        "data_root": root,
        "latent_root": root / "cache",
        "checkpoint_sha256": DIGEST,
        "tokenizer": Tokenizer(),
        "device": "cpu",
    }


def dump(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value), encoding="utf-8")


def cache(folder, values, **metadata):
    pref = "asset_id" in metadata
    metadata["segments" if pref else "num_memory_segments"] = len(values)
    dump(folder / "meta.json", dict(metadata, checkpoint_sha256=DIGEST))
    for i, value in enumerate(values):
        name = f"segment_{i:04d}.pt" if pref else f"memory_segment_{i:05d}.pt"
        torch.save(torch.full((1, 2, 1, 2, 4), float(value)), folder / name)


def test_reject_unknown_or_incompatible_splits(tmp_path):
    with pytest.raises(ValueError, match="split"):
        load_examples("prefeval", split="validation", **args(tmp_path))
    with pytest.raises(ValueError, match="PERMA"):
        load_examples("personamem_v2", split="test", test_user=1, **args(tmp_path))
    with pytest.raises(ValueError, match="SHA-256"):
        load_examples("perma", split="test", **dict(args(tmp_path), checkpoint_sha256=""))


def test_fail_on_corrupt_tensor(tmp_path):
    event = tmp_path / "bad.pt"
    torch.save(torch.full((1, 2, 1, 2, 4), float("nan")), event)
    with pytest.raises(ValueError, match="encoding"):
        _read_event(event)


def test_prefeval_noise_order_and_labels(tmp_path, monkeypatch):
    pref = pytest.importorskip("experiments.prefeval.formal_data")
    from experiments.prefeval import formal_contract as contract
    from experiments.prefeval import phase2_utils as assets

    request = args(tmp_path)
    source = {
        "topic": pref.TEST_TOPICS[0],
        "split": "test",
        "question": "Which letter?",
        "memory_sessions": [{"session_id": "preference", "messages": []}],
        "options": list("wxyz"),
        "correct_option_index": 1,
        "source_example_id": "source",
        "instance_id": "source_form",
    }
    noise = [{"session_id": f"n{i}", "messages": []} for i in range(1, 301)]
    stamp = {"dataset_sha256": DATA}
    for key in ("examples", "noise_sessions"):
        dump(tmp_path / key, [])
        stamp[f"{key}_file"] = key
        stamp[f"{key}_sha256"] = pref.sha256_file(tmp_path / key)
    monkeypatch.setattr(pref, "validate_dataset_root", lambda _: (stamp, [source], noise))
    keys = [assets.preference_asset_id(source), *(assets.noise_asset_id(n) for n in noise)]
    for i, key in enumerate(keys):
        cache(
            request["latent_root"] / "assets" / assets.asset_cache_key(key),
            [i],
            asset_id=key,
            format=contract.LATENT_FORMAT,
            dataset_sha256=DATA,
            segmentation=contract.segmentation_contract(),
        )
    rows = load_examples("prefeval", split="test", seed=17, **request)
    assert [row.turn_count for row in rows] == [10, 70, 300]
    assert [row.num_sessions for row in rows] == [11, 71, 301]
    assert len({row.item_id for row in rows}) == 3
    assert [int(t.flatten()[0]) for t in rows[0].events()] == list(range(11))
    reference = pref.materialized_rows([source], noise, split="test")[0]
    assert rows[0].gold_index == pref.shuffled_options(reference, seed=17)[1]
    assert rows[0].group == "source" and rows[0].label_ids == list(map(ord, "ABCD"))
    assert rows[0].input_ids.shape == (1, 3)
    assert "using the user memory" in request["tokenizer"].prompt
    with pytest.raises(ValueError, match="checkpoint_sha256"):
        load_examples("prefeval", split="test", **dict(request, checkpoint_sha256=DATA))


def test_persona_grouping_and_cache_identity(tmp_path, monkeypatch):
    data = pytest.importorskip("experiments.personamem_v2.formal_data")
    from experiments.personamem_v2 import evaluation_utils, formal_contract

    request = args(tmp_path)
    history = "test.json"
    splits = {
        "train_text": [],
        "benchmark_text": [
            {
                "persona_id": "p",
                "question": "Test",
                "options": ["yes", "no"],
                "correct_option_index": 0,
                "instance_id": str(i),
                "chat_history_32k_file": history,
                "attributes": {"who": "self", "updated": "false"},
            }
            for i in range(2)
        ],
    }
    dump(tmp_path / "questions", [])
    stamp = {
        "dataset_sha256": DATA,
        "normalized_files": {"benchmark_text": "questions"},
        "normalized_sha256": {"benchmark_text": data.sha256_file(tmp_path / "questions")},
    }
    monkeypatch.setattr(data, "validate_dataset_root", lambda _: (stamp, splits))
    folder = request["latent_root"] / evaluation_utils.history_cache_key(history)
    cache(
        folder,
        [1, 2],
        latent_format=formal_contract.LATENT_FORMAT,
        dataset_sha256=DATA,
        segmentation=formal_contract.segmentation_contract(),
        memory_selection="all",
        history_file=history,
        persona_id="p",
    )
    first, second = load_examples("personamem_v2", split="test", **request)
    assert first.group == second.group == "p"
    assert first.is_self and first.is_current
    assert first.history_id == second.history_id == history
    assert first.gold_index == evaluation_utils.shuffled_options(splits["benchmark_text"][0])[1]
    assert first.events()[1].equal(second.events()[1])
    stamp["dataset_sha256"] = DIGEST
    with pytest.raises(ValueError, match="dataset_sha256"):
        load_examples("personamem_v2", split="test", **request)


def test_perma_fold_and_repeated_task_id(tmp_path, monkeypatch):
    data = pytest.importorskip("experiments.perma.data_adapter")
    from experiments.perma import perma_segments

    monkeypatch.setattr(data, "ALL_USER_IDS", [1, 2])
    request = dict(args(tmp_path), test_user=2, variant="clean_sd")
    for uid in data.ALL_USER_IDS:
        user = f"user{uid}"
        tasks = [{"task_id": "task", "type": i, "context": [[]]} for i in (1, 2)]
        dump(tmp_path / "tasks" / user / "input_data_c.json", {"overall": tasks})
        for row in tasks:
            kind = row["type"]
            info = {"question": "Which?", "options": list("abcdefgh"), "gold_label": "C"}
            dump(tmp_path / "evaluation" / user / "meta" / "overall" / f"task_{kind}.json", info)
            cache(
                request["latent_root"] / user / f"task_type{kind}",
                [uid],
                latent_format="memlora_perma_segment_latents_v2",
                segmentation=perma_segments.segmentation_contract(
                    max_context_tokens=4096, event_overlap=1
                ),
                user_id=uid,
                task_id="task",
                task_type=kind,
                variant="clean_sd",
                memory_selection="all",
                num_sessions=1,
                **info,
            )
    training = load_examples("perma", split="train", **request)
    test = load_examples("perma", split="test", **request)
    assert {row.group for row in training} == {"1"}
    assert {row.group for row in test} == {"2"}
    assert len({row.item_id for row in test}) == 2
    assert test[0].gold_index == 2 and test[0].num_sessions == 1
    assert test[0].input_ids.shape == (1, 3)
    assert "using the conversation memory" in request["tokenizer"].prompt
    bad = request["latent_root"] / "user2" / "task_type1" / "memory_segment_00000.pt"
    bad.rename(bad.with_name("memory_segment_00001.pt"))
    with pytest.raises(ValueError, match="misnumbered"):
        load_examples("perma", split="test", **request)
