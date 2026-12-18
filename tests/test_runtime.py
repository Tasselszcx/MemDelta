"""Offline integration checks using a tiny, randomly initialized reader."""

from pathlib import Path

import pytest
import torch
from torch import nn

from memdelta import runtime
from memdelta.benchmarks import Example
from memdelta.checkpoint import Run, digest, load_writer, save_writer, start_stage
from memdelta.cli import main, parse_args


def tiny_runtime():
    transformers = pytest.importorskip("transformers")
    from memdelta._compiler import CompilerModel, HeadConfig, HyperLoRAHead, RPMemConfig

    Qwen3Config = transformers.Qwen3Config
    Qwen3ForCausalLM = transformers.Qwen3ForCausalLM

    config = Qwen3Config(
        num_hidden_layers=2,
        num_attention_heads=2,
        num_key_value_heads=1,
        head_dim=8,
        hidden_size=16,
        intermediate_size=32,
        vocab_size=48,
        max_position_embeddings=64,
    )
    head_config = HeadConfig(
        d_latent=8,
        n_layers=2,
        r=2,
        num_pre_head_layers=1,
        per_layer_processing=True,
        in_features={"down_proj": 32},
        out_features={"down_proj": 16},
    )
    cfg = RPMemConfig(n_layers=2, layer_indices=[0, 1], head=head_config)
    cfg.gate.d_latent = 8
    head = HyperLoRAHead(head_config)
    with torch.no_grad():
        head.scaler_B["down_proj"].fill_(0.03)
    return (
        CompilerModel(cfg, Qwen3ForCausalLM(config), nn.Identity(), nn.Identity(), head)
        .eval()
        .requires_grad_(False)
    )


def test_readout_and_reset():
    model = tiny_runtime()
    ids = torch.tensor([[3, 4, 5]])
    baseline = model.base_model(ids, use_cache=False).logits[0, -1]
    state = torch.randn(1, 2, 1, 2, 8, requires_grad=True)
    logits = runtime.Reader(model)(state, ids)
    assert not torch.allclose(baseline, logits)
    logits.sum().backward()
    assert state.grad is not None and state.grad.abs().sum() > 0
    assert not any(p.grad is not None for p in model.parameters())
    torch.testing.assert_close(baseline, model.base_model(ids, use_cache=False).logits[0, -1])
    with pytest.raises(IndexError):
        runtime.Reader(model)(state, torch.tensor([[12345]]))
    torch.testing.assert_close(baseline, model.base_model(ids, use_cache=False).logits[0, -1])


def test_cli_training_and_evaluation(tmp_path, monkeypatch):
    from memdelta import benchmarks

    torch.manual_seed(3)
    model = tiny_runtime()
    monkeypatch.setattr(runtime, "select_upstream", lambda _: None)
    monkeypatch.setattr(runtime, "load_reader", lambda _: model)
    monkeypatch.setattr(model, "get_tokenizer", lambda: None)
    events = [torch.randn(1, 2, 1, 2, 8) for _ in range(3)]
    sample = Example(
        "sample",
        "group",
        1,
        [5, 6],
        3,
        lambda: events,
        lambda: torch.tensor([[3, 4, 5]]),
        turn_count=10,
    )
    seen = []

    def examples(*args, **kwargs):
        seen.append((kwargs["split"], kwargs["seed"]))
        return [sample]

    monkeypatch.setattr(benchmarks, "load_examples", examples)
    compiler = tmp_path / "compiler"
    compiler.write_bytes(b"test")
    common = [
        "prefeval",
        "--compiler",
        str(compiler),
        "--device",
        "cpu",
        "--data",
        ".",
        "--latents",
        ".",
    ]
    for stage, prev in [
        ("initial", None),
        ("gate", "initial"),
        ("adapt", "gate"),
        ("continue", "initial"),
    ]:
        path = tmp_path / (stage + ".safetensors")
        source = ["--source", str(tmp_path / (prev + ".safetensors"))] if prev else []
        main(
            [
                "train",
                *common,
                "--seed",
                "73",
                "--stage",
                stage,
                "--steps",
                "2",
                "--output",
                str(path),
                *source,
            ]
        )
        restored, run, saved_stage = load_writer(path, compiler_sha256=digest(compiler))
        assert run.seed == 73 and stage == saved_stage
        assert (restored.gate is not None) == (stage in {"gate", "adapt"})
        assert torch.isfinite(restored(events)).all()
    dest = tmp_path / "eval.json"
    main(
        [
            "evaluate",
            *common,
            "--writer",
            str(tmp_path / "adapt.safetensors"),
            "--output",
            str(dest),
        ]
    )
    assert seen == [("train", 73)] * 4 + [("test", 42)]
    import json

    report = json.loads(dest.read_text())
    assert report["n"] == 1 and report["stage"] == "adapt" and "by_group" not in report


def test_source_provenance(tmp_path):
    run = Run("a" * 64, "perma", 42, "clean_sd", 1)
    path = tmp_path / "init.safetensors"
    start = start_stage("initial", run, d_latent=8, projection=False)
    save_writer(path, start, run, "initial", 1)
    with pytest.raises(FileExistsError):
        save_writer(path, start, run, "initial", 2)
    with pytest.raises(ValueError, match="digests"):
        load_writer(path, compiler_sha256="b" * 64)
    with pytest.raises(ValueError, match="different run"):
        start_stage("gate", Run("a" * 64, "perma", 42, "clean_sd", 2), d_latent=8, source=path)
    with pytest.raises(ValueError, match="requires"):
        start_stage("adapt", run, d_latent=8, source=path)
    gated = start_stage("gate", run, d_latent=8, source=path)
    assert gated.gate is not None and not gated.writer.projection
    for a, b in zip(start.writer.parameters(), gated.writer.parameters()):
        torch.testing.assert_close(a, b)


@pytest.mark.parametrize("benchmark", ["perma", "prefeval", "personamem_v2"])
def test_precompute_arguments(tmp_path, monkeypatch, benchmark):
    compiler = tmp_path / "compiler"
    compiler.write_bytes(b"test")
    extra = ["--variant", "noisy_sd"] if benchmark == "perma" else []
    args = parse_args(
        [
            "encode",
            benchmark,
            "--compiler",
            str(compiler),
            "--data",
            str(tmp_path),
            "--latents",
            str(tmp_path / "empty"),
            *extra,
        ]
    )
    calls = []
    monkeypatch.setattr(runtime.subprocess, "run", lambda argv, **kw: calls.append((argv, kw)))
    runtime.encode(args)
    cmd, kw = calls[0]
    assert Path(cmd[1]).parent.name == benchmark
    assert kw["env"]["PYTHONPATH"].startswith(str(args.upstream.resolve()))
    assert digest(compiler) in cmd
    if benchmark == "perma":
        assert "--no-use_flash_attn" in cmd and kw["env"]["PERMA_DATA_ROOT"] == str(
            tmp_path.resolve()
        )
    else:
        assert "--no-use-flash-attn" in cmd and "--data-root" in cmd
    args.latents = tmp_path
    with pytest.raises(FileExistsError):
        runtime.encode(args)


def test_predict_cli_standalone_no_upstream(tmp_path, monkeypatch, capsys):
    model = tiny_runtime()
    compiler = tmp_path / "compiler.bin"
    compiler.write_bytes(b"mock-compiler")
    writer_path = tmp_path / "writer.safetensors"
    run = Run(digest(compiler), "shared", 42)
    writer = start_stage("initial", run, d_latent=8)
    save_writer(writer_path, writer, run, "initial", 1)

    def _forbid_upstream(_):
        raise AssertionError("predict must not require an upstream RPMem checkout")

    monkeypatch.setattr(runtime, "select_upstream", _forbid_upstream)
    monkeypatch.setattr(runtime, "load_reader", lambda _: model)
    monkeypatch.setattr(model, "encode_session", lambda text, max_tokens=4096: torch.ones(1, 2, 1, 2, 8))
    monkeypatch.setattr(model, "generate", lambda query, max_new_tokens=48: f"reply:{query}")

    main(
        [
            "predict",
            "--compiler",
            str(compiler),
            "--writer",
            str(writer_path),
            "--device",
            "cpu",
            "--session",
            "user: I prefer gentle bird sounds for my alarm.",
            "--query",
            "What alarm should I use?",
        ]
    )
    assert capsys.readouterr().out.strip() == "reply:What alarm should I use?"


@pytest.mark.parametrize("missing", ["perceiver", "head"])
def test_compiler_rejects_missing_weight_group(missing):
    pytest.importorskip("transformers")
    from memdelta._compiler import CompilerModel

    blocks = nn.Module()
    blocks.perceiver = nn.Linear(2, 2)
    blocks.head = nn.Linear(2, 2)
    state = {k: v for k, v in blocks.state_dict().items() if not k.startswith(missing + ".")}
    with pytest.raises(RuntimeError, match="Missing key"):
        CompilerModel._load_hypernet_weights(blocks, state)
