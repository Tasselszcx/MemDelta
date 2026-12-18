"""Command-line entry point for the three task-specific memory protocols."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from . import runtime
from .checkpoint import Run, digest, load_writer, save_writer, start_stage
from .engine import evaluate, train_stage

BENCHMARKS = ("prefeval", "personamem_v2", "perma")
PERMA_CORE = ("clean_sd", "noisy_sd", "clean_md", "noisy_md")


def parse_args(argv=None):
    parser = argparse.ArgumentParser(prog="memdelta", description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    for name, help_text in (
        ("encode", "Compile sessions with the upstream benchmark segmenter"),
        ("train", "Fit one writer or gate stage"),
        ("evaluate", "Score the complete held-out split for a writer"),
        ("predict", "Write sessions in order and generate one answer"),
    ):
        cmd = commands.add_parser(name, help=help_text)
        cmd.add_argument(
            "--compiler",
            type=Path,
            required=True,
            help="Trusted single-session compiler pytorch_model.bin",
        )
        if name != "predict":
            cmd.add_argument("--upstream", type=Path, default=Path("RPMem"))
        cmd.add_argument("--base-model", help="Override the reader in the compiler config")
        cmd.add_argument(
            "--ctx-encoder", help="Override the session encoder in the compiler config"
        )
        if name != "encode":
            cmd.add_argument("--device", default="cuda")
        if name != "predict":
            cmd.add_argument("benchmark", choices=BENCHMARKS)
            cmd.add_argument("--data", type=Path, required=True)
            cmd.add_argument("--latents", type=Path, required=True)
            cmd.add_argument("--variant", choices=PERMA_CORE, help="PERMA only")
            if name != "encode":
                cmd.add_argument("--test-user", type=int, help="Held-out PERMA user")
        if name == "train":
            cmd.add_argument(
                "--stage", required=True, choices=("initial", "gate", "adapt", "continue")
            )
            cmd.add_argument("--seed", type=int, default=42)
            cmd.add_argument("--source", type=Path, help="Preceding stage's writer checkpoint")
            cmd.add_argument("--output", required=True, type=Path)
            cmd.add_argument(
                "--writer-type",
                choices=("standard", "wide", "rpmem", "rpmem_wide"),
                default="standard",
                help="Initial fit only. Controls disable projection.",
            )
            cmd.add_argument("--no-projection", action="store_true", help="Initial fit only")
            budget = cmd.add_mutually_exclusive_group()
            budget.add_argument("--steps", type=int)
            budget.add_argument("--epochs", type=int)
            cmd.add_argument("--activation-checkpoint", action="store_true")
            cmd.add_argument("--penalty", type=float, default=0.06)
        if name in ("evaluate", "predict"):
            cmd.add_argument("--writer", type=Path, required=True)
        if name == "evaluate":
            cmd.add_argument("--output", type=Path, help="Optional new file for aggregate metrics")
        if name == "predict":
            cmd.add_argument(
                "--session", action="append", required=True, help="Repeat chronologically"
            )
            cmd.add_argument("--query", required=True)
            cmd.add_argument("--max-new-tokens", type=int, default=48)
    args = parser.parse_args(argv)
    if args.command != "predict":
        perma = args.benchmark == "perma"
        if perma != bool(args.variant):
            parser.error("PERMA requires --variant. Omit it for the other tasks.")
        if args.command != "encode" and perma != (args.test_user is not None):
            parser.error("Supply --test-user for PERMA training and evaluation only")
    if args.command == "train":
        if args.stage != "initial" and (args.writer_type != "standard" or args.no_projection):
            parser.error("Architecture flags apply to initial training only")
        if (args.stage == "initial") != (args.source is None):
            parser.error("Provide --source only for gate, adapt or continue")
        if args.output.suffix != ".safetensors":
            parser.error("--output must be a .safetensors file")
    if args.command == "predict" and args.max_new_tokens < 1:
        parser.error("--max-new-tokens must be positive")
    if getattr(args, "output", None) and args.output.exists():
        parser.error("Choose a new output path")
    return args


def progress(metrics):
    if metrics["step"] == 1 or metrics["step"] % 100 == 0:
        print(json.dumps(metrics, allow_nan=False), flush=True)


def main(argv=None):
    args = parse_args(argv)
    if args.command != "predict":
        runtime.select_upstream(args.upstream)
    if args.command == "encode":
        runtime.encode(args)
        return
    checksum = digest(args.compiler)
    if args.command in ("predict", "evaluate"):
        memory, run, stage = load_writer(args.writer, compiler_sha256=checksum, device=args.device)
        if args.command == "evaluate" and (args.benchmark, args.variant, args.test_user) != (
            run.benchmark,
            run.variant,
            run.test_user,
        ):
            raise ValueError("Benchmark and held-out fold must match the saved writer")
    reader = runtime.load_reader(args)
    if args.command == "predict":
        print(runtime.answer(reader, memory, args.session, args.query, args.max_new_tokens))
        return

    from .benchmarks import load_examples

    training = args.command == "train"
    if training:
        run = Run(checksum, args.benchmark, args.seed, args.variant, args.test_user)
        stage = args.stage
        memory = start_stage(
            stage,
            run,
            d_latent=reader.config.head.d_latent,
            source=args.source,
            projection=not args.no_projection and args.writer_type == "standard",
            variant=args.writer_type,
            device=args.device,
        )
    examples = load_examples(
        args.benchmark,
        split="train" if training else "test",
        data_root=args.data,
        latent_root=args.latents,
        checkpoint_sha256=checksum,
        tokenizer=reader.get_tokenizer(),
        device=reader.device,
        variant=args.variant,
        test_user=args.test_user,
        seed=run.seed if training else 42,
    )
    scorer = runtime.Reader(reader)
    if training:
        stats = train_stage(
            memory,
            scorer,
            examples,
            stage=stage,
            benchmark=args.benchmark,
            seed=run.seed,
            test_user=run.test_user,
            steps=args.steps,
            epochs=args.epochs,
            penalty=args.penalty,
            activation_checkpoint=args.activation_checkpoint,
            on_step=progress,
        )
        save_writer(args.output, memory, run, stage, stats["steps"])
        print(json.dumps(stats, allow_nan=False))
    else:
        scores = evaluate(memory, scorer, examples, benchmark=args.benchmark)
        scores.pop("by_group", None)
        summary = dict(
            benchmark=run.benchmark,
            variant=run.variant,
            test_user=run.test_user,
            seed=run.seed,
            stage=stage,
            compiler_sha256=checksum,
            writer_type=memory.writer.variant,
            projection=memory.writer.projection,
            gated=memory.gate is not None,
            **scores,
        )
        line = json.dumps(summary, sort_keys=True, allow_nan=False)
        if args.output:
            args.output.parent.mkdir(parents=True, exist_ok=True)
            with args.output.open("x", encoding="utf-8") as stream:
                stream.write(line + "\n")
        print(line)
