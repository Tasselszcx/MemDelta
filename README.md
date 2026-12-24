<div align="center">

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="assets/hero-dark.svg" />
  <source media="(prefers-color-scheme: light)" srcset="assets/hero-light.svg" />
  <img alt="MemDelta: Learning Long-Term Parametric Memory for LLM Agents through Selective Delta-Rule Updates" src="assets/hero-light.svg" width="100%" />
</picture>

<br />

<p>
  <a href="https://arxiv.org/abs/2612.32931"><img src="https://img.shields.io/badge/arXiv-2612.32931-B31B1B?style=for-the-badge&labelColor=24292F&logo=arxiv&logoColor=white" height="23" alt="arXiv:2612.32931" /></a>&nbsp;
  <a href="https://tasselszcx.github.io/MemDelta/"><img src="https://img.shields.io/badge/Project%20Page-Blog-6B2C2C?style=for-the-badge&labelColor=24292F&logo=readthedocs&logoColor=E6C88B" height="23" alt="Project Page" /></a>&nbsp;
  <a href="https://huggingface.co/Tassels-zcx/MemDelta"><img src="https://img.shields.io/badge/HuggingFace-Models-D97706?style=for-the-badge&labelColor=24292F&logo=huggingface&logoColor=FFD21E" height="23" alt="HuggingFace Models" /></a>&nbsp;
  <a href="LICENSE"><img src="https://img.shields.io/badge/License-Apache--2.0-1E6E5C?style=for-the-badge&labelColor=24292F&logo=apache&logoColor=white" height="23" alt="Apache-2.0 License" /></a>&nbsp;
  <a href="pyproject.toml"><img src="https://img.shields.io/badge/Python-3.10%2B-2F5597?style=for-the-badge&labelColor=24292F&logo=python&logoColor=white" height="23" alt="Python 3.10+" /></a>
</p>

<p>
  <sub>
    <b>Chenxu Zhang</b><sup>1,2,&dagger;</sup> &middot;
    <b>Weihan Peng</b><sup>3</sup> &middot;
    <b>Pingwei Sun</b><sup>1</sup> &middot;
    <b>Jianchao Tan</b><sup>1,&dagger;</sup> &middot;
    <b>Han Luo</b><sup>4</sup> &middot;
    <b>Xincheng Wei</b><sup>1</sup> &middot;
    <b>Jiaxin Guo</b><sup>5</sup> &middot;
    <b>Yiyan Peng</b><sup>6</sup> &middot;
    <b>Kefeng Zhang</b><sup>1</sup> &middot;
    <b>Yuchen Xie</b><sup>1</sup> &middot;
    <b>Xunliang Cai</b><sup>1</sup>
    <br />
    <sup>1</sup>Meituan &nbsp;&middot;&nbsp;
    <sup>2</sup>Imperial College London &nbsp;&middot;&nbsp;
    <sup>3</sup>Shanghai Jiao Tong University &nbsp;&middot;&nbsp;
    <sup>4</sup>University of Washington &nbsp;&middot;&nbsp;
    <sup>5</sup>Fudan University &nbsp;&middot;&nbsp;
    <sup>6</sup>Northwestern University
    <br /><sup>&dagger;</sup>Corresponding authors: Chenxu Zhang and Jianchao Tan
  </sub>
</p>

<p>
  <a href="#highlights">Highlights</a> &nbsp;&bull;&nbsp;
  <a href="#pretrained-checkpoints-huggingface">Model Zoo</a> &nbsp;&bull;&nbsp;
  <a href="#try-the-writer-on-cpu-no-gpu-required">Quickstart</a> &nbsp;&bull;&nbsp;
  <a href="#ablation-controls">Ablations</a> &nbsp;&bull;&nbsp;
  <a href="#citation">BibTeX</a>
</p>

</div>

<p align="center">
  <img src="assets/memdelta_overview.png" width="96%" alt="MemDelta Overview" />
</p>

**MemDelta** maintains a fixed-size (**352 KiB**) cross-session parametric memory state for long-running LLM agents while keeping session compilation, adapter decoding, and the serving backbone frozen. Instead of coordinate-wise interpolation—which couples preference revision with collateral overwriting across competing facts—MemDelta decouples **what to revise** from **how strongly to write**:

1. **Non-expansive rank-2 projection subtraction** (`DeltaWriter`): attenuates outdated projections along two learned content-addressed directions while leaving orthogonal memory components strictly intact ($\|\mathbf{h}_t^{\text{erase}}\|_2 \le \|\mathbf{h}_{t-1}\|_2$), then merges refined session content into a candidate state.
2. **Two-stage selective write gate** (`SelectiveWriteGate`): trained under a sparsity penalty ($\lambda_\pi = 0.06$) with answer-only supervision to suppress chitchat and distractor turns without turn-level relevance labels.

---

## Highlights

| Metric / Capability | MemDelta | Strongest Reference / Baseline | Gain |
| :--- | :---: | :---: | :---: |
| **3-Benchmark Macro Avg.** (Qwen3-8B, 3 seeds) | **70.63%** | 64.39% (Local RPMem) / 52.29% (LightMem) | **+6.24 pp** / **+18.34 pp** |
| **PERMA Core** (Single & Multi-Domain) | **90.63%** | 84.79% (Local RPMem) / 72.54% (Full Context) | **+5.84 pp** / **+18.09 pp** |
| **PersonaMem-v2** (Overall / Self / Current) | **44.15%** | 37.71% (Local RPMem) / 31.10% (Full Context) | **+6.44 pp** / **+13.05 pp** |
| **PrefEval (300 distractor turns)** | **78.39%** (77.12% avg.) | 73.52% (Local RPMem & LightMem @ 300t) | **+4.87 pp** @ 300t |
| **MINTEval Multi-Turn** (274K avg. tokens) | **45.48%** | 41.88% (RPMem) / 36.58% (28K Full Context) | **+3.60 pp** / **+8.90 pp** |
| **Controlled interference** (6 target counts × 2 lengths × 2 distractor sources) | **24 / 24** | w/o Gate vs. w/o Both (36K steps) | Higher mean recall over three seeds in every setting |
| **Cross-Reader Transfer** (Qwen3-4B / Ministral-3-8B) | **68.17%** / **73.27%** | 61.59% / 67.16% (Adapted RPMem) | **+6.58 pp** / **+6.11 pp** |
| **Serving Footprint & Write Speed** (PersonaMem-v2) | **352 KiB state · 36 MiB LoRA · 2.74 s** | 12.28 s Markdown / 4.76 GiB KV cache | **4.5× faster write · 135× smaller active state** |

---

## Pretrained Checkpoints (HuggingFace)

The [model repository](https://huggingface.co/Tassels-zcx/MemDelta) includes three compilers and 13 writers (889,956 parameters with the gate or 822,018 without it). The Qwen3-8B demo below uses the shared writer.

| Component | Path in `Tassels-zcx/MemDelta` | Backbone | Active Params | Size | Paper Result |
| :--- | :--- | :--- | ---: | ---: | :--- |
| **Compiler (8B)** | `compilers/qwen3-8b/pytorch_model.bin` | `Qwen/Qwen3-8B` | 657.3M | 2.5 GB | Frozen Stage-0 (5 passes) |
| **Compiler (4B)** | `compilers/qwen3-4b/pytorch_model.bin` | `Qwen/Qwen3-4B` | 580.7M | 2.2 GB | 1-pass cross-scale transfer |
| **Compiler (Ministral)** | `compilers/ministral-3-8b/pytorch_model.bin` | `mistralai/Ministral-3-8B-Instruct-2512` | 659.7M | 2.5 GB | 1-pass cross-family transfer |
| **Shared Multi-Task Writer** | `writers/qwen3-8b/shared-multitask/seed_{42,73,101}/writer.safetensors` | `Qwen/Qwen3-8B` | 889,956 | 3.4 MB | **68.67%** 3-bench macro (single weight) |
| **Shared Writer (w/o Gate)** | `writers/qwen3-8b/shared-multitask-wo-gate/seed_{42,73,101}/writer.safetensors` | `Qwen/Qwen3-8B` | 822,018 | 3.1 MB | 67.38% 3-bench macro (36K steps) |
| **PersonaMem-v2 Writer** | `writers/qwen3-8b/personamem-v2/seed_{42,73,101}/writer.safetensors` | `Qwen/Qwen3-8B` | 889,956 | 3.4 MB | **44.15%** Overall (3-seed mean) |
| **PrefEval Writer (8B)** | `writers/qwen3-8b/prefeval/seed_{42,73,101}/writer.safetensors` | `Qwen/Qwen3-8B` | 889,956 | 3.4 MB | **77.12%** Avg. (78.39% @ 300t) |
| **PrefEval Writer (Ministral)** | `writers/ministral-3-8b/prefeval/seed_42/writer.safetensors` | `mistralai/Ministral-3-8B-Instruct-2512` | 889,956 | 3.4 MB | **73.27%** (+6.11 pp vs. RPMem) |

> Every writer checkpoint embeds the SHA-256 digest of its matched compiler in safetensors metadata and loads strictly (`strict=True`) via `memdelta.checkpoint.load_writer`.

### Quickstart: Standalone Qwen3-8B Inference

Use a CUDA device with sufficient memory for the reader, context encoder, and compiler. The model repository includes the Qwen3-4B compiler only. To use that reader, train a matching writer. The published Ministral configuration requires a separate compatible Transformers environment. The pinned 4.57.6 environment is for the Qwen3 example.

`python -m memdelta predict` runs **100% standalone** using the bundled single-session compiler/LoRA runtime in [`memdelta/_compiler/`](memdelta/_compiler/) (Apache-2.0):

```bash
# 1. Install MemDelta with HuggingFace & Transformers support
git clone https://github.com/Tasselszcx/MemDelta.git && cd MemDelta
python -m pip install -e ".[hub,experiments]"

# 2. Download the Qwen3-8B compiler + flagship shared multi-task MemDelta writer (3.56 MB)
hf download Tassels-zcx/MemDelta \
  compilers/qwen3-8b/pytorch_model.bin \
  writers/qwen3-8b/shared-multitask/seed_42/writer.safetensors \
  --local-dir checkpoints/memdelta

# 3. Encode two sessions and query the decoded 36 MiB LoRA
python -m memdelta predict \
  --compiler checkpoints/memdelta/compilers/qwen3-8b/pytorch_model.bin \
  --base-model Qwen/Qwen3-8B \
  --ctx-encoder answerdotai/ModernBERT-base \
  --writer checkpoints/memdelta/writers/qwen3-8b/shared-multitask/seed_42/writer.safetensors \
  --session 'User: I usually wake up to upbeat pop music on my phone alarm.' \
  --session 'User: Please switch my morning alarm sound to birds chirping with a gradual volume increase from now on.' \
  --query 'What sound should I use for my morning alarm?'
```

---

## Try the Writer on CPU (No GPU Required)

Requires Python 3.10+ and PyTorch:

```bash
python -m pip install -e '.[test]'
python examples/stream.py
python -m pytest -q
```

`examples/stream.py` verifies exact streaming equivalence (resuming from a saved 352 KiB state matches processing the full history) on CPU with no network access.

---

## Reproduce Full Paper Benchmarks (Optional Upstream Harness)

Standalone inference (`predict`) and core writer tests need **no** external checkout. To reproduce the full PERMA / PersonaMem-v2 / PrefEval dataset precomputation (`encode`, `train`, `evaluate`), attach the pinned upstream benchmark harness on Linux with a CUDA GPU (reference environment: PyTorch 2.9.1, Transformers 4.57.6, Accelerate 1.12.0):

```bash
git clone https://github.com/Quark-Medical/RPMem.git RPMem
git -C RPMem checkout --detach 9b73f99e7ed45f67cf30bdb3ea8b0f5b4a745fc0
python -m pip install -e './RPMem[train,experiments]' -e '.[experiments,test]'
python -m pytest -q
```

Download the frozen reader, context encoder, and benchmark dataset splits (or skip compiler training by downloading our pretrained compiler above):

```bash
hf download PolarSnowLeopard/RPMem-data --repo-type dataset \
  --revision 9be4bcf638f52a908962e6d9ad097839a54369e0 --local-dir data/rpmem
hf download Qwen/Qwen3-8B --revision b968826d9c46dd6066d109eabc6255188de91218 \
  --local-dir models/Qwen3-8B
hf download answerdotai/ModernBERT-base --revision 8949b909ec900327062f0ebf497f51aef5e6f0c8 \
  --local-dir models/ModernBERT-base

export BASE_MODEL="$PWD/models/Qwen3-8B"
export CTX_ENCODER="$PWD/models/ModernBERT-base"
export COMPILER="$PWD/checkpoints/memdelta/compilers/qwen3-8b/pytorch_model.bin"
```

### Train a Writer & Reproduce Benchmarks

#### 1. Optional: Train the Single-Session Compiler from Scratch

Skip this step if using `compilers/qwen3-8b/pytorch_model.bin` from HuggingFace. Otherwise, precompute teacher log-probabilities and train the 5-pass compiler (8 GPUs, global batch 64, 51,885 steps; applies [`patches/compiler-schedule.patch`](patches/compiler-schedule.patch) in an isolated copy):

```bash
bash scripts/train_compiler.sh teacher
bash scripts/train_compiler.sh fit
export COMPILER="$PWD/outputs/compiler/pytorch_model.bin"
```

#### 2. Train & Evaluate Task-Specific Writers (PrefEval, PersonaMem-v2, PERMA Core)

```bash
SEED=42 bash scripts/run_benchmark.sh prefeval
SEED=42 bash scripts/run_benchmark.sh personamem_v2
SEED=42 bash scripts/run_benchmark.sh perma

python -m memdelta.aggregate \
  outputs/seed-42/{prefeval,personamem_v2}/metrics.json \
  outputs/seed-42/perma/*/*/metrics.json
```

Repeat with `SEED=73` and `SEED=101` for the paper's three-seed protocol.

---

## Ablation Controls

Run individual stages with `python -m memdelta train --help`. The initial fit runs 5 epochs; Stage 1 (`gate`) freezes the writer and trains the selective write gate with sparsity penalty `0.06` on non-initial mean write weights; Stage 2 (`adapt`) freezes the gate and adapts the writer; `continue` spends the combined Stage 1 + Stage 2 budget on the ungated writer as a matched-budget control.

| Variant | Initial Flags | Training Stages | Active Params |
| :--- | :--- | :--- | ---: |
| **MemDelta** | *(defaults)* | `initial → gate → adapt` | 889,956 |
| **w/o Selective Write Gate** | *(defaults)* | `initial` | 822,018 |
| **w/o Projection Subtraction** | `--no-projection` | `initial → gate → adapt` | 790,434 |
| **w/o Both** | `--no-projection` | `initial` | 722,496 |
| **Matched Continuation** | *(defaults)* | `initial → continue` | 822,018 |
| **w/o Both (wide)** | `--writer-type wide` | `initial` | 894,584 |
| **RPMem (local)** | `--writer-type rpmem` | `initial` | 524,800 |
| **RPMem (wide)** | `--writer-type rpmem_wide` | `initial` | 894,096 |

Example matched-budget continuation control on PrefEval:

```bash
run=outputs/seed-42/prefeval
common=(prefeval --compiler "$COMPILER" --data data/rpmem/benchmarks/prefeval/formal_v1
  --latents outputs/latents/prefeval --base-model "$BASE_MODEL" --ctx-encoder "$CTX_ENCODER")
python -m memdelta train "${common[@]}" --stage continue --seed 42 \
  --source "$run/initial.safetensors" --output "$run/continued.safetensors"
python -m memdelta evaluate "${common[@]}" --writer "$run/continued.safetensors"
```

---

## Key Empirical Results

<p align="center">
  <img src="assets/main_results.png" width="76%" alt="PrefEval delay curve and KV coverage parity" />
  <br />
  <sub><b>Figure 2 — Long-horizon recall &amp; KV parity:</b> On PrefEval at 300 distractor turns, MemDelta reaches <b>78.39%</b> (+4.87 pp over RPMem and LightMem, +37.83 pp over Full Context) and surpasses 144 MiB offline KV caches (4&times; the LoRA budget) by 25+ pp on untruncated PERMA histories.</sub>
</p>

<table>
  <tr>
    <td width="50%" align="center" valign="top">
      <img src="assets/domain_revision.png" width="100%" alt="When projection subtraction helps on PERMA" />
      <br />
      <sub><b>Figure 3 — Multi-domain revision gains:</b> Pure projection subtraction delivers its largest gains on noisy multi-domain histories (<b>+4.41 pp</b> on MD-N, 8/10 users positive on MD&minus;SD contrast).</sub>
    </td>
    <td width="50%" align="center" valign="top">
      <img src="assets/interference_scaling.png" width="100%" alt="Controlled multi-target interference" />
      <br />
      <sub><b>Figure 4 — Controlled interference:</b> Projection subtraction improves three-seed mean recall in all 24 settings. In a separate four-regime test with eight targets and 160 sessions, it adds 7.92 to 9.44 pp.</sub>
    </td>
  </tr>
</table>

---

## Repository Layout

- [`memdelta/writer.py`](memdelta/writer.py) — `DeltaWriter`, `SelectiveWriteGate`, and `MemDelta` recurrence (Eqs. 1–7)
- [`memdelta/_compiler/`](memdelta/_compiler/) — Standalone bundled single-session compiler & LoRA adapter readout runtime (Apache-2.0)
- [`memdelta/checkpoint.py`](memdelta/checkpoint.py) — Portable `memdelta-v1` `.safetensors` serialization with compiler SHA-256 checks
- [`memdelta/engine.py`](memdelta/engine.py) — Two-stage training schedules and matched-budget continuation
- [`memdelta/benchmarks.py`](memdelta/benchmarks.py) — Benchmark adapters for PERMA, PersonaMem-v2, and PrefEval
- [`memdelta/state.py`](memdelta/state.py) — Lossless 352 KiB packed memory state serialization
- [`docs/`](docs/index.html) — Interactive Project Page / Technical Blog (GitHub Pages)
- [`tests/`](tests/) — Unit and integration test suite

---

## License & Attribution

This project is released under the **Apache License 2.0** (see [`LICENSE`](LICENSE)). Upstream RPMem components and third-party attributions are documented in [`NOTICE`](NOTICE) and [`licenses/RPMem-Apache-2.0.txt`](licenses/RPMem-Apache-2.0.txt).

## Citation

```bibtex
@misc{zhang2026memdelta,
  title         = {MemDelta: Learning Long-Term Parametric Memory for LLM Agents through Selective Delta-Rule Updates},
  author        = {Chenxu Zhang and Weihan Peng and Pingwei Sun and Jianchao Tan and Han Luo and Xincheng Wei and Jiaxin Guo and Yiyan Peng and Kefeng Zhang and Yuchen Xie and Xunliang Cai},
  year          = {2026},
  eprint        = {2612.32931},
  archivePrefix = {arXiv},
  primaryClass  = {cs.LG},
  url           = {https://arxiv.org/abs/2612.32931}
}
```
