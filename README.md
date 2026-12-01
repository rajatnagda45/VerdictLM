# VerdictLM : QLoRA Fine-Tuning, Quantization and Gated Serving Pipeline

**VerdictLM** is a reproducible, single-GPU LLMOps pipeline that fine-tunes **Qwen2.5-1.5B-Instruct** with **NF4 QLoRA** for grounded extractive question answering (SQuAD v1.1), compiles a **GPTQ W4A16** (`compressed-tensors`) serving artifact, benchmarks and evaluates base / fine-tuned / quantized variants on an identical held-out evaluation contract, and enforces a **fail-closed cryptographic release gate** before atomic promotion to a **vLLM** serving slot.

> **Engineering Focus:** Designed around production ML systems reliability—exact assistant-turn loss masking without silent answer truncation, MinHash/LSH leakage-free dataset splitting, hardware-enforced precision semantics on Turing (`sm_75`) vs. Ampere+ (`sm_80+`), paired bootstrap statistical policy calibration, and SHA-256 artifact lineage verification end to end.

---

## Table of Contents

- [System Architecture](#system-architecture)
- [Artifact Lineage & Fail-Closed Provenance](#artifact-lineage--fail-closed-provenance)
- [Core ML & Systems Design Decisions](#core-ml--systems-design-decisions)
- [Execution Status & Verified Scope](#execution-status--verified-scope)
- [Measured Results (NVIDIA Tesla T4)](#measured-results-nvidia-tesla-t4)
- [Release Policy Calibration](#release-policy-calibration)
- [Environment Setup & Execution](#environment-setup--execution)
- [Stage-by-Stage CLI Reference](#stage-by-stage-cli-reference)
- [Deploying the Approved Artifact](#deploying-the-approved-artifact)
- [Testing, CI & Known Limitations](#testing-ci--known-limitations)
- [Repository Layout](#repository-layout)

---

## System Architecture

VerdictLM separates **data curation**, **QLoRA training/merging**, **post-training quantization**, **serving**, **evaluation/telemetry**, and **release gating/promotion** into independent, manifest-linked stages across two isolated GPU virtual environments.

```mermaid
flowchart TB
    subgraph S1["1. Data Curation & Leakage Control"]
        D0["SQuAD v1.1 (HF Hub pinned rev / Local JSON)"]
        D1["validate_record + NFKC & whitespace norm"]
        D2["Exact dedup + Token-Jaccard question dedup (>=0.9)"]
        D3["MinHash/LSH 3-gram context clusters (>=0.8) + Union-Find"]
        D4["Grouped disjoint splits + contamination_report"]
        D5["data/squad_qa/: train, val, test, calibration, manifest.json"]
        D0 --> D1 --> D2 --> D3 --> D4 --> D5
    end

    subgraph S2["2. QLoRA Training & Adapter Export (.venv-train)"]
        T1["scripts/train.py (transformers.Trainer + PEFT)"]
        T2["NF4 double-quant base + LoRA r=32/a=64 + FP16 on T4"]
        T3["Exact assistant-only loss mask (IGNORE_INDEX = -100)"]
        T4["artifacts/qlora-adapter/ + training_metadata.json + manifest"]
        M1["scripts/merge_adapter.py -> FP16 merge_and_unload"]
        M2["artifacts/merged-full/ (parent = adapter artifact_id)"]
        D5 -->|train & validation| T1 --> T2 --> T3 --> T4 --> M1 --> M2
    end

    subgraph S3["3. Quantization & Isolated Serving"]
        Q1["scripts/quantize_w4a16.py (llm-compressor GPTQ W4A16)"]
        Q2["artifacts/quantized-w4a16-full/ (compressed-tensors)"]
        V1["scripts/serve_vllm.sh (.venv-serve: vLLM OpenAI API)"]
        V2["--served-model-name <artifact_id> + serve_status.json"]
        D5 -->|calibration.jsonl| Q1
        M2 --> Q1 --> Q2 --> V1 --> V2
    end

    subgraph S4["4. Evaluation & Streaming Telemetry"]
        E1["qlora_vllm.evaluate (HFBackend: base & merged)"]
        E2["qlora_vllm.evaluate (OpenAIBackend: quantized vLLM)"]
        E3["qlora_vllm.bench (streaming TTFT, p50/p95/p99, tok/s, VRAM)"]
        E4["qlora_vllm.evaluate compare (10k paired bootstrap 95% CIs)"]
        D5 -->|test.jsonl| E1
        D5 -->|test.jsonl| E2
        D5 -->|test.jsonl| E3
        M2 --> E1
        V2 --> E2
        V2 --> E3
        E1 --> E4
        E2 --> E4
    end

    subgraph S5["5. Fail-Closed Release Gate & Atomic Promotion"]
        G1["qlora_vllm.release_gate + configs/release_policy.yaml"]
        G2["release_decision.json (PASS / FAIL)"]
        P1["qlora_vllm.promote (verify weights -> deploy/approved/current)"]
        P2["Rollback slots (previous-*) + history.json"]
        E1 -->|finetuned results| G1
        E2 -->|candidate results| G1
        E3 -->|bench.json| G1
        Q2 -->|--verify-weights| G1
        G1 --> G2 --> P1 --> P2
    end
```

---

## Artifact Lineage & Fail-Closed Provenance

Every artifact directory writes an `artifact_manifest.json` whose `artifact_id` is a deterministic SHA-256 digest over its sorted weight and configuration files (`.safetensors`, `.bin`, `.gguf`, `.pt`, `config.json`, `adapter_config.json`, `generation_config.json`, `quantization_config.json`), explicitly excluding ephemeral `checkpoint-*` and `previous-*` directories.

```mermaid
flowchart LR
    DS["dataset_hash\n(SHA-256 of train, val, test)"] --> AD["lora_adapter\nartifact_id: 58df96b1..."]
    AD -->|parent_artifact_id| MG["merged_model\nartifact_id: 814ca85e..."]
    MG -->|parent_artifact_id| QT["quantized_w4a16\nartifact_id: 69c8ef53..."]
    QT -->|--served-model-name| EP["vLLM Endpoint\nidentity_verified = true"]
    EP --> EV["results.json + bench.json\n(eval_config_hash, test_sha256)"]
    MG --> FT["finetuned/results.json\n(eval_config_hash, test_sha256)"]
    EV --> RG{"release_gate\nFail-Closed Checks"}
    FT --> RG
    QT -->|--verify-weights| RG
    RG -->|PASS & age <= 72h| PR["deploy/approved/current\n(re-hashed post-copy)"]
```

The release gate (`qlora_vllm.release_gate`) and promoter (`qlora_vllm.promote`) enforce strict provenance invariants and fail closed (`exit 1`) on any violation:
1. **Content Integrity (`--verify-weights`)**: Re-hashes candidate weights on disk to detect silent file corruption or substitution.
2. **Endpoint Identity Binding**: Confirms `served_model_id == artifact_id` (`identity_verified: true`) on both evaluation and benchmark reports.
3. **Parent Lineage Verification**: Confirms `candidate_manifest.parent_artifact_id == finetuned_report.model.artifact_id`, preventing comparisons against an unrelated unquantized reference.
4. **Evaluation Contract Comparability**: Confirms identical `dataset.sha256` and `eval_config_hash` (decoding parameters, `max_new_tokens`, `seed`, `n_examples`, and `SYSTEM_PROMPT` SHA-256) across candidate, fine-tuned, and baseline reports.
5. **Temporal Freshness & Causal Ordering**: Rejects reports older than `max_report_age_hours` (72 h), dated in the future, or predating the candidate artifact's `created_at` timestamp.

---

## Core ML & Systems Design Decisions

### 1. Exact Assistant-Only Loss Masking (`transformers.Trainer` over TRL `SFTTrainer`)
* **Why TRL was replaced**: Testing against current PyPI releases (`transformers==5.19.0–5.22.1`, `trl 1.17`) showed breaking API drift in TRL (`SFTTrainer(dataset_text_field=..., max_seq_length=...)` removed; `TrainingArguments(warmup_ratio=...)` deprecated in favor of float `warmup_steps`; `torch_dtype` renamed to `dtype`). More critically, TRL's `assistant_only_loss` relies on `{% generation %}` Jinja markers absent from Qwen2.5's chat template, and TRL's default right-truncation silently strips supervised answer tokens on long contexts.
* **Implementation (`src/qlora_vllm/dataset.py`)**: `encode_example()` renders the prompt prefix (`add_generation_prompt=True`) separately from the full conversation, verifies prefix invariant preservation, tokenizes prompt and completion independently, and masks prompt tokens with `IGNORE_INDEX = -100`. Sequences exceeding `max_seq_length` (1024) are never truncated—they obey `on_too_long: drop | error` and are logged in `training_metadata.json` (`0` of 20,000 train / 1,000 val examples dropped; max encoded length was 721 tokens).

### 2. Leakage-Free Grouped Splitting with MinHash/LSH (`src/qlora_vllm/prepare_data.py`)
* **Validation & Normalization**: Every record requires non-empty `id/title/context/question`, valid `answer_start` character offsets, Unicode NFKC + whitespace normalization, and post-normalization substring re-verification of all reference answers.
* **Deduplication & Clustering**: Rejects exact normalized `(context, question)` duplicates and near-duplicate questions within the same context (token Jaccard $\ge 0.9$). Near-duplicate contexts are clustered via a 64-permutation, 16-band MinHash/LSH index over word 3-grams (Jaccard $\ge 0.8$) and merged with Wikipedia article titles using `UnionFind`.
* **Leakage Prevention**: `grouped_take()` assigns whole groups to splits, caps per-group samples at $\lceil \text{size} / \text{min\_groups} \rceil$ (discarding excess rather than leaking across splits), sources `test` strictly from SQuAD's official validation split after excluding any title/context present in the train pool, samples `calibration.jsonl` strictly from `train`, and aborts if `contamination_report()` detects non-zero overlap across `title`, `context`, `group`, or `dedup_key`.

### 3. Hardware-Aware Precision Guards (`src/qlora_vllm/hardware.py`)
* **Turing (`sm_75`) BF16 Trap**: `torch.cuda.is_bf16_supported()` returns `True` on an NVIDIA T4 because PyTorch counts software-emulated BF16, which degrades training throughput and causes precision mismatches.
* **Resolution Policy**: `bf16_supported()` checks `props.major >= 8` (Ampere+) across all visible GPUs. `precision: auto` resolves to `fp16` on T4, `bf16` on Ampere+, and `fp32` on CPU; explicitly requesting `bf16` on unsupported hardware raises a `RuntimeError` instead of silently downgrading.

### 4. Dual-Venv Isolation & W4A16 Quantization (`scripts/quantize_w4a16.py`, `scripts/serve_vllm.sh`)
* **Quantization Path**: QLoRA NF4 weights are a training-time representation. After merging adapters into FP16 (`scripts/merge_adapter.py`), `quantize_w4a16.py` applies `llmcompressor` `GPTQModifier` (`scheme="W4A16"`, `targets="Linear"`, `ignore=["lm_head"]`) calibrated on `calibration.jsonl` to emit a native `compressed-tensors` checkpoint supported by vLLM on Turing GPUs (where FP8 is unsupported).
* **Dependency Isolation**: `vllm==0.32.0` pins `compressed-tensors==0.17.0` while `llmcompressor==0.15.0` pins `compressed-tensors==0.20.1`. Both share `torch==2.13.0`, allowing clean separation into `.venv-train` (`requirements-gpu-train.txt`) and `.venv-serve` (`requirements-gpu-serve.txt`) orchestrated seamlessly by `scripts/run_gpu_pipeline.sh`. (An unverified `scripts/quantize_gguf.py` helper is retained outside the gated path for llama.cpp/Ollama targets.)

---

## Execution Status & Verified Scope

| Stage | Executed? | Evidence / Verification Scope |
|---|---|---|
| Data pipeline (validate, normalize, dedup, MinHash/LSH grouped split, manifest) | ✅ | CPU tests (`tests/test_prepare_data.py`) + real SQuAD (`smoke` and `full` manifests) |
| Chat templating + assistant-only loss masking + truncation policy | ✅ | CPU tests (`tests/test_dataset.py`) + Qwen2.5 full run (0 dropped of 20k train / 1k val) |
| QLoRA NF4 training + checkpoint resume + FP16 adapter merge | ✅ | Full Colab T4 run (20k examples, 2 epochs / 2,500 steps, resumed from `checkpoint-2250`) |
| `llm-compressor` GPTQ W4A16 quantization + vLLM serving + API smoke & bench | ✅ | Smoke (`n=64`, 32 bench reqs) & full (`n=1,000`, 128 bench reqs) on Colab T4 |
| Release gate + local promotion / rollback | ✅ | Full gate **PASS** & local promotion (`evidence/full-20261031/`); rollback tested on CPU (`tests/test_release_gate.py`) |
| Policy calibration on empirical CI widths | ✅ | `configs/release_policy.yaml` calibrated from full-run measurements; original fixture in `tests/fixtures/example_release_policy.yaml` |
| Persistent on-prem GPU server deployment | ❌ | Colab runtimes are ephemeral; requires restoring Drive backup and re-gating on target host |

---

## Measured Results (NVIDIA Tesla T4)

### Full Profile (`2026-10-31`, Tesla T4 15 GB, FP16 compute)
* **Dataset**: `20,000` train / `1,000` validation / `1,000` test / `256` calibration (`dataset_hash` `5189d836…`, test SHA-256 `0082f81f8031…`, `eval_config_hash` `d604cdf59b1f…`).
* **Training**: `Qwen/Qwen2.5-1.5B-Instruct` (`989aa798…`), 2 epochs (`2,500` steps, effective batch 16), resumed cleanly from `checkpoint-2250` (epoch 1.8 → 2.0; resumed invocation `1,597 s`). Final train loss `0.078`; eval loss reached `~0.20` at epoch 0.6–1.0 and ended at `0.215` (indicating mild second-epoch overfitting; a 1-epoch schedule is a strong follow-up).
* **Quantization & Serving**: GPTQ W4A16 quantization took `201 s`; vLLM became healthy at `/health` in `170.2 s` and passed `smoke_test_api.py`.

| Variant | Inference Backend | Exact Match | Token F1 | Empty Rate | Error Rate | Artifact ID (Prefix) |
|---|---|---|---|---|---|---|
| Base `Qwen2.5-1.5B-Instruct` | HF (`transformers.generate`) | `0.7010` | `0.8059` | `0.0000` | `0.0000` | `884234f92902` |
| Fine-Tuned (Merged FP16) | HF (`transformers.generate`) | `0.8440` | `0.9191` | `0.0000` | `0.0000` | `814ca85ec752` |
| Quantized W4A16 (`compressed-tensors`) | vLLM (`OpenAIBackend`) | `0.8340` | `0.9134` | `0.0000` | `0.0000` | `69c8ef53799b` |

#### Paired Bootstrap Confidence Intervals (`n = 1,000`, `10,000` resamples, 95% CI)

| Comparison | EM Difference [95% CI] | F1 Difference [95% CI] |
|---|---|---|
| `finetuned − base` | **`+0.1430`** `[+0.1140, +0.1730]` | **`+0.1132`** `[+0.0909, +0.1358]` |
| `quantized − finetuned` | `−0.0100` `[−0.0220, +0.0020]` | `−0.0057` `[−0.0148, +0.0033]` |

#### Streaming Endpoint Benchmark (`128` requests, concurrency `4`, `8` warm-up, `max_tokens=48`)

| Metric | Full-Run Measurement |
|---|---|
| Completed / Failed | `128 / 0` (`0.0%` error rate) |
| Aggregate Throughput | `40.06 req/s` · `254.15 output tok/s` |
| Request Latency (`p50 / p95 / p99`) | `0.0794 / 0.2246 / 0.2927 s` |
| Time to First Token (`p50 / p95 / p99`) | `0.0433 / 0.0807 / 0.1045 s` |

The run passed the illustrative first-release gate (**20 passed, 2 skipped baseline checks, 0 failed**) and promoted `69c8ef53799b06c76ae18ba84c6f3a1f54098d0db43633e87ed09c84a5423709` locally. See [`evidence/full-20261031/`](evidence/full-20261031/) for the complete committed reports and `SHA256SUMS`.

<details>
<summary><strong>Smoke Profile Results (Pipeline Validation, n = 64, 20 optimizer steps)</strong></summary>

* **Scope**: `256` train / `64` val / `64` test / `32` calibration (`dataset_hash` `53f7cd97…`), `max_steps: 20`, effective batch 4. *(Predated the `hardware.py` Turing BF16 fix and the `ceil(size / 8)` group-spread cap; both fixes were applied prior to the full run.)*
* **Scores**: Base EM `0.6875` / F1 `0.7529` (`884234f9…`) → Fine-tuned EM `0.8125` / F1 `0.8641` (`b5d6ecf3…`) → Quantized W4A16 EM `0.7344` / F1 `0.8523` (`ff473c1c…`).
* **Paired Bootstrap (`n = 64`)**: `finetuned − base` EM `+0.125` `[+0.047, +0.219]`, F1 `+0.111` `[+0.047, +0.187]`; `quantized − finetuned` EM `−0.078` `[−0.188, +0.016]`, F1 `−0.012` `[−0.067, +0.047]`.
* **Timings & Bench (`32` reqs, concurrency `4`)**: Train `174 s`, quantize `79 s`, vLLM startup `168 s`, latency p50/p95/p99 `0.073/0.227/0.348 s`, TTFT p50/p95 `0.044/0.060 s`, `41.2 req/s`, `272.7 output tok/s`.
* **Gate Outcome**: Correctly **FAIL**ed (`exact_match_quantization_degradation` observed `0.078 > 0.03` on 64 questions; all 20 other checks passed), blocking promotion.

</details>

---

## Release Policy Calibration

[`configs/release_policy.yaml`](configs/release_policy.yaml) (`squad-qwen2.5-1.5b-t4-v1`) is calibrated directly from the full-run measurements and paired bootstrap uncertainty at $n = 1{,}000$:

| Dimension | Threshold | Calibration Rationale |
|---|---|---|
| **Quality Floors** | `min_f1: 0.85`, `min_exact_match: 0.75` | Base model score (`0.806` F1 / `0.701` EM) + `0.05` minimum fine-tuning gain |
| **Baseline Regression** | `max_f1_regression: 0.02`, `max_em_regression: 0.03` | $\approx 1\times$ bootstrap 95% CI half-width at $n=1{,}000$ |
| **Quantization Loss** | `max_f1_degradation: 0.015`, `max_em_degradation: 0.025` | $\approx 2\times$ observed W4A16 cost (`-0.006` F1 / `-0.010` EM); flags broken calibration |
| **Reliability** | `max_empty_rate: 0.01`, `max_error_rate: 0.005` | Observed `0.0` across runs; catches template or runtime regressions |
| **Serving SLA** | `p95_lat <= 0.5 s`, `p95_ttft <= 0.2 s`, `>= 120 tok/s`, `min_req: 128` | $\approx 2\times$ measured p95 latency (`0.22 s`, `0.08 s`) and $\frac{1}{2}\times$ measured throughput (`254 tok/s`) |
| **Evidence & Governance** | `max_report_age_hours: 72`, `allow_missing_baseline: false`, `require_identity_verified: true` | Requires approved baseline comparison, verified endpoint model ID, and fresh evidence |

*(Re-calibrate thresholds whenever the base model, dataset, or test-set size changes. `tests/test_release_gate.py` validates that this policy accepts the measured full-run candidate and rejects base-level scores, 3-point quantization loss, and halved throughput.)*

---

## Environment Setup & Execution

### CPU Development & Testing
```bash
python -m venv .venv && source .venv/bin/activate
pip install --index-url https://download.pytorch.org/whl/cpu torch==2.13.0
pip install -r requirements-cpu.txt && pip install -e .
pytest -q            # 37 CPU tests (~40-90 s on 2 cores)
ruff check src scripts tests
```

### Single-GPU Training & Serving Setup
Requires one NVIDIA GPU with $\ge 15\text{ GB}$ VRAM (e.g., T4 `sm_75`), $\sim 40\text{ GB}$ free disk, compatible CUDA driver, and Hugging Face / PyPI access. Two virtualenvs isolate `llmcompressor` from `vllm`:

```bash
python -m venv .venv-train && .venv-train/bin/pip install -r requirements-gpu-train.txt -e .
python -m venv .venv-serve && .venv-serve/bin/pip install -r requirements-gpu-serve.txt -e .

# End-to-end idempotent orchestration (delete an output directory to redo that stage):
scripts/run_gpu_pipeline.sh smoke     # ~20 optimizer steps on 256 examples (pipeline check)
scripts/run_gpu_pipeline.sh full      # 20k examples x 2 epochs (~2,500 steps)
```

---

## Stage-by-Stage CLI Reference

### 1. Dataset Preparation
```bash
python -m qlora_vllm.prepare_data --source hf --out data/squad_qa --profile full
# Offline local JSON alternative:
python -m qlora_vllm.prepare_data --source local --train-json train-v1.1.json --test-json dev-v1.1.json --out data/squad_qa
```

### 2. QLoRA Training & Adapter Merging
```bash
python scripts/train.py --config configs/qlora.yaml             # full run (or configs/qlora_smoke.yaml)
python scripts/train.py --config configs/qlora.yaml --resume    # resume from latest checkpoint-*
python scripts/merge_adapter.py --adapter-dir artifacts/qlora-adapter --output-dir artifacts/merged-full
```

### 3. W4A16 Quantization, vLLM Serving & Benchmarking
```bash
python scripts/quantize_w4a16.py --model-dir artifacts/merged-full \
    --calibration data/squad_qa/calibration.jsonl --output-dir artifacts/quantized-w4a16-full

scripts/serve_vllm.sh start artifacts/quantized-w4a16-full 8001
python scripts/smoke_test_api.py --base-url http://localhost:8001/v1 --candidate-dir artifacts/quantized-w4a16-full
python -m qlora_vllm.bench --base-url http://localhost:8001/v1 --candidate-dir artifacts/quantized-w4a16-full \
    --prompts data/squad_qa/test.jsonl --requests 128 --concurrency 4 --warmup 8 --out reports/bench.json
```

### 4. Evaluation & Paired Bootstrap Comparison
```bash
python -m qlora_vllm.evaluate run --backend hf --variant base --model Qwen/Qwen2.5-1.5B-Instruct \
    --revision 989aa7980e4cf806f80c7fef2b1adb7bc71aa306 --test data/squad_qa/test.jsonl --out reports/base
python -m qlora_vllm.evaluate run --backend hf --variant finetuned --model artifacts/merged-full \
    --test data/squad_qa/test.jsonl --out reports/finetuned
python -m qlora_vllm.evaluate run --backend openai --variant quantized --base-url http://localhost:8001/v1 \
    --candidate-dir artifacts/quantized-w4a16-full --test data/squad_qa/test.jsonl --out reports/quantized

scripts/serve_vllm.sh stop artifacts/quantized-w4a16-full

python -m qlora_vllm.evaluate compare \
    --report base=reports/base/results.json \
    --report finetuned=reports/finetuned/results.json \
    --report quantized=reports/quantized/results.json \
    --out reports/comparison
```
> **Engine Confound Control:** Base and fine-tuned models above use `transformers.generate` while the quantized candidate uses vLLM. To eliminate inference-engine differences in `quantized − finetuned`, serve `artifacts/merged-full` via `scripts/serve_vllm.sh` and evaluate it with `--backend openai` as well.

### 5. Release Gate, Atomic Promotion & Rollback
```bash
python -m qlora_vllm.release_gate --policy configs/release_policy.yaml \
    --candidate reports/quantized/results.json --candidate-dir artifacts/quantized-w4a16-full \
    --finetuned reports/finetuned/results.json --bench reports/bench.json \
    [--baseline deploy/approved/current/release/results.json] \
    --out reports/release_decision.json --verify-weights

python -m qlora_vllm.promote --decision reports/release_decision.json \
    --candidate-dir artifacts/quantized-w4a16-full --approved-dir deploy/approved

python -m qlora_vllm.promote --rollback --approved-dir deploy/approved
scripts/serve_vllm.sh start deploy/approved/current 8000
```

---

## Deploying the Approved Artifact

Because Colab instances are ephemeral, restore the backed-up artifact (`artifacts/quantized-w4a16-full`, ~1.2 GB) and reports onto the target GPU server (`.venv-serve`), re-run fresh endpoint evaluation and benchmarking (required if reports exceed the 72 h freshness window), re-verify weights, and promote locally:

```bash
python -m qlora_vllm.release_gate --policy configs/release_policy.yaml \
    --candidate reports/full/quantized/results.json --candidate-dir artifacts/quantized-w4a16-full \
    --finetuned reports/full/finetuned/results.json --bench reports/full/bench.json \
    --baseline reports/full/quantized/results.json --out reports/full/release_decision_onprem.json --verify-weights

python -m qlora_vllm.promote --decision reports/full/release_decision_onprem.json \
    --candidate-dir artifacts/quantized-w4a16-full --approved-dir deploy/approved

scripts/serve_vllm.sh start deploy/approved/current 8000
python scripts/smoke_test_api.py --base-url http://localhost:8000/v1 --candidate-dir deploy/approved/current
```

---

## Testing, CI & Known Limitations

* **Automated CPU Suite (37 tests)**: Covers validation/rejection accounting, NFKC normalization, exact/near deduplication, grouped split determinism & leakage checks, ChatML loss masking and length policies, SQuAD metrics and paired bootstrap, artifact hashing/tamper detection, CPU/T4/A100 precision rules, an end-to-end `train.py → --resume → merge → evaluate → compare` run on a tiny synthetic Qwen2 model, mock OpenAI endpoint eval/bench/smoke tools, and comprehensive fail-closed release-gate + promotion/rollback tests.
* **CI Workflows**: [`.github/workflows/ci.yml`](.github/workflows/ci.yml) runs `ruff` and `pytest` on CPU runners; [`.github/workflows/gpu-pipeline.yml`](.github/workflows/gpu-pipeline.yml) provides a manual `workflow_dispatch` runner for self-hosted GPUs.
* **Known Limitations**:
  * *Single-run GPU evidence*: Full-profile numbers come from one Colab T4 session with checkpoint resume; multi-seed variance remains unmeasured. Two non-fatal `CUDACachingAllocator` OOM warnings occurred at steps 2267 and 2288 (`per_device_train_batch_size: 2` with `gradient_accumulation_steps: 8` gives identical effective batch size with more VRAM headroom).
  * *Baseline check in first release*: Initial full release skipped baseline regression checks (`allow_missing_baseline: true` in the illustrative policy) because no prior approved artifact existed.
  * *Serving & workload bounds*: T4 lacks FlashAttention-2 (Ampere+); vLLM defaults (`--dtype float16`, `--max-model-len 2048`, `--gpu-memory-utilization 0.85`) and benchmarks reflect short-answer extractive QA (`max_tokens=48`, concurrency 4).
  * *Non-gated paths*: `scripts/quantize_gguf.py` and vLLM LoRA-adapter serving are not part of the gated path and remain unverified.
  * *Paraphrase dedup*: MinHash detects lexical 3-gram overlap across contexts; semantically paraphrased questions on distinct contexts are not collapsed (and do not constitute context leakage).

---

## Repository Layout

```text
configs/                  qlora.yaml (full, T4), qlora_smoke.yaml, release_policy.yaml
scripts/                  train.py, merge_adapter.py, quantize_w4a16.py, quantize_gguf.py,
                          serve_vllm.sh, smoke_test_api.py, run_gpu_pipeline.sh
src/qlora_vllm/           prepare_data, dataset, config, hardware, artifacts, prompting,
                          metrics, evaluate, bench, release_gate, promote
tests/                    37 CPU tests + synthetic fixtures (squad_mini.json, example_release_policy.yaml)
evidence/full-20261031/   committed full-run reports, manifests, SHA256SUMS (no model weights)
notebooks/                colab_pipeline.ipynb
data/                     sample.jsonl (prepared splits gitignored)
artifacts/ reports/ deploy/  generated outputs (gitignored)
```
