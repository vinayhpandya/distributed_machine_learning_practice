# Distributed Machine Learning Practice

Fine-tuning [SmolLM3-3B](https://huggingface.co/HuggingFaceTB/SmolLM3-3B) on a medical
Q&A dataset across 2 GPUs on [Modal](https://modal.com), with a switchable
**DDP vs FSDP** training strategy and a `torch.profiler` path for benchmarking.

The goal of this repo is practical: understand how the two distributed-training
strategies actually behave — memory footprint, throughput, and the failure modes
you hit in real runs — rather than just reading about them.

> 📖 **Write-up:** [Fitting a 3B Model on Two GPUs with FSDP: A Practical Walkthrough](https://vinayhpandya.github.io/posts/fsdp_training.html)
> covers why a 3B model doesn't fit on one 40 GB GPU, how FSDP shards it, the
> failures hit along the way, and how to read the profiler trace.

## What's here

| Path | Purpose |
|------|---------|
| `modal/launch_on_modal.py` | Modal app + entrypoint. Builds the image (torch, flash-attn, deps), requests `2×` GPUs, and launches the training script remotely. |
| `modal/launch_command.sh` | Sets `TRAIN_STRATEGY` / `BENCHMARK_STEPS` / `ENABLE_PROFILER` and invokes `torchrun --nproc-per-node=2`. |
| `modal/training.py` | The SFT training job. Loads the model, picks DDP or FSDP, trains with TRL's `SFTTrainer`, logs to trackio, and pushes the final model to the Hub. |
| `modal/tokenize_dataset.py` | One-off job that pre-tokenizes/formats the dataset and writes it to a Modal volume. |
| `modal/requirements.txt` | Python deps installed into the Modal image (torch/torchvision pinned separately in `launch_on_modal.py`). |
| `analyze_fsdp_traces.py` | Reads the profiler traces produced by an `ENABLE_PROFILER=true` run. |

## How it works

```
modal run --detach launch_on_modal.py --script "launch_command.sh"
        │
        ▼
launch_on_modal.py   →  builds image, provisions 2× GPUs, forwards env vars
        │
        ▼
launch_command.sh    →  torchrun --nnodes=1 --nproc-per-node=2 training.py
        │
        ▼
training.py          →  DDP or FSDP training  →  trackio metrics + Hub push
```

Modal does **not** forward your local shell environment into the container, so
`launch_on_modal.py` explicitly reads a small allow-list of vars
(`TRAIN_STRATEGY`, `ENABLE_PROFILER`, `BENCHMARK_STEPS`) at launch time and
passes them through to the remote subprocess.

## Running it

### Prerequisites

- A Modal account (`modal token new`)
- Modal secret `my-huggingface-secret` containing `HF_TOKEN`
- Modal volumes: `smollm-medical-data` (dataset, created by `tokenize_dataset.py`)
  and `profiler-traces` (created automatically)

### Train

```bash
# FSDP (shards weights/grads/optimizer state across both GPUs)
TRAIN_STRATEGY=fsdp modal run --detach launch_on_modal.py --script "launch_command.sh"

# DDP (full replica per GPU)
TRAIN_STRATEGY=ddp  modal run --detach launch_on_modal.py --script "launch_command.sh"
```

`--detach` keeps the job alive on Modal if your terminal closes or the network
drops. Follow it with:

```bash
modal app logs smolm-medical-training
```

### Benchmark (short, timed, no Hub push)

```bash
TRAIN_STRATEGY=fsdp BENCHMARK_STEPS=10 ENABLE_PROFILER=true \
    modal run --detach launch_on_modal.py --script "launch_command.sh"
```

`BENCHMARK_STEPS=N` caps training to `N` steps, bumps logging to every step, and
skips saving/pushing the model. `ENABLE_PROFILER=true` captures a
`torch.profiler` trace and commits it to the `profiler-traces` volume.

### Download profiler traces

```bash
modal volume ls  profiler-traces
modal volume get profiler-traces . ./my_traces
```

Then view with `tensorboard --logdir ./my_traces` or load the JSON in
[ui.perfetto.dev](https://ui.perfetto.dev). For a walkthrough of what the trace
shows, see [Reading the profiler trace](https://vinayhpandya.github.io/posts/fsdp_training.html#reading-the-profiler-trace).

## Configuration knobs

| Env var | Default | Effect |
|---------|---------|--------|
| `TRAIN_STRATEGY` | `ddp` | `ddp` or `fsdp`. |
| `BENCHMARK_STEPS` | *(unset)* | Cap training to N steps for timing; disables the Hub push. |
| `ENABLE_PROFILER` | `false` | Capture and persist `torch.profiler` traces. |
| `TRACKIO_SPACE_ID` | `vinayp27/trackio` | HF Space that receives trackio metrics. |

## Outputs

- **Final model** → pushed to `vinayp27/smollm3-medical-<strategy>` on the Hugging Face Hub
  (this is the only durable copy — the container filesystem is ephemeral).
- **Metrics** → trackio dashboard at your HF Space.
- **Profiler traces** → `profiler-traces` Modal volume (when enabled).

## Notes & gotchas

- **GPU scheduling.** `2×` GPU requests (`L40S:2`, `A100:2`, …) can queue waiting
  for a worker with two free GPUs on one machine. Single-GPU requests schedule
  much faster.
- **Memory.** DDP keeps a full copy of weights + gradients + Adam state on *every*
  GPU (~36 GB for a 3B model). FSDP shards all three, roughly halving per-GPU
  usage on 2 GPUs. See the [memory breakdown in the blog post](https://vinayhpandya.github.io/posts/fsdp_training.html#why-the-model-doesnt-fit-where-the-memory-goes)
  for details.
- **FSDP version.** This repo pins `fsdp_version: 1` in the FSDP config. FSDP2's
  DTensor path throws `got mixed torch.Tensor and DTensor` on the embedding after
  the first eval/save cycle; FSDP1 avoids it
  ([details](https://vinayhpandya.github.io/posts/fsdp_training.html#gotcha-1-fsdp2s-dtensor-error-after-the-first-eval)).
- **Checkpointing.** `save_strategy="no"` — periodic FSDP checkpoints overflow the
  container's ephemeral disk. Only the final model is saved and pushed. For
  crash-resilient long runs, mount a Modal volume at `output_dir`
  ([details](https://vinayhpandya.github.io/posts/fsdp_training.html#gotcha-2-checkpoint-save-fills-the-disk-and-truncates)).
