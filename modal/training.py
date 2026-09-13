import torch
from transformers import AutoTokenizer, AutoModelForCausalLM, TrainerCallback
from datasets import load_from_disk
from trl import SFTTrainer, SFTConfig
import time
import os


class ProfCallback(TrainerCallback):
    """Steps the torch.profiler each training step. Only instantiated/used
    when ENABLE_PROFILER=true -- see train() below."""
    def __init__(self, prof):
        self.prof = prof

    def on_step_end(self, args, state, control, **kwargs):
        self.prof.step()


def train():
    # TRAIN_STRATEGY: "ddp" (default, matches current hardware) or "fsdp"
    train_strategy = os.environ.get("TRAIN_STRATEGY", "ddp").lower()
    print(f"{'='*60}\nTRAIN_STRATEGY = {train_strategy}\n{'='*60}")

    # BENCHMARK_STEPS: if set, caps training to a short timed comparison run
    benchmark_steps = os.environ.get("BENCHMARK_STEPS")

    # SMOKE_TEST: a ~5-step REAL run that still reaches the final save + Hub
    # push. Unlike BENCHMARK_STEPS (which returns early and skips saving), this
    # exists purely to validate the save/push path cheaply before committing to
    # a full ~2h run.
    smoke_test = os.environ.get("SMOKE_TEST", "false").lower() in ("1", "true", "yes")

    # ENABLE_PROFILER: off by default. The torch.profiler code path stays in
    # place either way -- this just decides whether it actually runs.
    enable_profiler = os.environ.get("ENABLE_PROFILER", "false").lower() in ("1", "true", "yes")
    print(f"ENABLE_PROFILER = {enable_profiler}")

    local_rank = os.getenv("LOCAL_RANK")
    device_string = "cuda:" + str(local_rank)
    print("Starting training on device:", device_string)

    # The HF Trainer's built-in TrackioCallback (activated by report_to=
    # ["trackio"] below) does its OWN trackio.init() and reads its target from
    # these env vars -- NOT from any manual trackio.init() we call. Without
    # them it defaults to project "huggingface" logging to a LOCAL dir inside
    # the container, so metrics never reach the Space. Set them here so the
    # callback logs to our existing Space.
    #
    # Reusing an existing Space avoids the 402 (Space *creation* requires HF
    # Pro; writing to an already-existing Space doesn't hit that check).
    os.environ.setdefault("TRACKIO_SPACE_ID", "vinayp27/trackio")
    os.environ["TRACKIO_PROJECT"] = "smollm3-finetuning-vinay"

    model_name = "HuggingFaceTB/SmolLM3-3B"
    # Per-strategy output repo so each run is traceable and runs don't clobber
    # each other (e.g. vinayp27/smollm3-medical-fsdp vs -ddp).
    new_model_name = f"vinayp27/smollm3-medical-{train_strategy}"

    # Load tokenizer
    tokenizer = AutoTokenizer.from_pretrained(model_name)
    tokenizer.pad_token = tokenizer.eos_token
    tokenizer.padding_side = "right"

    # Load pre-tokenized/pre-formatted dataset from the Modal volume
    print("Loading dataset...")
    formatted_train_dataset = load_from_disk("/data/train")
    formatted_eval_dataset = load_from_disk("/data/eval")

    # Load model WITHOUT device_map (let DDP/FSDP handle placement)
    print("Loading model...")
    model = AutoModelForCausalLM.from_pretrained(
        model_name,
        torch_dtype=torch.bfloat16,
        attn_implementation="flash_attention_2",
        trust_remote_code=True,
    )

    # Enable gradient checkpointing for memory efficiency
    model.gradient_checkpointing_enable()

    extra_args = {}
    if train_strategy == "fsdp":
        fsdp_arg = "full_shard auto_wrap"
        fsdp_config = {
            # Force FSDP1 (flat params) instead of FSDP2 (DTensor). FSDP2's
            # DTensor path throws "got mixed torch.Tensor and DTensor" on the
            # embedding after the first eval/save cycle -- FSDP1 avoids it.
            "fsdp_version": 1,
            # SmolLM3's actual decoder layer class -- NOT "LlamaDecoderLayer".
            # Using the wrong class name here means auto-wrap can't correctly
            # find layer boundaries to shard at.
            "fsdp_transformer_layer_cls_to_wrap": ["SmolLM3DecoderLayer"],
            "fsdp_backward_prefetch": "backward_pre",
            "fsdp_state_dict_type": "SHARDED_STATE_DICT",
            "fsdp_offload_params": False,  # Set to True if running out of memory
        }
    elif train_strategy == "ddp":
        fsdp_arg = ""
        fsdp_config = None
        extra_args = dict(ddp_backend="nccl", ddp_find_unused_parameters=False)
    else:
        raise ValueError(f"Unknown TRAIN_STRATEGY: {train_strategy!r} (expected 'ddp' or 'fsdp')")

    # max_steps: BENCHMARK_STEPS caps a short timed comparison run; SMOKE_TEST
    # caps a tiny run that still saves/pushes; otherwise -1 (HF default) means
    # "use num_train_epochs instead".
    if benchmark_steps:
        max_steps = int(benchmark_steps)
    elif smoke_test:
        max_steps = 5
    else:
        max_steps = -1

    training_config = SFTConfig(
        bf16=False,
        output_dir=f"./{new_model_name}",
        dataset_text_field="text",
        max_length=1024,
        # Training hyperparameters
        per_device_train_batch_size=8,  # Adjust based on your GPU memory
        per_device_eval_batch_size=2,
        gradient_accumulation_steps=8,
        learning_rate=5e-5,
        num_train_epochs=1,
        max_steps=max_steps,
        # Optimization
        warmup_steps=10,
        weight_decay=0.01,
        optim="adamw_torch_fused",
        fsdp=fsdp_arg,
        fsdp_config=fsdp_config,
        gradient_checkpointing_kwargs={"use_reentrant": False},
        # Logging and saving
        logging_steps=1 if (benchmark_steps or smoke_test) else 10,
        # No mid-training checkpoints. A full FSDP checkpoint (weights + fp32
        # Adam state, ~30GB+ for 3B) overflows the container's ephemeral disk
        # and fails with a truncated-write error at the first save. We only
        # want the final model anyway (trainer.save_model + push_to_hub at the
        # end), so skip periodic saves entirely. For crash-resilient mid-run
        # checkpoints on long runs, mount a Modal Volume at output_dir instead.
        save_strategy="no",
        eval_strategy="steps",
        eval_steps=50,
        # Memory / dataloader optimization
        dataloader_num_workers=4,
        dataloader_pin_memory=True,
        dataloader_persistent_workers=True,
        # Hugging Face Hub integration
        push_to_hub=not benchmark_steps,  # don't push throwaway benchmark runs
        hub_model_id=new_model_name,
        # Only push when training FINISHES cleanly -- not on every save_steps
        # checkpoint. Keeps the repo from filling with mid-run partial pushes,
        # so "what's in the repo" always maps to a completed run.
        hub_strategy="end",
        # Experiment tracking
        report_to=["trackio"],
        run_name=f"{new_model_name}-{train_strategy}-training",
        **extra_args,
    )

    print(f"Starting training... (strategy={train_strategy}, max_steps={max_steps})")
    trainer = SFTTrainer(
        model=model,
        train_dataset=formatted_train_dataset,
        eval_dataset=formatted_eval_dataset,
        args=training_config,
    )

    if enable_profiler:
        trace_dir = f"/profiler-traces/{train_strategy}"
        os.makedirs(trace_dir, exist_ok=True)
        prof = torch.profiler.profile(
            activities=[torch.profiler.ProfilerActivity.CPU, torch.profiler.ProfilerActivity.CUDA],
            schedule=torch.profiler.schedule(wait=1, warmup=1, active=3, repeat=1),
            on_trace_ready=torch.profiler.tensorboard_trace_handler(trace_dir),
            record_shapes=True,
            profile_memory=True,
        )
        prof.__enter__()
        trainer.add_callback(ProfCallback(prof))

    start_time = time.time()
    train_result = trainer.train()
    elapsed = time.time() - start_time

    if enable_profiler:
        prof.__exit__(None, None, None)
        print(f"Profiler traces written to {trace_dir}")

    metrics = train_result.metrics
    print(f"[{train_strategy}] wall clock: {elapsed:.1f}s")
    print(f"[{train_strategy}] train_runtime: {metrics.get('train_runtime')}")
    print(f"[{train_strategy}] train_samples_per_second: {metrics.get('train_samples_per_second')}")
    print(f"[{train_strategy}] train_steps_per_second: {metrics.get('train_steps_per_second')}")

    if benchmark_steps:
        print("Benchmark run complete (model not saved/pushed).")
        return

    # CRITICAL for FSDP: Trainer.save_model() only writes real weights
    # (.safetensors) when the FSDP state dict type is FULL_STATE_DICT. With
    # SHARDED_STATE_DICT (what we train with -- faster per-rank checkpoints),
    # the weight-saving branch is silently skipped and you get a repo with
    # only README/config and NO safetensors. So consolidate to a full state
    # dict on all ranks right before saving. See:
    # https://github.com/huggingface/transformers/issues/30491
    if train_strategy == "fsdp":
        trainer.accelerator.state.fsdp_plugin.set_state_dict_type("FULL_STATE_DICT")

        # FSDP keeps an fp32 "master copy" of parameters under the hood for
        # optimizer stability, even though bf16=True only controls autocast
        # during compute. When we gather FULL_STATE_DICT, it pulls from that
        # fp32 master copy, not the bf16 compute-cast version -- so the
        # consolidated weights come back as fp32 (~2x the intended size)
        # unless we explicitly cast back down. Only do this on the rank that
        # actually holds the full gathered weights.
        #if trainer.accelerator.is_main_process:

    # Save final model locally, then push explicitly. The periodic
    # every-save push (hub_strategy="every_save") is documented as
    # unreliable for models needing sharding (~5GB+, which this one is) --
    # tokenizer/config often lands but full weights don't. An explicit
    # push after training is the reliable path.
    trainer.save_model(f"./{new_model_name}-final")
    print("Pushing final model to the Hub...")
    trainer.push_to_hub(commit_message=f"Final model ({train_strategy} training)")
    print("Training complete! Model pushed to the Hub.")


if __name__ == "__main__":
    train()