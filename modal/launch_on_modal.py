import os
import modal

from modal import gpu

TWO_HOURS = 2 * 60 * 60
SIXTEEN_GB = 16 * 1024

app = modal.App("smolm-medical-training")

FLASH_ATTN_WHEEL = (
    "https://github.com/Dao-AILab/flash-attention/releases/download/v2.7.4.post1/"
    "flash_attn-2.7.4.post1+cu12torch2.6cxx11abiFALSE-cp311-cp311-linux_x86_64.whl"
)

image = (
    modal.Image.debian_slim(python_version="3.11")  # cp311 matches the wheel above
    .pip_install("torch==2.6.0")  # must match the wheel's "torch2.6" tag exactly
    .pip_install(FLASH_ATTN_WHEEL)  # prebuilt -- no nvcc/compilation needed
    .pip_install_from_requirements("requirements.txt")  # torch/torchvision removed from this file -- see below
    .add_local_dir(".", "/root")
)
volume = modal.Volume.from_name("smollm-medical-data", create_if_missing=False)
profiler_volume = modal.Volume.from_name("profiler-traces", create_if_missing=True)

@app.function(
    gpu="A100-40GB:2",
    image=image,
    timeout=4 * 60 * 60,
    memory=16 * 1024,
    volumes={"/data": volume, "/profiler-traces": profiler_volume},
    secrets=[
        modal.Secret.from_name("my-huggingface-secret"),  # HF_TOKEN -- also used by trackio to create/write the Space
    ],
)
def launch_script(script: str, env_overrides: dict | None = None):
    import subprocess

    script_path = f"/root/{script}"
    os.chmod(script_path, 0o755)  # make script executable

    # Local shell env vars are NOT forwarded to the Modal container, so the
    # caller passes them explicitly and we merge them into the subprocess env.
    env = os.environ.copy()
    if env_overrides:
        env.update(env_overrides)

    print(f"Running script: {script_path}")
    print(f"Env overrides: {env_overrides}")
    subprocess.run([script_path], check=True, cwd="/root", env=env)

    # Only persist profiler traces if ENABLE_PROFILER was actually turned on
    # for this run -- otherwise /profiler-traces is empty, nothing to commit.
    if env.get("ENABLE_PROFILER", "false").lower() in ("1", "true", "yes"):
        print("\n" + "=" * 50)
        print("Committing profiler traces to Modal volume...")
        profiler_volume.commit()
        print("Profiler traces committed.")
        print("Download with: modal volume get profiler-traces ./my_traces")
        print("=" * 50)


# Env vars set on your LOCAL shell (e.g. TRAIN_STRATEGY=ddp ... modal run ...)
# do not reach the container. We read them here at launch time and forward them.
PASSTHROUGH_ENV = ("TRAIN_STRATEGY", "ENABLE_PROFILER", "BENCHMARK_STEPS", "SMOKE_TEST")


@app.local_entrypoint()
def main(script: str):
    """
    Launch a script remotely on modal, fully detached.

    ```bash
    TRAIN_STRATEGY=ddp ENABLE_PROFILER=true BENCHMARK_STEPS=10 \
        modal run --detach launch_on_modal.py --script "launch_command.sh"
    ```

    Uses .spawn() so the local process returns immediately -- the job keeps
    running on Modal even if this terminal closes or the network drops.
    Track it later with:  modal app logs smolm-medical-training
    """
    env_overrides = {k: os.environ[k] for k in PASSTHROUGH_ENV if k in os.environ}
    call = launch_script.spawn(script=script, env_overrides=env_overrides)
    print(f"Launched detached run. Function call id: {call.object_id}")
    print("Forwarded env:", env_overrides)
    print("Follow logs with: modal app logs smolm-medical-training")