import os
import modal

from modal import gpu

TWO_HOURS = 2 * 60 * 60
SIXTEEN_GB = 16 * 1024

app = modal.App("smolm-medical-training")

image = (
    modal.Image.debian_slim()
    .pip_install_from_requirements("requirements.txt")
    .pip_install(
        "https://github.com/Dao-AILab/flash-attention/releases/download/v2.7.3/flash_attn-2.7.3+cu12torch2.5cxx11abiFALSE-cp311-cp311-linux_x86_64.whl"
    )
    .add_local_dir(".", "/root")
)
volume = modal.Volume.from_name("smollm-medical-data", create_if_missing=False)
profiler_volume = modal.Volume.from_name("profiler-traces-bigger-batch", create_if_missing=True)

@app.function(
    gpu="L40S:2",
    image=image,
    timeout=2 * 60 * 60,
    memory=16 * 1024,
    volumes={"/data": volume,
              "/profiler-traces-bigger-batch": profiler_volume},
    secrets=[
        modal.Secret.from_name("my-huggingface-secret"),  # HF_TOKEN
        modal.Secret.from_name("wandb-secret"),  # WANDB_API_KEY
    ],
)
def launch_script(script: str):
    import subprocess

    script_path = f"/root/{script}"
    os.chmod(script_path, 0o755)  # make script executable

    print(f"Running script: {script_path}")
    subprocess.run([script_path], check=True, cwd="/root", env=os.environ.copy())
    print("\n" + "="*50)
    print("Committing profiler traces to Modal volume...")
    profiler_volume.commit()
    print("✅ Profiler traces successfully committed!")
    print("Download with: modal volume get profiler-traces ./my_traces")
    print("="*50)


@app.local_entrypoint()
def main(script: str):
    """
    Launch a script remotely on modal.
    ```bash
    export HF_TOKEN="your_huggingface_token"  # if using a gated model such as llama3
    modal run --detach launch_on_modal.py --script "run_qwen2_vl.sh"
    ```
    """
    launch_script.remote(script=script)
