import os
import modal

from modal import gpu

TWO_HOURS = 2 * 60 * 60
SIXTEEN_GB = 16 * 1024

app = modal.App("smolm-medical-training")

image = (
    modal.Image.debian_slim()
    .pip_install_from_requirements("requirements.txt")
    .add_local_dir(".", "/root")
)
volume = modal.Volume.from_name("smollm-medical-data", create_if_missing=False)


@app.function(
    gpu="A100-80GB:2",
    image=image,
    timeout=2 * 60 * 60,
    memory=16 * 1024,
    volumes={"/data": volume},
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
