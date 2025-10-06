import modal
from pathlib import Path

app = modal.App("smolm-tokenize-data")

# Create a volume to store the tokenized dataset
volume = modal.Volume.from_name("smollm-medical-data", create_if_missing=True)

# Lightweight image for tokenization (no GPU needed)
tokenize_image = modal.Image.debian_slim().pip_install(
    "transformers",
    "datasets",
    "torch",
    "huggingface_hub",
)


@app.function(
    image=tokenize_image,
    volumes={"/data": volume},
    timeout=3600,  # 1 hour timeout
    secrets=[modal.Secret.from_name("my-huggingface-secret")],
)
def tokenize_and_save():
    from transformers import AutoTokenizer
    from datasets import load_dataset
    import os

    model_name = "HuggingFaceTB/SmolLM3-3B"

    # Load tokenizer
    print("Loading tokenizer...")
    tokenizer = AutoTokenizer.from_pretrained(model_name)
    tokenizer.pad_token = tokenizer.eos_token
    tokenizer.padding_side = "right"

    # Load dataset
    print("Loading dataset...")
    dataset = load_dataset("ruslanmv/HealthCareMagic-100k")["train"].train_test_split(
        test_size=0.01
    )

    def format_medical_dataset(datapoint):
        message = [
            {"role": "system", "content": datapoint["instruction"]},
            {"role": "user", "content": datapoint["input"]},
            {"role": "assistant", "content": datapoint["output"]},
        ]
        text = tokenizer.apply_chat_template(
            message, tokenize=False, add_generation_prompt=False
        )
        return {"text": text}

    print("Formatting datasets...")
    formatted_train_dataset = dataset["train"].map(
        format_medical_dataset, desc="Formatting train dataset", num_proc=4
    )
    formatted_eval_dataset = dataset["test"].map(
        format_medical_dataset, desc="Formatting eval dataset", num_proc=4
    )

    # Save tokenized datasets to volume
    print("Saving tokenized datasets to volume...")
    formatted_train_dataset.save_to_disk("/data/train")
    formatted_eval_dataset.save_to_disk("/data/eval")

    # Save tokenizer as well
    tokenizer.save_pretrained("/data/tokenizer")

    # Commit changes to volume
    volume.commit()

    print("✅ Tokenization complete!")
    print(f"Train samples: {len(formatted_train_dataset)}")
    print(f"Eval samples: {len(formatted_eval_dataset)}")
    print(f"Saved to volume: /data/train and /data/eval")


@app.local_entrypoint()
def main():
    """
    Tokenize the dataset and save to Modal volume.

    Usage:
    modal run tokenize_dataset.py
    """
    tokenize_and_save.remote()
