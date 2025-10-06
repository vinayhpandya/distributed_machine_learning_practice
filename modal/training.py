import torch
from transformers import AutoTokenizer, AutoModelForCausalLM
from datasets import load_dataset
from datasets import load_from_disk
from trl import SFTTrainer, SFTConfig
import wandb
import os


def train():
    # Initialize wandb early
    wandb.init(project="smollm3-finetuning-vinay")

    model_name = "HuggingFaceTB/SmolLM3-3B"
    new_model_name = "vinayhpandya/smollm3-medical"

    # Load tokenizer
    tokenizer = AutoTokenizer.from_pretrained(model_name)
    tokenizer.pad_token = tokenizer.eos_token
    tokenizer.padding_side = "right"

    # Load and process dataset ONCE (before model loading)
    print("Loading dataset...")
    # dataset = load_dataset("ruslanmv/HealthCareMagic-100k")["train"].train_test_split(
    #     test_size=0.01
    # )

    # def format_medical_dataset(datapoint):
    #     message = [
    #         {"role": "system", "content": datapoint["instruction"]},
    #         {"role": "user", "content": datapoint["input"]},
    #         {"role": "assistant", "content": datapoint["output"]},
    #     ]
    #     text = tokenizer.apply_chat_template(
    #         message, tokenize=False, add_generation_prompt=False
    #     )
    #     return {"text": text}

    # print("Formatting datasets...")
    # formatted_train_dataset = dataset["train"].map(
    #     format_medical_dataset,
    #     remove_columns=dataset["train"].column_names,
    #     desc="Formatting train dataset",
    # )
    # formatted_eval_dataset = dataset["test"].map(
    #     format_medical_dataset,
    #     remove_columns=dataset["test"].column_names,
    #     desc="Formatting eval dataset",
    # )
    formatted_train_dataset = load_from_disk("/data/train")
    formatted_eval_dataset = load_from_disk("/data/eval")

    # Load model WITHOUT device_map (let FSDP handle it)
    print("Loading model...")
    model = AutoModelForCausalLM.from_pretrained(
        model_name,
        torch_dtype=torch.bfloat16,  # Use bfloat16 for A100
        trust_remote_code=True,
    )

    fsdp_config = {
        "fsdp_transformer_layer_cls_to_wrap": [
            "LlamaDecoderLayer"
        ],  # Adjust based on model architecture
        "fsdp_backward_prefetch": "backward_pre",
        "fsdp_state_dict_type": "SHARDED_STATE_DICT",
        "fsdp_offload_params": False,  # Set to True if running out of memory
    }

    # Enable gradient checkpointing for memory efficiency
    model.gradient_checkpointing_enable()

    # Training config without the problematic fsdp_config file
    training_config = SFTConfig(
        bf16=True,
        output_dir=f"./{new_model_name}",
        dataset_text_field="text",
        max_length=1024,
        # Training hyperparameters
        per_device_train_batch_size=32,  # Adjust based on your GPU memory
        per_device_eval_batch_size=16,
        gradient_accumulation_steps=16,
        learning_rate=5e-5,
        num_train_epochs=2,  # Start with 1 epoch
        max_steps=100,  # Limit steps for demo
        # Optimization
        warmup_steps=50,
        weight_decay=0.01,
        optim="adamw_torch",
        fsdp="full_shard auto_wrap",
        # Logging and saving
        logging_steps=10,
        save_steps=20,
        # regarding evaluation
        save_total_limit=2,
        eval_strategy="steps",
        eval_steps=50,
        # Memory optimization
        dataloader_num_workers=0,
        group_by_length=True,  # Group similar length sequences
        # Hugging Face Hub integration
        push_to_hub=False,  # Set to True to upload to Hub
        hub_model_id=f"your-username/{new_model_name}",
        # Experiment tracking
        report_to=["wandb"],  # Use trackio for experiment tracking
        run_name=f"{new_model_name}-training",
    )

    print("Starting training...")
    trainer = SFTTrainer(
        model=model,
        train_dataset=formatted_train_dataset,
        eval_dataset=formatted_eval_dataset,
        args=training_config,
    )

    trainer.train()

    # Save final model
    trainer.save_model(f"./{new_model_name}-final")
    print("Training complete!")


if __name__ == "__main__":
    train()
