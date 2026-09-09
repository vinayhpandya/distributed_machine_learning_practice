import torch
from transformers import AutoTokenizer, AutoModelForCausalLM, TrainerCallback
from datasets import load_dataset
from datasets import load_from_disk
from trl import SFTTrainer, SFTConfig
import wandb
import os


class ProfCallback(TrainerCallback):
    def __init__(self, prof):
        self.prof = prof

    def on_step_end(self, args, state, control, **kwargs):
        self.prof.step()

def train():
    # Initialize wandb early

    local_rank = os.getenv("LOCAL_RANK")
    device_string = "cuda:" + str(local_rank)
    print("Starting training on device : ", device_string)

    model_name = "HuggingFaceTB/SmolLM3-3B"
    new_model_name = "vinayp27/smollm3-medical"

    # Load tokenizer
    tokenizer = AutoTokenizer.from_pretrained(model_name)
    tokenizer.pad_token = tokenizer.eos_token
    tokenizer.padding_side = "right"

    # Load and process dataset ONCE (before model loading)
    # print("Loading dataset...")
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
    #     ],  # Adjust based on model architecture
    #     "fsdp_backward_prefetch": "backward_pre",
    #     "fsdp_state_dict_type": "SHARDED_STATE_DICT",
    #     "fsdp_offload_params": False,  # Set to True if running out of memory
    # }

    # Enable gradient checkpointing for memory efficiency
    model.gradient_checkpointing_enable()

    # Training config without the problematic fsdp_config file
    training_config = SFTConfig(
        bf16=True,
        output_dir=f"./{new_model_name}",
        dataset_text_field="text",
        max_length=1024,
        # Training hyperparameters
        per_device_train_batch_size=8,  # Adjust based on your GPU memory
        per_device_eval_batch_size=2,
        gradient_accumulation_steps=8,
        learning_rate=5e-5,
        num_train_epochs=1,  # Start with 1 epoch
        ddp_backend="nccl",  # Use NCCL for NVIDIA GPUs
        ddp_find_unused_parameters=False,
        # Optimization
        warmup_steps=10,
        weight_decay=0.01,
        optim="adamw_torch_fused",
        # Logging and saving
        logging_steps=50,
        save_steps=20,

        gradient_checkpointing_kwargs={'use_reentrant':False},
        # regarding evaluation
        save_total_limit=2,
        eval_strategy="steps",
        eval_steps=50,
        # Memory optimization
        dataloader_num_workers=4,
        dataloader_pin_memory=True,
        dataloader_persistent_workers=True,
        group_by_length=True,  # Group similar length sequences
        # Hugging Face Hub integration
        push_to_hub=True,  # Set to True to upload to Hub
        hub_model_id=new_model_name,
        # Experiment tracking
        report_to=["trackio"],  # Use trackio for experiment tracking
        run_name=f"{new_model_name}-ddp-training-bigger-batch",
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
