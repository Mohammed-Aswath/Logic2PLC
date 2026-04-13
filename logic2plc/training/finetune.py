from __future__ import annotations

import argparse
import gc
import json
from pathlib import Path
from typing import Any, Dict, List

import torch
from datasets import load_dataset
from peft import LoraConfig, PeftModel, get_peft_model, prepare_model_for_kbit_training
from transformers import (
    AutoModelForCausalLM,
    AutoTokenizer,
    BitsAndBytesConfig,
    TrainingArguments,
)
from trl import SFTTrainer

from logic2plc.compiler.ir_schema import validate_ir


DEFAULT_MODEL = "deepseek-ai/deepseek-coder-6.7b-instruct"
DEFAULT_DATASET = Path("logic2plc/training/data/sft_train.jsonl")
DEFAULT_OUTPUT_DIR = Path("logic2plc/training/output/deepseek_ir_lora")
PROMPT_PREFIX = "You are a PLC generator. Output strict JSON."
TEST_INPUTS = [
    "Turn motor on when temperature > 50",
    "Start pump if pressure < 10 and stop if > 20",
]


def _clear_memory() -> None:
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()


def _load_tokenizer(model_name: str):
    tokenizer = AutoTokenizer.from_pretrained(model_name, trust_remote_code=True)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    tokenizer.padding_side = "right"
    return tokenizer


def _load_quantized_model(model_name: str):
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA GPU is required for 4-bit QLoRA fine-tuning.")

    quantization_config = BitsAndBytesConfig(
        load_in_4bit=True,
        bnb_4bit_quant_type="nf4",
        bnb_4bit_use_double_quant=True,
        bnb_4bit_compute_dtype=torch.bfloat16,
    )
    try:
        return AutoModelForCausalLM.from_pretrained(
            model_name,
            quantization_config=quantization_config,
            device_map="auto",
            trust_remote_code=True,
        )
    except Exception as error:
        message = str(error).lower()
        if "bitsandbytes" in message or "4bit" in message or "cuda" in message:
            raise RuntimeError(
                "Failed to load 4-bit model. Ensure bitsandbytes has CUDA support, "
                "CUDA drivers are installed, and torch CUDA build matches your system."
            ) from error
        raise


def _discover_lora_targets(model: Any) -> List[str]:
    available = {name.split(".")[-1] for name, _ in model.named_modules()}
    llama_like = ["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"]
    fallback = ["Wqkv", "fc1", "fc2"]

    selected = [name for name in llama_like if name in available]
    if selected:
        return selected

    selected = [name for name in fallback if name in available]
    if selected:
        return selected

    raise RuntimeError(
        "Could not detect LoRA target modules automatically. "
        "Inspect model.named_modules() and set target modules explicitly."
    )


def _load_training_dataset(dataset_path: Path):
    if not dataset_path.exists():
        raise FileNotFoundError(f"Dataset not found: {dataset_path}")
    return load_dataset("json", data_files=str(dataset_path), split="train")


def clean_dataset(dataset):
    def _fix(example):
        text = example.get("text", "")

        if isinstance(text, list):
            text = text[0] if text else ""

        text = str(text)
        return {"text": text}

    dataset = dataset.map(_fix, remove_columns=dataset.column_names)
    return dataset


def train(
    model_name: str = DEFAULT_MODEL,
    dataset_path: Path = DEFAULT_DATASET,
    output_dir: Path = DEFAULT_OUTPUT_DIR,
    batch_size: int = 1,
    gradient_accumulation: int = 8,
    max_seq_length: int = 512,
    epochs: int = 1,
    learning_rate: float = 2e-4,
) -> None:
    _clear_memory()
    tokenizer = _load_tokenizer(model_name)
    model = _load_quantized_model(model_name)
    model = prepare_model_for_kbit_training(model)
    model.gradient_checkpointing_enable()
    model.config.use_cache = False
    target_modules = _discover_lora_targets(model)
    lora_config = LoraConfig(
        r=8,
        lora_alpha=16,
        lora_dropout=0.05,
        bias="none",
        task_type="CAUSAL_LM",
        target_modules=target_modules,
    )
    model = get_peft_model(model, lora_config)

    dataset = _load_training_dataset(dataset_path)
    if "text" not in dataset.column_names:
        raise ValueError("Dataset must contain a 'text' column for tokenization.")
    if len(dataset) == 0:
        raise ValueError("Dataset is empty.")

    print(dataset[0])
    print(type(dataset[0]["text"]))

    dataset = clean_dataset(dataset)
    dataset = dataset.with_format("python")
    dataset = dataset.filter(lambda x: len(x["text"].strip()) > 0)
    dataset = dataset.map(lambda x: {"text": x["text"][:2000]})

    if len(dataset) == 0:
        raise ValueError("Dataset has no non-empty 'text' samples after cleaning.")

    def formatting_func(example):
        text = example["text"]

        if isinstance(text, list):
            cleaned_batch = []
            for item in text:
                if isinstance(item, list):
                    item = item[0] if item else ""
                cleaned_batch.append(str(item))
            return cleaned_batch

        return str(text)

    print(formatting_func(dataset[0]))
    print(type(formatting_func(dataset[0])))

    print("Sample check:")
    sample_count = min(5, len(dataset))
    for i in range(sample_count):
        sample_text = dataset[i]["text"]
        print(type(sample_text), sample_text[:50])

    bf16_supported = torch.cuda.is_available() and torch.cuda.is_bf16_supported()

    training_args = TrainingArguments(
        output_dir=str(output_dir),
        per_device_train_batch_size=batch_size,
        gradient_accumulation_steps=gradient_accumulation,
        num_train_epochs=epochs,
        learning_rate=learning_rate,
        max_grad_norm=0.3,
        warmup_ratio=0.03,
        logging_steps=5,
        save_strategy="epoch",
        optim="paged_adamw_8bit",
        lr_scheduler_type="cosine",
        bf16=bf16_supported,
        fp16=torch.cuda.is_available() and not bf16_supported,
        gradient_checkpointing=True,
        report_to="none",
        remove_unused_columns=True,
        dataloader_pin_memory=False,
    )

    trainer = SFTTrainer(
        model=model,
        tokenizer=tokenizer,
        train_dataset=dataset,
        formatting_func=formatting_func,
        max_seq_length=512,
        packing=False,
        args=training_args,
    )
    trainer.train()

    output_dir.mkdir(parents=True, exist_ok=True)
    trainer.model.save_pretrained(str(output_dir))
    tokenizer.save_pretrained(str(output_dir))
    with (output_dir / "train_config.json").open("w", encoding="utf-8") as handle:
        json.dump(
            {
                "model_name": model_name,
                "dataset_path": str(dataset_path),
                "batch_size": batch_size,
                "gradient_accumulation": gradient_accumulation,
                "max_seq_length": max_seq_length,
                "epochs": epochs,
                "learning_rate": learning_rate,
                "lora_target_modules": target_modules,
            },
            handle,
            indent=2,
        )

    print("Training complete.")
    print(f"Adapter saved to: {output_dir}")


def _extract_json_object(text: str) -> Dict[str, Any]:
    stripped = text.strip()
    if stripped.startswith("```"):
        stripped = "\n".join(
            line for line in stripped.splitlines() if not line.strip().startswith("```")
        ).strip()

    if "{" not in stripped or "}" not in stripped:
        raise ValueError("No JSON object in response")

    start = stripped.find("{")
    end = stripped.rfind("}") + 1
    candidate = stripped[start:end]
    return json.loads(candidate)


def _generate(model: Any, tokenizer: Any, nl_input: str, max_new_tokens: int = 256) -> str:
    prompt = f"{PROMPT_PREFIX}\n\nInput:\n{nl_input}\n\nOutput:\n"
    inputs = tokenizer(prompt, return_tensors="pt").to(next(model.parameters()).device)
    with torch.inference_mode():
        output_ids = model.generate(
            **inputs,
            max_new_tokens=max_new_tokens,
            do_sample=False,
            num_beams=1,
            pad_token_id=tokenizer.pad_token_id,
            eos_token_id=tokenizer.eos_token_id,
        )
    generated_ids = output_ids[0][inputs["input_ids"].shape[1] :]
    return tokenizer.decode(generated_ids, skip_special_tokens=True).strip()


def _validate_generated_ir(text: str) -> str:
    payload = _extract_json_object(text)
    validate_ir(payload)
    return "PASS"


def compare(
    model_name: str = DEFAULT_MODEL,
    adapter_dir: Path = DEFAULT_OUTPUT_DIR,
) -> None:
    if not adapter_dir.exists():
        raise FileNotFoundError(f"Adapter directory not found: {adapter_dir}")

    _clear_memory()
    tokenizer = _load_tokenizer(model_name)
    base_model = _load_quantized_model(model_name)

    print("=== BEFORE FINE-TUNE (base model) ===")
    for nl_input in TEST_INPUTS:
        output = _generate(base_model, tokenizer, nl_input)
        try:
            status = _validate_generated_ir(output)
        except Exception as error:
            status = f"FAIL ({error})"
        print(f"\nInput: {nl_input}\nStatus: {status}\nOutput: {output}\n")

    model_with_adapter = PeftModel.from_pretrained(base_model, str(adapter_dir))

    print("=== AFTER FINE-TUNE (LoRA adapter) ===")
    for nl_input in TEST_INPUTS:
        output = _generate(model_with_adapter, tokenizer, nl_input)
        try:
            status = _validate_generated_ir(output)
        except Exception as error:
            status = f"FAIL ({error})"
        print(f"\nInput: {nl_input}\nStatus: {status}\nOutput: {output}\n")


def _parse_args():
    parser = argparse.ArgumentParser(description="Fine-tune DeepSeek for NL->IR JSON generation.")
    subparsers = parser.add_subparsers(dest="command", required=True)

    train_parser = subparsers.add_parser("train", help="Run QLoRA fine-tuning.")
    train_parser.add_argument("--model-name", default=DEFAULT_MODEL)
    train_parser.add_argument("--dataset-path", type=Path, default=DEFAULT_DATASET)
    train_parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR)
    train_parser.add_argument("--batch-size", type=int, default=1)
    train_parser.add_argument("--gradient-accumulation", type=int, default=8)
    train_parser.add_argument("--max-seq-length", type=int, default=512)
    train_parser.add_argument("--epochs", type=int, default=1)
    train_parser.add_argument("--learning-rate", type=float, default=2e-4)

    compare_parser = subparsers.add_parser("compare", help="Compare base vs fine-tuned adapter.")
    compare_parser.add_argument("--model-name", default=DEFAULT_MODEL)
    compare_parser.add_argument("--adapter-dir", type=Path, default=DEFAULT_OUTPUT_DIR)

    return parser.parse_args()


def main() -> None:
    args = _parse_args()
    if args.command == "train":
        train(
            model_name=args.model_name,
            dataset_path=args.dataset_path,
            output_dir=args.output_dir,
            batch_size=args.batch_size,
            gradient_accumulation=args.gradient_accumulation,
            max_seq_length=args.max_seq_length,
            epochs=args.epochs,
            learning_rate=args.learning_rate,
        )
    elif args.command == "compare":
        compare(model_name=args.model_name, adapter_dir=args.adapter_dir)
    else:
        raise ValueError(f"Unknown command: {args.command}")


if __name__ == "__main__":
    main()
