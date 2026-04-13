import torch
from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig
import gc

try:
    print("Clearing cache...")
    torch.cuda.empty_cache()
    gc.collect()

    print("Setting up quantization...")
    bnb_config = BitsAndBytesConfig(
        load_in_4bit=True,
        bnb_4bit_use_double_quant=True,
        bnb_4bit_quant_type="nf4",
        bnb_4bit_compute_dtype=torch.bfloat16,
    )

    print("Loading model...")
    model = AutoModelForCausalLM.from_pretrained(
        "deepseek-ai/deepseek-coder-6.7b-instruct",
        quantization_config=bnb_config,
        device_map="auto",
        trust_remote_code=True,
    )

    print("Loading tokenizer...")
    tokenizer = AutoTokenizer.from_pretrained(
        "deepseek-ai/deepseek-coder-6.7b-instruct"
    )

    allocated = torch.cuda.memory_allocated() / 1e9
    reserved = torch.cuda.memory_reserved() / 1e9

    print(f"\nVRAM Allocated: {allocated:.2f} GB")
    print(f"VRAM Reserved : {reserved:.2f} GB")

    print("\nRunning inference test...")
    inputs = tokenizer("Turn motor on when temp > 50", return_tensors="pt").to("cuda")

    with torch.no_grad():
        outputs = model.generate(**inputs, max_new_tokens=30)

    print("\nOutput:")
    print(tokenizer.decode(outputs[0], skip_special_tokens=True))

    print("\n✅ SETUP OK")

except torch.cuda.OutOfMemoryError:
    print("\n❌ CUDA OOM ERROR")
    print("→ Reduce sequence length or restart system")

except Exception as e:
    print("\n❌ ERROR:", str(e))