import argparse

BASE = "Qwen/Qwen2.5-0.5B"

def train(output):
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig
    from peft import LoraConfig, get_peft_model, prepare_model_for_kbit_training

    if not torch.cuda.is_available():
        raise RuntimeError("Select an NVIDIA GPU runtime for the training path.")
    torch.manual_seed(18)
    dtype = torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16
    config = BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_quant_type="nf4",
                                bnb_4bit_use_double_quant=True, bnb_4bit_compute_dtype=dtype)
    tokenizer = AutoTokenizer.from_pretrained(BASE)
    base = AutoModelForCausalLM.from_pretrained(BASE, quantization_config=config, device_map={"": 0})
    base.config.use_cache = False
    model = get_peft_model(
        prepare_model_for_kbit_training(base),
        LoraConfig(r=8, lora_alpha=16, target_modules=["q_proj", "v_proj"], task_type="CAUSAL_LM"),
    )
    model.print_trainable_parameters()
    prompt = "Report: The fire exit is blocked. Priority:"
    prefix = tokenizer.encode(prompt, add_special_tokens=False)
    complete = tokenizer.encode(prompt + " urgent", add_special_tokens=False)
    if complete[:len(prefix)] != prefix or len(complete) <= len(prefix):
        raise ValueError("Inspect the token boundary before applying completion masking.")
    ids = torch.tensor([complete], device="cuda")
    labels = ids.clone()
    labels[:, :len(prefix)] = -100
    optimizer = torch.optim.AdamW((p for p in model.parameters() if p.requires_grad), lr=0.0002)
    model.train()
    for step in range(8):
        optimizer.zero_grad()
        loss = model(ids, labels=labels).loss
        loss.backward()
        optimizer.step()
        print(f"Step {step + 1}: {loss.item():.4f}")
    model.save_pretrained(output)
    tokenizer.save_pretrained(output)

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--output", default="qlora-adapter")
    args = parser.parse_args()
    if args.dry_run:
        print("GPU training plan: NF4 base", BASE, "plus rank-8 LoRA on query and value projections.")
    else:
        train(args.output)
