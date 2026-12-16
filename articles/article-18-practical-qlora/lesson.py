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
    def example(report, answer):
        prompt = f"Report: {report} Priority:"
        prefix = tokenizer.encode(prompt, add_special_tokens=False)
        complete = tokenizer.encode(prompt + " " + answer, add_special_tokens=False)
        if complete[:len(prefix)] != prefix or len(complete) <= len(prefix):
            raise ValueError("Check the prompt boundary before masking.")
        ids = torch.tensor([complete], device="cuda")
        labels = ids.clone()
        labels[:, :len(prefix)] = -100
        return dict(input_ids=ids, labels=labels)

    training = [example("The fire exit is blocked.", "urgent"),
                example("The office clock is slow.", "routine")]
    unseen = "A cabinet is blocking the emergency exit."

    @torch.no_grad()
    def evaluate():
        model.eval()
        for label in ("urgent", "routine"):
            loss = model(**example(unseen, label)).loss.item()
            print(f"Held-out mean token loss for {label}: {loss:.4f}")
        prompt = tokenizer(f"Report: {unseen} Priority:", return_tensors="pt").to("cuda")
        ids = model.generate(**prompt, do_sample=False, max_new_tokens=5,
                             pad_token_id=tokenizer.eos_token_id)
        print("Generated:", tokenizer.decode(ids[0, prompt.input_ids.size(1):]))

    evaluate()
    optimizer = torch.optim.AdamW((p for p in model.parameters() if p.requires_grad), lr=0.0002)
    model.train()
    for step in range(8):
        optimizer.zero_grad()
        loss = model(**training[step % len(training)]).loss
        loss.backward()
        optimizer.step()
        print(f"Step {step + 1}: {loss.item():.4f}")
    evaluate()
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
