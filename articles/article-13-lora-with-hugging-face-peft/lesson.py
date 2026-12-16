import argparse
import copy
import tempfile
import torch
from peft import LoraConfig, PeftModel, get_peft_model
from transformers import AutoModelForCausalLM, AutoTokenizer, GPT2Config, GPT2LMHeadModel

def main(model_id=None):
    torch.manual_seed(13)
    torch.set_num_threads(1)
    if model_id:
        base = AutoModelForCausalLM.from_pretrained(model_id)
        tokenizer = AutoTokenizer.from_pretrained(model_id)
        text = "Report: The emergency exit is blocked. Priority:"
        prompt = tokenizer.encode(text, add_special_tokens=False)
        complete = tokenizer.encode(text + " urgent", add_special_tokens=False)
        if complete[:len(prompt)] != prompt or len(complete) <= len(prompt):
            raise ValueError("Check tokenizer boundaries before masking the completion.")
    else:
        config = GPT2Config(vocab_size=16, n_positions=16, n_embd=16, n_layer=1, n_head=2, bos_token_id=1, eos_token_id=2)
        base = GPT2LMHeadModel(config)
        prompt, complete = [3, 4], [3, 4, 5, 6]
    if base.config.model_type != "gpt2":
        raise ValueError("This example targets GPT-2 c_attn layers.")

    untouched = copy.deepcopy(base)
    ids = torch.tensor([complete])
    labels = ids.clone()
    labels[:, :len(prompt)] = -100
    config = LoraConfig(r=4, lora_alpha=8, target_modules=["c_attn"],
                        fan_in_fan_out=True, task_type="CAUSAL_LM")
    model = get_peft_model(base, config)
    model.print_trainable_parameters()
    optimizer = torch.optim.AdamW((p for p in model.parameters() if p.requires_grad), lr=0.01)
    model.eval()
    before = model(ids, labels=labels).loss.item()
    model.train()
    for _ in range(18):
        optimizer.zero_grad()
        model(ids, labels=labels).loss.backward()
        optimizer.step()
    model.eval()
    with torch.no_grad():
        trained = model(ids, labels=labels)
    with tempfile.TemporaryDirectory() as directory:
        model.save_pretrained(directory)
        restored = PeftModel.from_pretrained(untouched, directory).eval()
        with torch.no_grad():
            assert torch.allclose(trained.logits, restored(ids).logits, atol=1e-5)
            merged = restored.merge_and_unload().eval()
            assert torch.allclose(trained.logits, merged(ids).logits, atol=1e-5)
    print(f"Completion loss {before:.3f} → {trained.loss.item():.3f}")

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", default=None, help="Optional compatible pretrained GPT-2 model ID.")
    main(parser.parse_args().model)
