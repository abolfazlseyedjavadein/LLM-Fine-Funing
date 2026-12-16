def first_experiment(changing_facts, has_preference_pairs, memory_limited):
    if changing_facts:
        return "Test retrieval against the current prompt baseline."
    adapter = "QLoRA" if memory_limited else "LoRA"
    if has_preference_pairs:
        return f"Evaluate SFT with {adapter}, then compare a separate DPO stage."
    return f"Evaluate completion-only SFT with {adapter} on held-out examples."

assert "retrieval" in first_experiment(True, True, True)
assert "DPO" in first_experiment(False, True, False)
assert "QLoRA" in first_experiment(False, False, True)
for case in [(True, False, True), (False, True, False), (False, False, True)]:
    print(first_experiment(*case))
