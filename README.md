# LLM Fine-Tuning companion code

Runnable examples for the CodeTips Academy series.

- [Article 02 — Understanding the LLM Training Process](articles/article-02-llm-training-process/README.md) includes a CPU-only training step, and a finite-difference gradient check.
- [Read the series](https://codetipsacademy.com/Articles/Series/fine-tuning-methods)

## Lesson projects

The full article index is at [CodeTips Academy](https://codetipsacademy.com/Articles/Series/fine-tuning-methods). Each coding lesson includes a complete Python script and a Colab notebook.

- Part 04. [Full Fine-Tuning of Large Language Models](articles/article-04-full-fine-tuning/README.md)
- Part 05. [Partial Fine-Tuning and Layer Freezing](articles/article-05-partial-fine-tuning/README.md)
- Part 06. [Introduction to Parameter-Efficient Fine-Tuning (PEFT)](articles/article-06-parameter-efficient-fine-tuning/README.md)
- Part 07. [Bottleneck Adapters Explained from Scratch](articles/article-07-bottleneck-adapters/README.md)
- Part 08. [Prompt Tuning and Soft Prompts](articles/article-08-prompt-tuning/README.md)
- Part 09. [Prefix Tuning](articles/article-09-prefix-tuning/README.md)
- Part 10. [IA³ — Activation-Based Parameter-Efficient Fine-Tuning](articles/article-10-ia3/README.md)
- Part 11. [LoRA Explained from First Principles](articles/article-11-lora-from-first-principles/README.md)
- Part 12. [Implementing LoRA from Scratch Using PyTorch](articles/article-12-lora-from-scratch/README.md)
- Part 13. [Fine-Tuning an LLM Using Hugging Face PEFT and LoRA](articles/article-13-lora-with-hugging-face-peft/README.md)
- Part 14. [Understanding LoRA Hyperparameters](articles/article-14-lora-hyperparameters/README.md)
- Part 15. [Advanced LoRA Variants](articles/article-15-advanced-lora-variants/README.md)
- Part 16. [Quantization for Large Language Models](articles/article-16-llm-quantization/README.md)
- Part 17. [QLoRA Explained from Scratch](articles/article-17-qlora-from-scratch/README.md)
- Part 18. [Practical QLoRA Fine-Tuning](articles/article-18-practical-qlora/README.md)
- Part 19. [Comparing Full Fine-Tuning, LoRA, QLoRA and DoRA](articles/article-19-compare-full-lora-qlora-dora/README.md)
- Part 20. [Preparing High-Quality LLM Fine-Tuning Datasets](articles/article-20-prepare-fine-tuning-data/README.md)
- Part 21. [Chat Templates, Tokenization and Loss Masking](articles/article-21-chat-templates-and-loss-masking/README.md)
- Part 22. [Supervised Fine-Tuning (SFT)](articles/article-22-supervised-fine-tuning/README.md)
- Part 23. [Continued Pretraining and Domain Adaptation](articles/article-23-continued-pretraining/README.md)
- Part 24. [Understanding Preference Learning and Reward Models](articles/article-24-preference-learning-and-reward-models/README.md)
- Part 25. [Reinforcement Learning from Human Feedback (RLHF)](articles/article-25-rlhf/README.md)
- Part 26. [Proximal Policy Optimization (PPO) for LLMs](articles/article-26-ppo-for-llms/README.md)
- Part 27. [Direct Preference Optimization (DPO)](articles/article-27-direct-preference-optimization/README.md)
- Part 28. [Advanced Preference Optimization Methods](articles/article-28-advanced-preference-methods/README.md)
- Part 29. [Group Relative Policy Optimization (GRPO)](articles/article-29-group-relative-policy-optimization/README.md)
- Part 30. [RLVR, RLAIF and Reasoning Model Training](articles/article-30-rlvr-rlaif-and-reasoning/README.md)
- Part 31. [Knowledge Distillation for LLMs](articles/article-31-knowledge-distillation/README.md)
- Part 32. [Evaluating Fine-Tuned LLMs](articles/article-32-evaluate-fine-tuned-llms/README.md)
- Part 33. [Optimizing GPU Memory During Fine-Tuning](articles/article-33-gpu-memory-during-training/README.md)
- Part 34. [Deploying Fine-Tuned LLMs](articles/article-34-deploy-fine-tuned-llms/README.md)
- Part 35. [Complete End-to-End LLM Fine-Tuning Project](articles/article-35-end-to-end-fine-tuning-project/README.md)
- Part 36. [Choosing the Best LLM Fine-Tuning Method](articles/article-36-choose-fine-tuning-method/README.md)

## Small Transformer experiments

Parts 04, 22, 23, 27, 29 and 35 include a second program. In the lesson folder, install the packages with **python -m pip install -r requirements.txt**, then run **python transformer.py**. Each experiment starts with a tiny random GPT-2 and a local vocabulary. Use the printed held-out results to check whether the update helped. Part 18 requires an NVIDIA GPU for training. Run **python lesson.py --dry-run** to preview it on CPU.
