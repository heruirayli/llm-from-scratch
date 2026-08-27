import torch

DEFAULT_CONFIG = {
    # model
    "vocab_size": 50257,
    "context_length": 256,
    "n_embd": 768,
    "n_heads": 12,
    "n_layers": 12,
    "dropout_rate": 0.1,
    "qkv_bias": False,

    # checkpointing
    "ckpt_dir": "checkpoints",
    "ckpt_every": 1,
    "resume": False,
    "resume_path": None,

    # generation
    "temperature": 1.0,
    "top_k": 3,

    # LoRA
    "use_lora": False,
    "lora_r": 8,
    "lora_alpha": 16,
    "lora_dropout": 0.0,

    # choose which linear layers to wrap
    "lora_targets": ["attn"],  # could be ["attn", "ff"]

    "device": "cuda" if torch.cuda.is_available() else "cpu",
}
