import math

import torch.nn as nn


class LoRALinear(nn.Module):
    def __init__(self, linear, r, alpha, dropout=0.0, freeze_base=True):
        super().__init__()

        self.linear = linear
        self.r = int(r)
        self.alpha = float(alpha)
        self.scaling = self.alpha / self.r if self.r > 0 else 1.0
        self.lora_dropout = nn.Dropout(dropout) if dropout > 0 else nn.Identity()

        if freeze_base:
            for p in self.linear.parameters():
                p.requires_grad = False

        if self.r > 0:
            self.lora_A = nn.Linear(linear.in_features, r)
            self.lora_B = nn.Linear(r, linear.out_features)

            # Init per LoRA paper
            nn.init.kaiming_uniform_(self.lora_A.weight, a=math.sqrt(5))
            nn.init.zeros_(self.lora_B.weight)
        else:
            self.lora_A = None
            self.lora_B = None

    def forward(self, x):
        out = self.linear(x)
        if self.r > 0:
            # delta follows x -> lora_dropout -> lora_A -> lora_B
            delta = self.lora_B(self.lora_A(self.lora_dropout(x)))
            out = out + delta * self.scaling
        return out


def get_lora(linear: nn.Linear, config, tag):
    # tag is like "attn" or "ff"
    if not config.get("use_lora", False):
        return linear
    if tag not in config.get("lora_targets", ["attn"]):
        return linear

    r = int(config.get("lora_r", 0))
    if r <= 0:
        return linear

    return LoRALinear(linear, r, float(config.get("lora_alpha", r)),
        float(config.get("lora_dropout", 0.0)), freeze_base=True)
