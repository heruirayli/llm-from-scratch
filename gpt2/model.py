import torch
import torch.nn as nn

from .lora import get_lora


class MultiHeadAttention(nn.Module):
    def __init__(self, config):
        super().__init__()
        self.d_in = config["n_embd"]
        self.d_out = config["n_embd"]
        self.num_heads = config["n_heads"]
        self.d_head = self.d_out // self.num_heads
        self.context_length = config["context_length"]

        self.W_query = nn.Linear(self.d_in, self.d_out, bias=config["qkv_bias"])
        self.W_key = nn.Linear(self.d_in, self.d_out, bias=config["qkv_bias"])
        self.W_value = nn.Linear(self.d_in, self.d_out, bias=config["qkv_bias"])

        self.dropout = nn.Dropout(config["dropout_rate"])
        causal_mask = torch.tril(torch.ones(self.context_length, self.context_length))
        self.projection = nn.Linear(self.d_out, self.d_out)

        self.register_buffer("mask", causal_mask)

        if config["use_lora"]:
            self.W_query = get_lora(self.W_query, config, tag="attn")
            self.W_key = get_lora(self.W_key, config, tag="attn")
            self.W_value = get_lora(self.W_value, config, tag="attn")
            self.projection = get_lora(self.projection, config, tag="attn")

    def forward(self, x):
        B, N, D = x.shape
        Q = self.W_query(x)
        K = self.W_key(x)
        V = self.W_value(x)

        # reshape Q, K, V for multiple heads
        Q = Q.view(B, N, self.num_heads, self.d_head).transpose(1, 2)
        K = K.view(B, N, self.num_heads, self.d_head).transpose(1, 2)
        V = V.view(B, N, self.num_heads, self.d_head).transpose(1, 2)

        QKT = Q @ K.transpose(2, 3)
        masked_QKT = QKT.masked_fill(self.mask[:N, :N] == 0, float('-inf')) # [:N, :N] in case data < context length
        attention_probs = torch.softmax(masked_QKT / (self.d_head ** 0.5), dim=-1)
        attention_probs = self.dropout(attention_probs) # prevent overfitting

        context_vectors = attention_probs @ V
        context_vectors = context_vectors.transpose(1, 2).contiguous().view(B, N, self.d_out)

        return self.projection(context_vectors)


class FeedForward(torch.nn.Module):
    def __init__(self, config):
        super().__init__()
        self.linear1 = nn.Linear(config["n_embd"], 4 * config["n_embd"])
        self.linear2 = nn.Linear(4 * config["n_embd"], config["n_embd"])
        self.gelu = nn.GELU()

        if config["use_lora"]:
            self.linear1 = get_lora(self.linear1, config, tag="ff")
            self.linear2 = get_lora(self.linear2, config, tag="ff")

    def forward(self, x):
        # single forward pass: linear1 -> gelu -> linear2
        # we can also use nn.Sequential() but this is pretty small so its ok
        return self.linear2(self.gelu(self.linear1(x)))


class LayerNorm(torch.nn.Module):
    def __init__(self, config, eps=1e-8):
        super().__init__()
        # Initialize the module with gamma as 1s and beta as 0s
        self.gamma = nn.Parameter(torch.ones(config["n_embd"]))
        self.beta = nn.Parameter(torch.zeros(config["n_embd"]))
        self.eps = eps

    def forward(self, x):
        mean = x.mean(dim=-1, keepdim=True)
        std = x.std(dim=-1, keepdim=True)

        x = (x - mean) / (std + self.eps)

        return self.gamma * x + self.beta # weight and bias as trainable params


class TransformerBlock(torch.nn.Module):
    def __init__(self, config):
        super().__init__()
        self.ln1 = LayerNorm(config)
        self.attn = MultiHeadAttention(config)
        self.dropout = nn.Dropout(config["dropout_rate"])
        self.ff = FeedForward(config)
        self.ln2 = LayerNorm(config)

    def forward(self, x):
        # x -> Layer norm 1 -> attention -> dropout -> residual connection
        saved_x = x
        x = self.ln1(x)
        x = self.attn(x)
        x = self.dropout(x)
        x = x + saved_x

        # x -> Layer norm 2 -> feed forward -> dropout -> residual connection
        saved_x = x
        x = self.ln2(x)
        x = self.ff(x)
        x = self.dropout(x)
        x = x + saved_x

        return x


class GPT2(torch.nn.Module):
    def __init__(self, config):
        super().__init__()
        self.config = config
        self.token_embedding = nn.Embedding(config["vocab_size"], config["n_embd"])
        self.position_embedding = nn.Embedding(config["context_length"], config["n_embd"])
        self.dropout = nn.Dropout(config["dropout_rate"])
        self.blocks = nn.Sequential(*[TransformerBlock(config) for layer in range(config["n_layers"])])

        self.ln_f = LayerNorm(config)
        self.prediction_layer = nn.Linear(config["n_embd"], config["vocab_size"])

        self.register_buffer("pos_range", torch.arange(config["context_length"]))

    def forward(self, x):
        B, N = x.shape # B is batch size, N is context length
        token_embeddings = self.token_embedding(x)
        position_embeddings = self.position_embedding(self.pos_range[:N])
        x = token_embeddings + position_embeddings

        x = self.dropout(x)
        x = self.blocks(x)
        x = self.ln_f(x)
        x = self.prediction_layer(x)
        return x
