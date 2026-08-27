import torch


def generate_text_sample(model, idx, max_new_tokens, context_length, temperature=0, top_k=3, eos_id=50256):

    # temperature < epsilon special case
    epsilon = 1e-8
    if temperature < epsilon:
      top_k = 1

    for _ in range(max_new_tokens):
        latest_context_window = idx[:, -context_length:]
        with torch.no_grad():
            logits = model(latest_context_window)

        last_token_logits = logits[:, -1, :]

        # Apply torch.topk to get top logits and indices
        top_logits, top_indices = torch.topk(last_token_logits, k=top_k)
        min_val_in_topk = top_logits[:, [-1]]

        # For each token, mask out logits below the top k
        # condition is bool tensor, where True elements are masked
        new_logits = torch.where(
            condition=last_token_logits < min_val_in_topk,
            input=torch.tensor(float('-inf'), device=logits.device),
            other=last_token_logits
        )

        if temperature > epsilon:
            new_logits = new_logits / temperature

        # Take softmax and sample using torch.multinomial with num_samples=1
        top_probs = torch.softmax(new_logits, dim=-1)
        idx_next = torch.multinomial(top_probs, num_samples=1)

        # Stopping if we hit end of sequence token:
        if idx_next == eos_id:
            break

        # Concatenating the new token to our existing text:
        idx = torch.cat((idx, idx_next), dim=1)
    return idx


def text_to_token_ids(text, tokenizer):
    encoded = tokenizer.encode(text)
    return torch.tensor(encoded).unsqueeze(0) # unsqueeze adds batch dimension 1


def generate_and_print_sample(model, tokenizer, device, start_context, max_new_tokens=50, temperature=0, top_k=3, eos_id=50256):
    model.eval()
    context_size = model.blocks[0].attn.context_length

    encoded = text_to_token_ids(start_context, tokenizer).to(device)

    with torch.no_grad():
        token_ids = generate_text_sample(model, encoded, max_new_tokens, context_size, temperature, top_k, eos_id)

    decoded = tokenizer.decode(token_ids[0].squeeze(0).tolist())
    print(decoded.replace("\n", " "))
    model.train()
