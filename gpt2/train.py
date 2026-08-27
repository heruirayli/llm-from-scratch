import argparse
import json
import os
import time

import tiktoken
import torch
import torch.nn as nn

from .checkpoint import load_checkpoint, save_checkpoint
from .config import DEFAULT_CONFIG
from .data import create_dataloader
from .generation import generate_and_print_sample
from .model import GPT2


def calculate_loss(dataloader, model, device="cpu", num_batches=None): # 1 epoch average loss
    if num_batches is None:
        num_batches = len(dataloader)
    else:
        num_batches = min(num_batches, len(dataloader))
    model.eval()
    total_loss = 0.0
    total_correct = 0
    total_tokens = 0
    for i, (input, target) in enumerate(dataloader):
        if i >= num_batches:
            break

        input = input.to(device)
        target = target.to(device)
        logits = model(input)

        # cross_entropy takes in 2D tensor for logits and 1D tensor for targets
        loss = nn.functional.cross_entropy(logits.flatten(0, 1), target.flatten())

        total_loss += loss.item()

        # next-token prediction accuracy: fraction of positions where the top logit matches the target
        predictions = logits.argmax(dim=-1)
        total_correct += (predictions == target).sum().item()
        total_tokens += target.numel()

    return total_loss / num_batches, total_correct / total_tokens


def evaluate_model(model, train_loader, val_loader, device, eval_iter):
    model.eval()
    with torch.no_grad():
        train_loss, train_acc = calculate_loss(train_loader, model, device, eval_iter)
        val_loss, val_acc = calculate_loss(val_loader, model, device, eval_iter)
    model.train()
    return train_loss, val_loss, train_acc, val_acc


def training_loop(model, train_dataloader, val_dataloader,
                  optimizer, device, num_epochs,
                  eval_freq, eval_iter, start_context, tokenizer, config,
                  ckpt_dir="checkpoints", ckpt_every=1, resume_path=None):
    train_losses = []
    val_losses = []
    train_accuracies = []
    val_accuracies = []
    track_tokens_seen = []
    tokens_seen = 0
    global_step = -1
    start_epoch = 0

    # load a checkpoint
    if resume_path is not None:
        ckpt = load_checkpoint(resume_path, model, optimizer, device=device)
        global_step = ckpt.get("global_step", global_step)
        start_epoch = ckpt.get("epoch", 0) + 1
        print(f"Resumed from {resume_path} (epoch={start_epoch})")

    for epoch in range(start_epoch, num_epochs):
        model.train() # Puts the model in training mode
        for input_batch, target_batch in train_dataloader:
            optimizer.zero_grad()

            input_batch = input_batch.to(device)
            target_batch = target_batch.to(device)

            logits = model(input_batch)
            loss = nn.functional.cross_entropy(logits.flatten(0, 1), target_batch.flatten())
            loss.backward()
            optimizer.step()

            tokens_seen += input_batch.numel() # number of elements
            global_step += 1 # number of batches trained
            if global_step % eval_freq == 0:
                train_loss, val_loss, train_acc, val_acc = evaluate_model(model, train_dataloader, val_dataloader, device, eval_iter)
                val_losses.append(val_loss)
                train_losses.append(train_loss)
                train_accuracies.append(train_acc)
                val_accuracies.append(val_acc)
                track_tokens_seen.append(tokens_seen)
                print(f"Epoch {epoch} (Step {global_step:06d}): "
                      f"Train loss {train_loss:.3f}, "
                      f"Val loss {val_loss:.3f}, "
                      f"Train acc {train_acc:.3f}, "
                      f"Val acc {val_acc:.3f}")

        # Saving checkpoint based on epoch instead this time:
        if ckpt_every and epoch % ckpt_every == 0 and global_step > 0:
            ckpt_path = os.path.join(ckpt_dir, f"ckpt_epoch_{epoch:06d}.pt")
            save_checkpoint(ckpt_path, model, optimizer, config, global_step, epoch)

        # Generate and print a sample for each epoch:
        generate_and_print_sample(model, tokenizer, device, start_context)
    return train_losses, val_losses, train_accuracies, val_accuracies, track_tokens_seen


def save_training_curves(train_losses, val_losses, train_accuracies, val_accuracies,
                          tokens_seen, steps_per_epoch, curves_dir="training_curves"):
    os.makedirs(curves_dir, exist_ok=True)

    # Timestamped filename so each training run gets its own file
    run_id = time.strftime("%Y%m%d_%H%M%S")
    curve_path = os.path.join(curves_dir, f"loss_curve_{run_id}.json")

    curve_data = {
        "train_losses": train_losses,
        "val_losses": val_losses,
        "train_accuracies": train_accuracies,
        "val_accuracies": val_accuracies,
        "tokens_seen": tokens_seen,
        "steps_per_epoch": steps_per_epoch,
    }

    with open(curve_path, "w") as f:
        json.dump(curve_data, f)

    print(f"Saved training curve data to {curve_path}")
    return curve_path


def main():
    parser = argparse.ArgumentParser(description="Train GPT2 from scratch")
    parser.add_argument("--data", default="cosmopedia_2m.txt", help="Path to training text file")
    parser.add_argument("--epochs", type=int, default=10)
    parser.add_argument("--batch-size", type=int, default=20)
    parser.add_argument("--lr", type=float, default=4e-4)
    parser.add_argument("--weight-decay", type=float, default=0.1)
    parser.add_argument("--train-ratio", type=float, default=0.8)
    parser.add_argument("--start-context", default="Once upon a time,")
    parser.add_argument("--resume", default=None, help="Path to a checkpoint to resume from")
    args = parser.parse_args()

    config = dict(DEFAULT_CONFIG)
    tokenizer = tiktoken.get_encoding("gpt2")

    with open(args.data, "r", encoding="utf-8") as file:
        text_data = file.read()

    split_idx = int(args.train_ratio * len(text_data))
    train_data = text_data[:split_idx]
    val_data = text_data[split_idx:]

    train_dataloader = create_dataloader(train_data, batch_size=args.batch_size,
                                context_length=config['context_length'] // 2,
                                stride=config['context_length'] // 2,
                                shuffle=True, drop_last=True, num_workers=0)

    val_dataloader = create_dataloader(val_data, batch_size=args.batch_size,
                              context_length=config['context_length'] // 2,
                              stride=config['context_length'] // 2,
                              shuffle=False, drop_last=False, num_workers=0)

    model = GPT2(config)
    model.to(config["device"])

    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)

    train_losses, val_losses, train_accuracies, val_accuracies, tokens_seen = training_loop(
        model, train_dataloader, val_dataloader, optimizer,
        config["device"], args.epochs,
        eval_freq=1, eval_iter=5, start_context=args.start_context, tokenizer=tokenizer,
        config=config, ckpt_dir=config["ckpt_dir"], ckpt_every=config["ckpt_every"],
        resume_path=args.resume,
    )

    save_training_curves(train_losses, val_losses, train_accuracies, val_accuracies,
                          tokens_seen, steps_per_epoch=len(train_dataloader))


if __name__ == "__main__":
    main()
