import argparse
import tiktoken
from .checkpoint import load_checkpoint
from .config import DEFAULT_CONFIG
from .generation import generate_and_print_sample
from .model import GPT2


def main():
    parser = argparse.ArgumentParser(description="Generate text from a trained GPT2 checkpoint")
    parser.add_argument("--checkpoint", default="gpt2_clone.pt",
                         help="Path to a .pt checkpoint (see the Hugging Face link in README.md)")
    parser.add_argument("--prompt", default="Once upon a time,")
    parser.add_argument("--max-new-tokens", type=int, default=50)
    parser.add_argument("--temperature", type=float, default=0.7)
    parser.add_argument("--top-k", type=int, default=3)
    args = parser.parse_args()

    # config's architecture fields must match what the checkpoint was trained with
    config = dict(DEFAULT_CONFIG)
    tokenizer = tiktoken.get_encoding("gpt2")

    model = GPT2(config)
    model.to(config["device"])

    # optimizer=None since we're just running inference instead of resuming training
    load_checkpoint(args.checkpoint, model, optimizer=None, device=config["device"])
    model.eval()

    generate_and_print_sample(
        model, tokenizer, config["device"], args.prompt,
        max_new_tokens=args.max_new_tokens, temperature=args.temperature, top_k=args.top_k,
    )


if __name__ == "__main__":
    main()
