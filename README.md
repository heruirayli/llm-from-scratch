# LLM From Scratch

A reimplementation of GPT-2 in PyTorch including model architecture, autoregressive text generation, and a full training pipeline (checkpointing, resume, LoRA fine-tuning).

Parts of this project were adapted from [Build a Large Language Model (From Scratch)](https://www.manning.com/books/build-a-large-language-model-from-scratch) by Sebastian Raschka.

## What's inside

- **Model**: multi-head attention, feed-forward network, layer normalization, transformer block, and the full `GPT2` module
- **Text generation**: autoregressive sampling with temperature and top-k
- **Training pipeline**: custom `Dataset`/`DataLoader`, train/val loss and accuracy evaluation, checkpointing, resume-from-checkpoint
- **LoRA**: low-rank adapters for parameter-efficient fine-tuning of the attention (and optionally feed-forward) projections

## Repo structure

| Path | Description |
|---|---|
| [gpt2_from_scratch.ipynb](gpt2_from_scratch.ipynb) | Narrated walkthrough — model, training, generation, and LoRA with explanations |
| [gpt2/](gpt2/) | The same code as a plain Python package (`model.py`, `data.py`, `train.py`, `generate_cli.py`, ...), runnable from the command line |
| `cosmopedia_2m.txt` | Training corpus |
| `gpt2_clone.pt` | Trained checkpoint (gitignored — download from [Hugging Face](https://huggingface.co/heruirayli/gpt2-clone)) |
| `training_curves/` | Saved loss/accuracy curves (JSON) and plots from training runs |

## Setup

```bash
pip install -r requirements.txt
```

Then either open [gpt2_from_scratch.ipynb](gpt2_from_scratch.ipynb) in Jupyter, VS Code, or Google Colab, or use the [gpt2/](gpt2/) package from the command line (see Usage below).

## Model config

Default architecture (GPT-2-small-shaped), set in `config_format` in the first cell of the notebook:

| Param | Value |
|---|---|
| `vocab_size` | 50257 |
| `context_length` | 256 |
| `n_embd` | 768 |
| `n_heads` | 12 |
| `n_layers` | 12 |
| `dropout_rate` | 0.1 |

### Pretrained checkpoint (`gpt2_clone.pt`)

Stats for the checkpoint hosted on [Hugging Face](https://huggingface.co/heruirayli/gpt2-clone):

| Stat | Value |
|---|---|
| Parameters | ~163M |
| File size | ~1.9 GB (includes optimizer state) |
| Trained on | `cosmopedia_2m.txt` (80/20 train/val split) |
| Epochs | 10 (global step 1189, 119 steps/epoch) |
| Tokens seen | ~3.05M |
| Final train loss / accuracy | 0.090 / 98.8% |
| Final val loss / accuracy | 7.70 / 14.8% |

## Usage

Everything below works either as notebook cells or as `gpt2` package CLIs.

**Load the pretrained checkpoint and generate text:**

Download the trained checkpoint from [huggingface.co/heruirayli/gpt2-clone](https://huggingface.co/heruirayli/gpt2-clone) and place it in the repo root as `gpt2_clone.pt`, then:

```bash
python -m gpt2.generate_cli --checkpoint gpt2_clone.pt --prompt "Once upon a time,"
```

or, in the notebook / a Python shell:

```python
load_path = "gpt2_clone.pt"
loaded_model = GPT2(config_format)
loaded_model.to(config_format["device"])
load_checkpoint(load_path, loaded_model, optimizer=None, device=config_format["device"])
loaded_model.eval()

generate_and_print_sample(loaded_model, tokenizer, config_format["device"], "Once upon a time,")
```

**Train from scratch or resume:**

```bash
python -m gpt2.train --data cosmopedia_2m.txt --epochs 10
python -m gpt2.train --resume checkpoints/ckpt_epoch_000009.pt   # resume from a checkpoint
```

or in the notebook, run the training cells in order: dataset split, dataloaders, then `training_loop(...)`. Checkpoints are saved every `ckpt_every` epochs to `ckpt_dir`; set `config_format["resume"] = True` and `resume_path` to continue from a saved checkpoint.

**Plot saved training curves:**

```bash
python -m gpt2.plot   # plots the most recent training_curves/loss_curve_*.json
```

## Results

Loss/accuracy curves from training runs are saved under [training_curves/](training_curves/) as JSON (`train_losses`, `val_losses`, `train_accuracies`, `val_accuracies`, `tokens_seen`) and rendered plots.

![Training loss curve](training_curves/losscurve.png)

Train accuracy climbs to 98.8% while val accuracy stays at 14.8%, showing a clear overfitting signature. This is expected from the run's small dataset and fixed 10-epoch schedule without early stopping or regularization tuning. The gap can be closed by training on a larger corpus, adding early stopping on val loss, and tuning dropout.

## Credit

Adapted from [Build a Large Language Model (From Scratch)](https://www.manning.com/books/build-a-large-language-model-from-scratch) by Sebastian Raschka.
