import argparse
import os
import torch
import numpy as np
import matplotlib.pyplot as plt
import pandas as pd
from torch.utils.data import DataLoader, Dataset, random_split
from tqdm import tqdm
from huggingface_hub import hf_hub_download

import config as cfg
from model import NeuralMidiSearchTransformer

# --- CONFIGURATION ---
MODEL_FILENAME = os.path.basename(cfg.SAVE_FILE)
TRAIN_CACHE_FILENAME = os.path.basename(cfg.CACHE_FILE)
TEST_CACHE_FILENAME = "test_midicaps_tokenized.pt"
EVAL_BATCH_SIZE = 128

# --- PLOTTING FUNCTION ---
def plot_training_loss(
    loss_history,
    val_loss_history=None,
    epoch_train_losses=None,
    val_metrics_history=None,
    save_path=None,
    show=True,
):
    """Generates and displays (or saves) the training/validation loss and metrics curves."""
    if not loss_history and not val_loss_history:
        print("No loss history found to plot.")
        return

    has_metrics = bool(val_metrics_history)
    nrows = 2 if has_metrics else 1
    fig, axes = plt.subplots(nrows, 1, figsize=(10, 5 * nrows), dpi=120)
    ax_loss = axes[0] if has_metrics else axes

    if loss_history:
        df = pd.Series(loss_history)
        ax_loss.plot(df, label="Train Batch Loss", alpha=0.25, color="lightblue")
        if len(df) > 50:
            window = max(5, int(len(df) / 50))
            moving_avg = df.rolling(window=window).mean()
            ax_loss.plot(moving_avg, label=f"Train Trend (Avg {window} steps)", color="blue", linewidth=2)

    num_epochs = len(val_loss_history or epoch_train_losses or [])
    if num_epochs > 0:
        if loss_history:
            steps_per_epoch = max(1, len(loss_history) // num_epochs)
            epoch_x = [(i + 1) * steps_per_epoch for i in range(num_epochs)]
            ax_loss.set_xlabel("Training Steps (Batches)")
        else:
            epoch_x = list(range(1, num_epochs + 1))
            ax_loss.set_xlabel("Epoch")

        if epoch_train_losses:
            ax_loss.plot(
                epoch_x[:len(epoch_train_losses)],
                epoch_train_losses,
                "s--",
                label="Train Epoch Avg Loss",
                color="navy",
                linewidth=1.8,
            )
        if val_loss_history:
            ax_loss.plot(
                epoch_x[:len(val_loss_history)],
                val_loss_history,
                "o-",
                label="Validation Loss",
                color="darkorange",
                linewidth=2.2,
            )
    else:
        ax_loss.set_xlabel("Training Steps (Batches)")

    ax_loss.set_ylabel("Contrastive Loss")
    ax_loss.set_title("Training & Validation Loss Curve")
    ax_loss.legend()
    ax_loss.grid(True, linestyle="--", alpha=0.7)

    if has_metrics:
        ax_met = axes[1]
        epochs = list(range(1, len(val_metrics_history) + 1))
        ax_met.plot(epochs, [m["r1"] for m in val_metrics_history], "o-", label="Val R@1 (%)")
        ax_met.plot(epochs, [m["r5"] for m in val_metrics_history], "s-", label="Val R@5 (%)")
        ax_met.plot(epochs, [m["r10"] for m in val_metrics_history], "^-", label="Val R@10 (%)")
        ax_met.plot(epochs, [m["mrr"] * 100 for m in val_metrics_history], "d--", label="Val MRR (x100)")
        ax_met.set_xlabel("Epoch")
        ax_met.set_ylabel("Score (%)")
        ax_met.set_title("Validation Retrieval Metrics")
        ax_met.legend()
        ax_met.grid(True, linestyle="--", alpha=0.7)

    plt.tight_layout()

    if save_path:
        os.makedirs(os.path.dirname(save_path) or ".", exist_ok=True)
        fig.savefig(save_path, bbox_inches="tight")
        print(f"Saved loss curve to {save_path}")

    if show and not save_path:
        plt.show()
    plt.close(fig)

# --- DATASET CLASS ---
class CachedDataset(Dataset):
    def __init__(self, cache_path):
        print(f"Loading data from: {cache_path}")
        self.data = torch.load(cache_path, map_location="cpu", weights_only=False)

    def __len__(self):
        return len(self.data)

    def __getitem__(self, idx):
        item = self.data[idx]
        m_ids = item.get("m", item.get("midi_ids"))
        i_ids = item.get("i", item.get("input_ids"))
        a_mask = item.get("a", item.get("attention_mask"))
        return {
            "midi_ids": m_ids.long() if isinstance(m_ids, torch.Tensor) else torch.tensor(m_ids, dtype=torch.long),
            "input_ids": i_ids.long() if isinstance(i_ids, torch.Tensor) else torch.tensor(i_ids, dtype=torch.long),
            "attention_mask": a_mask.long() if isinstance(a_mask, torch.Tensor) else torch.tensor(a_mask, dtype=torch.long),
        }

def compute_ranks_chunked(text_tensor, midi_tensor, chunk_size=512):
    """Computes retrieval ranks in memory-bounded chunks."""
    n = text_tensor.shape[0]
    ranks = []
    midi_t = midi_tensor.T

    for start in range(0, n, chunk_size):
        end = min(start + chunk_size, n)
        sim_chunk = text_tensor[start:end] @ midi_t
        target_scores = sim_chunk[torch.arange(end - start), torch.arange(start, end)]
        chunk_ranks = (sim_chunk > target_scores.unsqueeze(1)).sum(dim=1) + 1
        ranks.append(chunk_ranks.numpy())

    return np.concatenate(ranks)

def resolve_checkpoint(checkpoint_path=None):
    """Finds a checkpoint locally (best -> latest) or downloads it from Hugging Face."""
    if checkpoint_path:
        if os.path.exists(checkpoint_path):
            print(f"1. Using specified checkpoint: {checkpoint_path}")
            return checkpoint_path
        raise FileNotFoundError(f"Checkpoint not found: {checkpoint_path}")

    for candidate in (cfg.BEST_SAVE_FILE, cfg.SAVE_FILE):
        if os.path.exists(candidate):
            print(f"1. Using local checkpoint: {candidate}")
            return candidate

    print(f"1. Downloading Model from {cfg.HF_REPO_ID}...")
    return hf_hub_download(repo_id=cfg.HF_REPO_ID, filename=MODEL_FILENAME)

def evaluate(split="test", checkpoint_path=None, save_plot=None, no_plot=False):
    print(f"STARTING EVALUATION (SPLIT: {split.upper()})")

    # 1. LOAD MODEL CHECKPOINT
    try:
        model_path = resolve_checkpoint(checkpoint_path)
    except Exception as e:
        print(f"Error loading model checkpoint: {e}")
        return

    # 2. LOAD DATASET
    cache_filename = TEST_CACHE_FILENAME if split == "test" else TRAIN_CACHE_FILENAME
    try:
        if split == "val" and os.path.exists(cfg.CACHE_FILE):
            cache_path = cfg.CACHE_FILE
            print(f"2. Using local cached dataset: {cache_path}")
        else:
            print(f"2. Downloading {split} dataset ({cache_filename})...")
            cache_path = hf_hub_download(repo_id=cfg.HF_REPO_ID, filename=cache_filename)
    except Exception as e:
        print(f"Error downloading dataset from HF: {e}")
        return

    print("Initializing Neural Network...")
    checkpoint = torch.load(model_path, map_location=cfg.DEVICE, weights_only=False)

    if not no_plot:
        if "loss_history" in checkpoint or "val_loss_history" in checkpoint:
            print("\nGenerating Training & Validation Loss Curve...")
            plot_training_loss(
                checkpoint.get("loss_history", []),
                val_loss_history=checkpoint.get("val_loss_history"),
                epoch_train_losses=checkpoint.get("epoch_train_losses"),
                val_metrics_history=checkpoint.get("val_metrics_history"),
                save_path=save_plot,
                show=(save_plot is None),
            )
        else:
            print("\nWarning: 'loss_history' not found in checkpoint. Skipping plot.")

    model = NeuralMidiSearchTransformer(checkpoint["vocab_size"]).to(cfg.DEVICE)
    model.load_state_dict(checkpoint["model_state"])
    model.eval()

    ds = CachedDataset(cache_path)
    if split == "val":
        val_size = max(1, int(len(ds) * cfg.VAL_SPLIT))
        train_size = len(ds) - val_size
        generator = torch.Generator().manual_seed(cfg.SEED)
        _, ds = random_split(ds, [train_size, val_size], generator=generator)
        print(f"Extracted deterministic validation split: {len(ds)} examples (seed={cfg.SEED})")

    loader = DataLoader(ds, batch_size=EVAL_BATCH_SIZE, shuffle=False)

    # 3. COMPUTE EMBEDDINGS
    print(f"Evaluating on {len(ds)} examples...")
    text_embs, midi_embs = [], []

    with torch.no_grad():
        for batch in tqdm(loader, desc="Generating Embeddings"):
            i_ids = batch["input_ids"].to(cfg.DEVICE)
            mask = batch["attention_mask"].to(cfg.DEVICE)
            m_ids = batch["midi_ids"].to(cfg.DEVICE)

            text_embs.append(model.encode_text(i_ids, mask).cpu())
            midi_embs.append(model.encode_midi(m_ids).cpu())

    text_tensor = torch.cat(text_embs).float()
    midi_tensor = torch.cat(midi_embs).float()

    # 4. CALCULATE METRICS
    print("Calculating Ranking...")
    ranks = compute_ranks_chunked(text_tensor, midi_tensor)
    mrr = float(np.mean(1.0 / ranks))

    print("\n" + "=" * 40)
    print(f"EVALUATION RESULTS ({split.upper()})")
    print("=" * 40)
    print(f"R@1:  {np.mean(ranks <= 1) * 100:.2f}%")
    print(f"R@5:  {np.mean(ranks <= 5) * 100:.2f}%")
    print(f"R@10: {np.mean(ranks <= 10) * 100:.2f}%")
    print(f"MRR:  {mrr:.4f}")
    print("=" * 40)

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Evaluate MIDI Retrieval model on test or validation split.")
    parser.add_argument("--split", choices=["test", "val"], default="test", help="Dataset split to evaluate.")
    parser.add_argument("--checkpoint", type=str, default=None, help="Optional path to a local checkpoint file.")
    parser.add_argument("--save-plot", type=str, default=None, help="Optional path to save the loss plot instead of showing it.")
    parser.add_argument("--no-plot", action="store_true", help="Skip plotting the loss curve.")
    args = parser.parse_args()

    evaluate(split=args.split, checkpoint_path=args.checkpoint, save_plot=args.save_plot, no_plot=args.no_plot)
