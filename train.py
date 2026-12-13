import argparse
import os
import tarfile
from pathlib import Path
import torch
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader, random_split
from transformers import AutoTokenizer, get_linear_schedule_with_warmup
from miditok import REMI, TokenizerConfig
from huggingface_hub import hf_hub_download
from datasets import load_dataset
from tqdm import tqdm
import numpy as np

import config as cfg
from evaluation import plot_training_loss
from model import NeuralMidiSearchTransformer

# --- DATASET CLASSES ---

class PreTokenizedDataset(Dataset):
    def __init__(self, data, max_seq_len=cfg.MAX_SEQ_LEN):
        self.data = data
        self.max_seq_len = max_seq_len

    def __len__(self):
        return len(self.data)

    def __getitem__(self, idx):
        item = self.data[idx]

        # Handle short keys from compressed dataset
        m_ids = item.get("m", item.get("midi_ids", [0]))
        i_ids = item.get("i", item.get("input_ids", [0]))
        a_mask = item.get("a", item.get("attention_mask", [0]))

        if not isinstance(m_ids, torch.Tensor):
            m_ids = torch.tensor(m_ids, dtype=torch.long)
        else:
            m_ids = m_ids.long()

        if m_ids.numel() < self.max_seq_len:
            pad = torch.zeros(self.max_seq_len - m_ids.numel(), dtype=torch.long)
            m_ids = torch.cat([m_ids, pad], dim=0)
        elif m_ids.numel() > self.max_seq_len:
            m_ids = m_ids[:self.max_seq_len]

        if not isinstance(i_ids, torch.Tensor):
            i_ids = torch.tensor(i_ids, dtype=torch.long)
        else:
            i_ids = i_ids.long()

        if not isinstance(a_mask, torch.Tensor):
            a_mask = torch.tensor(a_mask, dtype=torch.long)
        else:
            a_mask = a_mask.long()

        return {
            "midi_ids": m_ids,
            "input_ids": i_ids,
            "attention_mask": a_mask,
            "path": item.get("path", "unknown")
        }

class MidiCapsDataset(Dataset):
    def __init__(self, examples, midi_tok, text_tok):
        self.examples = examples
        self.midi_tok = midi_tok
        self.text_tok = text_tok

    def __len__(self):
        return len(self.examples)

    def __getitem__(self, idx):
        ex = self.examples[idx]
        try:
            tokens = self.midi_tok(ex["path"])
            ids = tokens.ids if hasattr(tokens, "ids") else tokens[0].ids
        except Exception:
            ids = [0]

        if len(ids) < cfg.MAX_SEQ_LEN:
            ids = ids + [0] * (cfg.MAX_SEQ_LEN - len(ids))
        else:
            ids = ids[:cfg.MAX_SEQ_LEN]

        midi_ids = torch.tensor(ids, dtype=torch.long)
        txt = self.text_tok(ex["caption"], padding="max_length", truncation=True, max_length=64, return_tensors="pt")

        return {
            "midi_ids": midi_ids,
            "input_ids": txt["input_ids"].squeeze(0),
            "attention_mask": txt["attention_mask"].squeeze(0),
            "path": ex["path"]
        }

def compute_retrieval_metrics(text_tensor, midi_tensor, chunk_size=512):
    """Computes R@1, R@5, R@10, and MRR in memory-bounded chunks."""
    n = text_tensor.shape[0]
    ranks = []
    midi_t = midi_tensor.T

    for start in range(0, n, chunk_size):
        end = min(start + chunk_size, n)
        sim_chunk = text_tensor[start:end] @ midi_t
        target_scores = sim_chunk[torch.arange(end - start), torch.arange(start, end)]
        chunk_ranks = (sim_chunk > target_scores.unsqueeze(1)).sum(dim=1) + 1
        ranks.append(chunk_ranks.numpy())

    ranks = np.concatenate(ranks)
    return {
        "r1": float(np.mean(ranks <= 1) * 100),
        "r5": float(np.mean(ranks <= 5) * 100),
        "r10": float(np.mean(ranks <= 10) * 100),
        "mrr": float(np.mean(1.0 / ranks)),
    }

def compute_contrastive_loss(t_emb, m_emb, temperature):
    """Symmetric InfoNCE loss with clamped temperature for numerical stability."""
    temp = torch.clamp(temperature, min=0.01, max=1.0)
    logits = (t_emb @ m_emb.T) / temp
    labels = torch.arange(logits.shape[0], device=logits.device)
    return (F.cross_entropy(logits, labels) + F.cross_entropy(logits.T, labels)) / 2.0

def validate(model, val_loader, device):
    """Evaluates contrastive loss and retrieval metrics on the validation set."""
    model.eval()
    total_loss = 0.0
    text_embs, midi_embs = [], []

    with torch.no_grad():
        for batch in tqdm(val_loader, desc="Validation", leave=False):
            i_ids = batch["input_ids"].to(device)
            mask = batch["attention_mask"].to(device)
            m_ids = batch["midi_ids"].to(device)

            t_emb, m_emb = model(i_ids, mask, m_ids)
            loss = compute_contrastive_loss(t_emb, m_emb, model.temperature)

            total_loss += loss.item()
            text_embs.append(t_emb.cpu())
            midi_embs.append(m_emb.cpu())

    avg_loss = total_loss / max(len(val_loader), 1)
    text_tensor = torch.cat(text_embs).float()
    midi_tensor = torch.cat(midi_embs).float()
    metrics = compute_retrieval_metrics(text_tensor, midi_tensor)
    metrics["loss"] = avg_loss
    return metrics

def load_training_dataset(midi_tok):
    """Loads pre-tokenized dataset from local cache / HF, falling back to raw MIDI files."""
    if os.path.exists(cfg.CACHE_FILE):
        print(f"Found local pre-tokenized data at: {cfg.CACHE_FILE}")
        preloaded_data = torch.load(cfg.CACHE_FILE, map_location="cpu", weights_only=False)
        dataset = PreTokenizedDataset(preloaded_data)
        print(f"Loaded {len(dataset)} examples directly.")
        return dataset

    print("Checking for pre-tokenized dataset on Hugging Face...")
    try:
        file_path = hf_hub_download(
            repo_id=cfg.HF_REPO_ID,
            filename=os.path.basename(cfg.CACHE_FILE),
            repo_type="model"
        )
        print(f"Found pre-tokenized data at: {file_path}")
        preloaded_data = torch.load(file_path, map_location="cpu", weights_only=False)
        dataset = PreTokenizedDataset(preloaded_data)
        print(f"Loaded {len(dataset)} examples directly.")
        return dataset
    except Exception as e:
        print(f"Pre-tokenized download failed ({e}). Falling back to raw files.")

    print("Loading Metadata from HuggingFace...")
    ds = load_dataset("amaai-lab/MidiCaps", split="train")
    train_ds = ds.filter(lambda ex: not ex["test_set"])

    midi_root = Path(cfg.MIDI_DATA_DIR)
    if not midi_root.exists():
        print("Downloading MIDI archive...")
        path = hf_hub_download(repo_id="amaai-lab/MidiCaps", filename="midicaps.tar.gz", repo_type="dataset")
        with tarfile.open(path) as tar:
            tar.extractall(midi_root)

    examples = []
    for item in tqdm(train_ds, desc="Indexing files"):
        p = midi_root / item["location"]
        if p.exists():
            examples.append({"path": str(p), "caption": item["caption"]})

    text_tok = AutoTokenizer.from_pretrained(cfg.MODEL_NAME)
    return MidiCapsDataset(examples, midi_tok, text_tok)

def main(
    epochs=cfg.EPOCHS,
    batch_size=cfg.BATCH_SIZE,
    patience=cfg.EARLY_STOPPING_PATIENCE,
    fresh=False,
    resume_legacy=False,
):
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    torch.manual_seed(cfg.SEED)
    np.random.seed(cfg.SEED)

    # 1. Data Preparation
    midi_tok = REMI(TokenizerConfig(num_velocities=16, use_chords=True))
    dataset = load_training_dataset(midi_tok)

    # Deterministic Train / Validation Split
    val_size = max(1, int(len(dataset) * cfg.VAL_SPLIT))
    train_size = len(dataset) - val_size
    generator = torch.Generator().manual_seed(cfg.SEED)
    train_dataset, val_dataset = random_split(dataset, [train_size, val_size], generator=generator)
    print(f"Dataset split -> Train: {train_size}, Validation: {val_size} (seed={cfg.SEED})")

    pin_mem = cfg.DEVICE.type == "cuda"
    train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True, num_workers=0, pin_memory=pin_mem)
    val_loader = DataLoader(val_dataset, batch_size=batch_size, shuffle=False, num_workers=0, pin_memory=pin_mem)

    # 2. Model Initialization (V2)
    print(f"Initializing V2 Model (Transformer) on {cfg.DEVICE}...")
    model = NeuralMidiSearchTransformer(len(midi_tok)).to(cfg.DEVICE)
    optimizer = torch.optim.AdamW(model.parameters(), lr=cfg.LEARNING_RATE, weight_decay=0.01)

    # 3. Scheduler
    total_steps = len(train_loader) * epochs
    warmup_steps = int(0.1 * total_steps)
    scheduler = get_linear_schedule_with_warmup(optimizer, warmup_steps, total_steps)

    # 4. Resume Logic
    start_epoch = 0
    loss_history = []
    epoch_train_losses = []
    val_loss_history = []
    val_metrics_history = []
    best_val_loss = float("inf")
    best_val_mrr = 0.0
    epochs_without_improvement = 0
    already_early_stopped = False

    if not fresh and os.path.exists(cfg.SAVE_FILE):
        print(f"Found checkpoint: {cfg.SAVE_FILE}")
        try:
            checkpoint = torch.load(cfg.SAVE_FILE, map_location=cfg.DEVICE, weights_only=False)

            if "val_loss_history" not in checkpoint and not resume_legacy:
                print(
                    "Existing checkpoint was trained without a validation split. "
                    "Starting fresh to keep validation uncontaminated (pass --resume-legacy to override)."
                )
            elif checkpoint.get("loss_history") and checkpoint["loss_history"][-1] > 6.0:
                print("Detected collapsed model. Restarting.")
            else:
                model.load_state_dict(checkpoint["model_state"])
                if "optimizer_state" in checkpoint:
                    optimizer.load_state_dict(checkpoint["optimizer_state"])
                if "scheduler_state" in checkpoint:
                    scheduler.load_state_dict(checkpoint["scheduler_state"])
                start_epoch = checkpoint.get("epoch", 0) + 1
                loss_history = checkpoint.get("loss_history", [])
                epoch_train_losses = checkpoint.get("epoch_train_losses", [])
                val_loss_history = checkpoint.get("val_loss_history", [])
                val_metrics_history = checkpoint.get("val_metrics_history", [])
                best_val_loss = checkpoint.get("best_val_loss", float("inf"))
                best_val_mrr = checkpoint.get(
                    "best_val_mrr",
                    max((m["mrr"] for m in val_metrics_history), default=0.0),
                )
                epochs_without_improvement = checkpoint.get("epochs_without_improvement", 0)
                already_early_stopped = checkpoint.get("early_stopped", False)
                print(f"Resuming from Epoch {start_epoch + 1}...")
        except Exception as e:
            print(f"Error loading checkpoint: {e}. Starting fresh.")

    if already_early_stopped or start_epoch >= epochs:
        reason = "already stopped early" if already_early_stopped else f"already reached {start_epoch} epochs (target: {epochs})"
        print(f"Checkpoint {reason}. Nothing to train (pass --fresh to restart).")
        if loss_history or val_loss_history:
            plot_training_loss(
                loss_history,
                val_loss_history=val_loss_history,
                epoch_train_losses=epoch_train_losses,
                val_metrics_history=val_metrics_history,
                save_path=cfg.LOSS_PLOT_FILE,
                show=False,
            )
        return

    # 5. Training Loop
    print("Starting Training V2...")
    os.makedirs(cfg.PROJECT_PATH, exist_ok=True)

    for epoch in range(start_epoch, epochs):
        model.train()
        loop = tqdm(train_loader, desc=f"Epoch {epoch+1}/{epochs}")
        epoch_loss = 0.0

        for batch in loop:
            optimizer.zero_grad()
            i_ids = batch["input_ids"].to(cfg.DEVICE)
            mask = batch["attention_mask"].to(cfg.DEVICE)
            m_ids = batch["midi_ids"].to(cfg.DEVICE)

            t_emb, m_emb = model(i_ids, mask, m_ids)
            loss = compute_contrastive_loss(t_emb, m_emb, model.temperature)

            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)

            optimizer.step()
            scheduler.step()

            loss_history.append(loss.item())
            epoch_loss += loss.item()
            loop.set_postfix(loss=loss.item())

        avg_train_loss = epoch_loss / max(len(train_loader), 1)
        epoch_train_losses.append(avg_train_loss)

        # Validation Step
        val_metrics = validate(model, val_loader, cfg.DEVICE)
        val_loss = val_metrics["loss"]
        val_loss_history.append(val_loss)
        val_metrics_history.append(val_metrics)

        print(
            f"Epoch {epoch+1}/{epochs} | "
            f"Train Loss: {avg_train_loss:.4f} | "
            f"Val Loss: {val_loss:.4f} | "
            f"Val R@1: {val_metrics['r1']:.2f}% | "
            f"Val R@5: {val_metrics['r5']:.2f}% | "
            f"Val R@10: {val_metrics['r10']:.2f}% | "
            f"Val MRR: {val_metrics['mrr']:.4f}"
        )

        val_mrr = val_metrics["mrr"]
        if val_loss < best_val_loss:
            best_val_loss = val_loss

        is_best = val_mrr > (best_val_mrr + cfg.EARLY_STOPPING_MIN_DELTA)
        if is_best:
            best_val_mrr = val_mrr
            epochs_without_improvement = 0
        else:
            epochs_without_improvement += 1

        should_stop = patience > 0 and epochs_without_improvement >= patience

        checkpoint_data = {
            "epoch": epoch,
            "model_state": model.state_dict(),
            "optimizer_state": optimizer.state_dict(),
            "scheduler_state": scheduler.state_dict(),
            "vocab_size": len(midi_tok),
            "loss_history": loss_history,
            "epoch_train_losses": epoch_train_losses,
            "val_loss_history": val_loss_history,
            "val_metrics_history": val_metrics_history,
            "best_val_loss": best_val_loss,
            "best_val_mrr": best_val_mrr,
            "epochs_without_improvement": epochs_without_improvement,
            "early_stopped": should_stop,
            "config": "V2_Transformer",
        }

        torch.save(checkpoint_data, cfg.SAVE_FILE)
        print(f"Saved checkpoint to {cfg.SAVE_FILE}")

        if is_best:
            torch.save(checkpoint_data, cfg.BEST_SAVE_FILE)
            print(f"New best validation MRR ({best_val_mrr:.4f}) -> saved to {cfg.BEST_SAVE_FILE}")
        elif patience > 0:
            print(f"No validation MRR improvement ({epochs_without_improvement}/{patience} patience).")

        plot_training_loss(
            loss_history,
            val_loss_history=val_loss_history,
            epoch_train_losses=epoch_train_losses,
            val_metrics_history=val_metrics_history,
            save_path=cfg.LOSS_PLOT_FILE,
            show=False,
        )

        if should_stop:
            print(
                f"Early stopping triggered after epoch {epoch+1} "
                f"(no val MRR improvement >= {cfg.EARLY_STOPPING_MIN_DELTA} for {patience} epochs). "
                f"Best val MRR: {best_val_mrr:.4f}"
            )
            break

    print("Training Complete.")

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Train MIDI Retrieval V2 Transformer with validation.")
    parser.add_argument("--epochs", type=int, default=cfg.EPOCHS, help="Total training epochs.")
    parser.add_argument("--batch-size", type=int, default=cfg.BATCH_SIZE, help="Batch size.")
    parser.add_argument(
        "--patience",
        type=int,
        default=cfg.EARLY_STOPPING_PATIENCE,
        help="Early stopping patience in epochs (0 to disable).",
    )
    parser.add_argument("--fresh", action="store_true", help="Ignore existing checkpoints and train from scratch.")
    parser.add_argument("--resume-legacy", action="store_true", help="Allow resuming from an older checkpoint without validation history.")
    args = parser.parse_args()

    main(
        epochs=args.epochs,
        batch_size=args.batch_size,
        patience=args.patience,
        fresh=args.fresh,
        resume_legacy=args.resume_legacy,
    )
