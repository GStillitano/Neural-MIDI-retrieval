## Model V2: Transformer High-Capacity

This version represents the **advanced implementation** of our system, leveraging attention mechanisms to capture global musical structures and complex semantic nuances.

* **Text Encoder:** We upgrade to **`all-mpnet-base-v2`**, a powerful Transformer model that provides a deeper understanding of complex natural language descriptions.
* **MIDI Encoder:** We replace the recurrent layers with a custom **Transformer Encoder** (trained from scratch). Thanks to Multi-Head Self-Attention, this model can process the entire sequence in parallel, effectively capturing long-range dependencies and overall song structure.
* **Use Case:** Designed for maximum retrieval accuracy (Recall@K) and handling complex, descriptive queries.

### Training & Validation Curves

Trained with a deterministic 90/10 train/validation split (`136,393` train / `15,154` validation, `seed=42`) and early stopping (`patience=5`).

![Training & Validation Loss and Retrieval Metrics](loss_curve_v2.png)

### Evaluation Results

| Checkpoint | Split | R@1 | R@5 | R@10 | MRR |
| :--- | :--- | :---: | :---: | :---: | :---: |
| **Epoch 6** (min Val Loss: `1.5579`) | Validation (15,154) | 4.24% | 12.83% | 19.41% | 0.0929 |
| **Epoch 6** (min Val Loss: `1.5579`) | **Test (16,838)** | 4.09% | 12.89% | 19.18% | 0.0913 |
| **Epoch 11** (max Val MRR) | Validation (15,154) | **5.42%** | **16.04%** | **23.15%** | **0.1129** |
| **Epoch 11** (max Val MRR) | **Test (16,838)** | **4.94%** | **15.29%** | **22.41%** | **0.1072** |

> **Note:** While validation contrastive loss reached its minimum at Epoch 6 before rising due to sharper learnable-temperature logits, all retrieval ranking metrics (`R@1`, `R@5`, `R@10`, `MRR`) continued improving through Epoch 11 on both validation and unseen test sets. Consequently, `train.py` monitors **Validation MRR** for best-checkpoint selection and early stopping.
