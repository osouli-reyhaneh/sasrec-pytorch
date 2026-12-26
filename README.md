# Self-Attentive Sequential Recommendation (SASRec) in PyTorch

A clean, modular educational implementation of **SASRec** (Self-Attentive Sequential Recommendation) in PyTorch, evaluated on the **MovieLens 100K** dataset.

Developed as part of foundational research in Sequential Recommender Systems and Agentic RecSys architectures.

---

## Architecture Overview

SASRec models user dynamic interests using a Transformer-based Self-Attention mechanism:

- **Item & Positional Embedding:** Injects sequential order information into item representations.
- **Self-Attention Layers:** Captures long-term and short-term dependencies adaptively.
- **Causal Masking:** Prevents information leakage from future interactions during training.
- **Prediction Layer:** Computes relevance scores over the full catalog via dot-product matching.

---

## Project Structure

\\\	ext
sasrec_project/
??? data/
?   ??? ml-100k/
?       ??? u.data
??? model.py
??? train.py
??? requirements.txt
??? .gitignore
??? README.md
\\\

---

## Experimental Setup & Results

- **Dataset:** MovieLens 100K (1,682 items, chronologically ordered)
- **Protocol:** Educational leave-one-out split per user, evaluated over the full item catalog (1,682 items)
- **Training Setup:** 10 epochs on CPU

| Metric | Best Observed Score | Epoch |
| :--- | :--- | :--- |
| **Hit@10** | **0.0191** | Epoch 6 & 10 |
| **NDCG@10** | **0.0099** | Epoch 6 |
| **Final Loss** | **11.8316** | Epoch 10 |

---

## Quickstart

### 1. Environment Setup

\\\powershell
python -m venv venv
.\venv\Scripts\activate
pip install -r requirements.txt
\\\

### 2. Training & Evaluation

\\\powershell
python train.py
\\\

---

## References

- Kang, W. C., & McAuley, J. (2018). *Self-Attentive Sequential Recommendation*. In IEEE International Conference on Data Mining (ICDM), pp. 197-206. https://doi.org/10.1109/ICDM.2018.00035

---

## Author

**Reyhaneh Osouli**  
PhD Student in Software Engineering  
GitHub: https://github.com/osouli-reyhaneh
