# Self-Attentive Sequential Recommendation (SASRec) in PyTorch

A clean, modular educational implementation of SASRec (Self-Attentive Sequential Recommendation) in PyTorch, evaluated on the MovieLens 100K benchmark dataset.

Developed as part of foundational research in Sequential Recommender Systems and next-generation Agentic RecSys architectures.

---

## Architecture Overview

SASRec models dynamic user preferences over interaction sequences using a Transformer-based Self-Attention mechanism:

- Item and positional embeddings encode item identity and sequence order.
- Multi-head self-attention captures patterns in a user's interaction history.
- Causal masking prevents the model from using future interactions when predicting the next item.
- Full-catalog scoring ranks candidate items using dot-product similarity.

---

## Project Structure

sasrec_project/
├── data/
│   └── ml-100k/
│       └── u.data
├── model.py
├── train.py
├── requirements.txt
├── .gitignore
└── README.md

---

## Experimental Setup and Results

- Dataset: MovieLens 100K (1,682 items)
- Evaluation: Leave-one-out per user, with ranking over the full item catalog
- Device: CPU
- Training: 10 epochs

Metric | Best observed score | Epoch
Hit@10 | 0.0191 | Epoch 6 and 10
NDCG@10 | 0.0099 | Epoch 6
Final loss | 11.8316 | Epoch 10

---

## Quickstart

### Environment setup

python -m venv venv
.\venv\Scripts\activate
pip install -r requirements.txt

### Training and evaluation

python train.py

---

## Reference

Kang, W. C., & McAuley, J. (2018). Self-Attentive Sequential Recommendation. IEEE International Conference on Data Mining (ICDM), 197–206.
https://doi.org/10.1109/ICDM.2018.00035

---

## Author

Reyhaneh Osouli
PhD Student in Software Engineering
GitHub: https://github.com/osouli-reyhaneh
