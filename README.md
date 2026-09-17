# miDGD

**miDGD** is a deep generative model that jointly learns latent representations of mRNA and miRNA expression from bulk RNA-seq data. It uses a shared decoder with modality-specific Negative Binomial output heads and a Gaussian Mixture Model (GMM) prior over the latent space, enabling cross-modal prediction: given mRNA expression of a new sample, the model infers its latent code and predicts miRNA expression.

A `CovariateDGD` variant additionally models batch effects (e.g. cohort/source) as a supervised GMM representation concatenated with the biological one, so the model generalizes across cohorts. The plain and covariate pipelines are independent — see below.

---

## Installation

```bash
conda create -n midgd python=3.10
conda activate midgd
pip install -r requirement.txt
```

---

## Repository structure

```
miDGD/
├── base/               # data, dgd (DGD/CovariateDGD), engine, model, plotting, utils
├── scripts/            # prepare_covar_data.py, train_covar.slurm
├── data/               # per-cohort raw data + data/harmonized/ (generated)
├── models/             # saved checkpoints (created at runtime)
├── setup_train.ipynb / setup_predict.ipynb              # plain DGD
└── setup_train_covar.ipynb / setup_predict_covar.ipynb  # CovariateDGD (batch correction)
```

---

## Plain model

1. `setup_train.ipynb` — trains a `DGD` on TCGA data, saves `models/midgd_minimal.pt`.
2. `setup_predict.ipynb` — loads that checkpoint and predicts miRNA expression on held-out samples.

## Covariate model (batch correction)

Trains on TCGA+GTEx+PSCSR combined, holds R2 and human_smartseq out entirely as unseen-cohort test sets.

1. `python scripts/prepare_covar_data.py` — harmonizes the raw cohorts into `data/harmonized/` (add `--subsample-per-class N` for a fast local check).
2. `setup_train_covar.ipynb` — trains a `CovariateDGD`, saves `models/midgd_covar.pt`. For a cluster run, see `scripts/train_covar.slurm`.
3. `setup_predict_covar.ipynb` — evaluates on the unseen cohorts and demonstrates batch-corrected prediction.

---

## Citation

If you use this code, please cite the original miDGD paper.
