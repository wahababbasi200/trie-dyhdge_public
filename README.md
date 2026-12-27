# TriE-DyHDGE

Code for the MS thesis *TriE-DyHDGE: A Triple-Encoder Framework for Multi-View Fraud Detection in Financial
Transaction Networks* (Abdul Wahab, FAST-NUCES Islamabad, 2026).

The thesis measures what each view of an account adds to fraud detection:

- **S, semantic:** a small BERT trained from scratch on transactions written as tokens
- **T, temporal:** a bidirectional LSTM on the same latest 30 transactions, as numbers
- **G, structural:** a directed graph neural network on the payment network

Each encoder is trained separately and frozen. A new fusion head is then trained for each subset of views, so a
view's contribution is a paired difference in average precision (AP) over five seeds.

![Framework overview](figures/framework_overview.png)

## Main results

Test AP, mean over five seeds. "Best view" is the best single view, chosen on validation data. A difference
"adds" when its 95% interval is above zero.

| Dataset | S | T | ST − T | Best view | STG − best view |
|---|---:|---:|---|---|---|
| PaySim | 0.843 | 0.907 | +0.036, adds | T | +0.039, adds |
| IBM-AML HI-Small (graph view: Multi-PNA) | 0.070 | 0.111 | +0.020, not detected | G | +0.011, not detected |
| B4E (Ethereum phishing) | 0.254 | 0.257 | +0.017, not detected | G | +0.014, not detected |
| SAML-D | 0.705 | 0.732 | −0.002, not detected | G | +0.102, adds |

Tuned trees and rules given the right relation matched or beat the learned models on AP. The thesis gives the
intervals, the baselines and the limits.

## Contents

| Path | What it holds |
|---|---|
| `src/semantic_encoder`, `src/temporal_encoder`, `src/structural_encoder` | the three encoders |
| `src/fusion` | embedding export and fusion heads |
| `src/baselines` | XGBoost, random forest, logistic regression, SVM, TabNet, FT-Transformer |
| `src/ibm_aml`, `src/eth_phish`, `src/saml_d` | inputs, training and analysis for IBM-AML, B4E and SAML-D |
| `scripts` | PaySim ablations and checks, result reviews, storage sync |
| `notebooks` | PaySim and IBM-AML preprocessing, and the Colab training notebooks |
| `configs`, `data/configs` | settings, input hashes, split and tokenizer definitions |
| `tests` | unit tests on small synthetic data |

## Setup

The training runs used Python 3.10 and PyTorch 2.2.0 on a Colab T4 GPU.

```bash
python -m venv .venv
# activate it, then:
pip install -r infra/requirements-train.txt -r infra/requirements-test.txt
pip install torch-geometric==2.5.3
python -m pytest tests
```

The graph models also need `torch-sparse` and `torch-scatter` in the versions that match your PyTorch and CUDA
(see https://data.pyg.org/whl). The Colab notebooks install them.

Four tests in `tests/test_training_recovery.py` need a CUDA GPU and fail without one. Tests that need the IBM-AML data
or a local copy of IBM's Multi-GNN code are skipped when those are missing.

## Data

The datasets are not included. Download them from their providers and check their terms of use.

| Dataset | Source | Expected location |
|---|---|---|
| PaySim | Kaggle, `ealaxi/paysim1` | `dataset/paysim.csv` |
| IBM-AML HI-Small | Kaggle, `ealtman2019/ibm-transactions-for-anti-money-laundering-aml` | `data/ibm_aml/HI-Small_Trans.csv`, `HI-Small_accounts.csv` |
| B4E | https://github.com/git-disl/BERT4ETH | the four CSV files in `data/eth_dataset/` |
| SAML-D | Kaggle, `berkanoztas/synthetic-transaction-monitoring-dataset-aml` | `data/SAML-D.csv` |

## Running a study

Run every command from the repository root.

**SAML-D**

```bash
python -m src.saml_d.raw convert
python -m src.saml_d.inputs build
python -m src.saml_d.baselines run
```

Then train on a GPU: notebooks 21 and 22 for the first run, and notebook 24 for the rerun without the class weight,
which is the main result in the thesis.

**B4E**

```bash
python -m src.eth_phish.raw convert
python -m src.eth_phish.prepare index
python -m src.eth_phish.inputs build
python -m src.eth_phish.baselines run
```

Then notebook 18 trains the encoders and heads, and `python -m src.eth_phish.fusion analyze` writes the contrasts.

**PaySim**

Notebook 02 builds the inputs and notebook 03 trains the semantic models. The other steps are:

```bash
python -m src.temporal_encoder.training.train --dataset paysim
python -m src.structural_encoder.training.train --dataset paysim
python -m src.baselines.train --dataset paysim
python scripts/paysim_three_view_heads.py heads
python scripts/paysim_three_view_heads.py analyze
```

The header of `scripts/paysim_three_view_heads.py` lists the embedding folders it reads.
`scripts/semantic_increment_paysim.py` tests which token family explains the semantic gain.

**IBM-AML**

Notebooks 09 and 10 build the inputs and notebook 11 trains the encoders. Notebook 14 evaluates the corrected test
window, 15 trains Multi-PNA, and 16 uses it as the graph view.

## Notes

- **This is a reduced copy** of the thesis's working repository. Some comments mention files in `docs/` or
  `results/` that are not included, and commit IDs in the notebooks refer to the working repository.
- **The Colab notebooks do not run unchanged.** They clone a pinned commit and restore files from private Hugging
  Face storage. To reuse one, change `CODE_URL`, `CODE_SHA` and `STATE_REPO` in its first code cell to your own, and
  supply your own prepared inputs.
- Trained weights, embeddings and predictions are not included.
- The seeds are 42, 123, 456, 256 and 789. Models and settings are chosen on validation data only.
