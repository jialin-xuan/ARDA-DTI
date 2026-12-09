# ARDA-DTI

Code for **ARDA-DTI: asymmetric recalibration and drug-conditioned regional attention for interpretable drug-target interaction prediction**.

ARDA-DTI combines a multiview predictor (X-Mask, DFGU and RESCAL-Hybrid) with a drug-conditioned global–regional predictor. 

## Installation

Use Python 3.10, PyTorch 2.1.2 with CUDA 11.8, and PyTorch Geometric 2.7.0.

```bash
conda create -n arda-dti python=3.10 -y
conda activate arda-dti
pip install torch==2.1.2 --index-url https://download.pytorch.org/whl/cu118
pip install torch-geometric==2.7.0
pip install pyg_lib torch_scatter torch_sparse torch_cluster torch_spline_conv -f https://data.pyg.org/whl/torch-2.1.0+cu118.html
pip install -r requirements.txt
```

## Data preparation

Place benchmark files at `DataSets/DrugBank.txt`, `DataSets/BIOSNAP.txt` and `DataSets/Davis.txt`. Each whitespace-separated row must end with:

```text
SMILES protein_sequence binary_label
```

An identifier prefix may precede these fields. Labels must be `0` or `1`.

```bash
python prepare_data.py DrugBank
```

Protein and ligand features are saved under `DataSets/Preprocessed/`. ESM-2 weights are downloaded on first use. Set `ARDA_DTI_TORCH_CACHE` to choose their cache directory; the default is `.cache/torch` inside this repository. Datasets and trained weights are not included.

## Core files

| File | Role |
| --- | --- |
| `model.py`, `layers.py` | `ARDADTI` multiview predictor, X-Mask, DFGU and RESCAL-Hybrid |
| `region_model.py` | Drug-conditioned global–regional predictor |
| `RunModel.py`, `train_region.py` | `run_ARDA_model` multiview training and regional training |
| `fusion.py`, `predict.py` | Calibration and probability fusion |
| `prepare_data.py`, `prepare_regions.py`, `export_logits.py` | Feature preparation and aligned prediction caches |
| `interpretability.py` | Residue attribution, contact enrichment and controlled occlusion primitives |

Attribution and occlusion functions take caller-supplied model batches and residue mappings. Batch-aware functions retain the surrounding input batch when evaluating a selected pair.
