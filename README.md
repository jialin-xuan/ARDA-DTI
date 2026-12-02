# IMDF-DTI

Code for **IMDF-DTI: selection-guided asymmetric recalibration and drug-conditioned regional attention for interpretable multimodal drug–target interaction prediction**.

IMDF-DTI combines a multiview predictor (X-Mask, DFGU and RESCAL-Hybrid) with a drug-conditioned global–regional predictor. The two predictors are trained separately and combined through calibrated probability fusion; ensemble prediction averages calibrated member probabilities within each path before applying the common fusion weight.

## Installation

Use Python 3.10, PyTorch 2.1.2 with CUDA 11.8, and PyTorch Geometric 2.7.0.

```bash
conda create -n imdf python=3.10 -y
conda activate imdf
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

Protein and ligand features are saved under `DataSets/Preprocessed/`. ESM-2 weights are downloaded on first use. Set `IMDF_TORCH_CACHE` to choose their cache directory; the default is `.cache/torch` inside this repository. Datasets and trained weights are not included.

## Multiview training

```bash
python main.py DrugBank -g 0 -f 5
python main.py BIOSNAP -g 0 -f 5
python main.py Davis -g 0 -f 5
```

Hyperparameters are defined in `config.py`. Component ablations use `--ablation wo_XMask`, `wo_DFGU`, `wo_RESCAL` or `wo_staged_opt`.

The training entry point saves source-row split indices under `DataSets/splits/<dataset>/`. Existing benchmark splits can also be supplied to the cache and prediction utilities. Preserve the input row order and original feature-generation settings when using existing checkpoints. Internal backbone identifiers are retained for checkpoint compatibility.

## Regional training

First export validation logits from the trained multiview predictor:

```bash
python export_logits.py \
  --data DataSets/DrugBank.txt \
  --indices DataSets/splits/DrugBank/fold_1.npz \
  --protein-cache DataSets/Preprocessed/DrugBank-protein-new.pkl \
  --ligand-cache DataSets/Preprocessed/DrugBank-ligand-hi-new.pkl \
  --checkpoint DrugBank/1/valid_best_checkpoint-cuda_0.pth \
  --output caches/valid_logits.npz --device cuda:0
```

Repeat `--checkpoint` to export multiple members in a fixed order. The output contains `source_row` and `logits`, with logits shaped `[members, rows, 2]`.

```bash
python prepare_regions.py train \
  --data DataSets/DrugBank.txt \
  --protein-cache DataSets/Preprocessed/DrugBank-protein-new.pkl \
  --indices DataSets/splits/DrugBank/fold_1.npz \
  --logits caches/valid_logits.npz --output caches/region.pt

python train_region.py \
  --cache caches/region.pt --output results/region \
  --pooling query --output-gate --device cuda:0
```

Regional caches contain Morgan fingerprints, global and regional protein features, validation logits, and source-row identities. Validation records are divided into disjoint calibration and assessment subsets by drug identity; use `--group-by target` for target-based grouping. Temperatures are fitted on calibration records, while checkpoint and fusion-weight selection use assessment records.

## Prediction and fusion

`export_logits.py` exports multiview logits for the requested source rows, including the last partial batch. Use `--index-key test_source_indices` for test rows in a fold file.

`prepare_regions.py predict` builds the corresponding regional prediction cache. Its `--indices` file must contain a `source_row` array; `--logits` must contain aligned multiview logits. `predict.py` applies the saved regional models, validation-fitted multiview temperatures and a common validation-selected fusion weight. Repeat `--checkpoint` for regional ensemble members.

```bash
python prepare_regions.py --help
python predict.py --help
```

Supply `--multiview-temperatures` in the same order as the exported multiview checkpoints, and set `--beta` to the validation-selected fusion weight. Prediction output contains `source_row`, `y_score`, `multiview_probability` and `regional_probability`. All output paths must be new.

## Core files

| File | Role |
| --- | --- |
| `model.py`, `layers.py` | Multiview encoders, X-Mask, DFGU and RESCAL-Hybrid |
| `region_model.py` | Drug-conditioned global–regional predictor |
| `RunModel.py`, `train_region.py` | Training routines |
| `fusion.py`, `predict.py` | Calibration and probability fusion |
| `prepare_data.py`, `prepare_regions.py`, `export_logits.py` | Feature preparation and aligned prediction caches |
| `interpretability.py` | Residue attribution, contact enrichment and controlled occlusion primitives |

Attribution and occlusion functions take caller-supplied model batches and residue mappings. Batch-aware functions retain the surrounding input batch when evaluating a selected pair.

## Acknowledgments

The sequence and graph backbone builds on [MIF-DTI](https://github.com/sjh126/MIF-DTI). Original source attribution is retained in reused files. Protein features use [ESM-2](https://github.com/facebookresearch/esm).
