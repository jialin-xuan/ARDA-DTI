"""Train the ARDA-DTI multiview predictor."""
import argparse
from pathlib import Path

def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("dataset", choices=["DrugBank", "BIOSNAP", "Davis"])
    parser.add_argument("-s", "--seed", type=int, default=114514)
    parser.add_argument("-f", "--fold", type=int, default=5)
    parser.add_argument("-g", "--gpu", type=int, default=0)
    parser.add_argument("--ablation", default="full", choices=[
        "full", "wo_XMask", "wo_DFGU", "wo_RESCAL", "wo_staged_opt"])
    args = parser.parse_args()
    import numpy as np
    from utils.DataPrepare import get_kfold_data
    rows = Path(f"DataSets/{args.dataset}.txt").read_text().strip().splitlines()
    order = np.arange(len(rows))
    np.random.RandomState(args.seed).shuffle(order)
    boundary = len(rows) - int(len(rows) * .2)
    train_valid, test = order[:boundary].tolist(), order[boundary:-1]
    split_dir = Path("DataSets/splits") / args.dataset
    split_dir.mkdir(parents=True, exist_ok=True)
    for fold in range(args.fold):
        train, valid = get_kfold_data(fold, train_valid, k=args.fold)
        np.savez_compressed(split_dir / f"fold_{fold+1}.npz", train_source_indices=np.asarray(train),
                            valid_source_indices=np.asarray(valid), test_source_indices=test)
    import torch
    from RunModel import run_ARDA_model
    from model import ARDADTI
    device = torch.device(f"cuda:{args.gpu}" if torch.cuda.is_available() else "cpu")
    Path("DataSets/Preprocessed").mkdir(parents=True, exist_ok=True)
    run_ARDA_model(SEED=args.seed, DATASET=args.dataset, MODEL=ARDADTI,
                  K_Fold=args.fold, LOSS="CELoss", device=device, ABLATION=args.ablation)

if __name__ == "__main__":
    main()
