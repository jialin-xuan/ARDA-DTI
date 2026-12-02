"""Prepare ESM-2 protein features and molecular graph features."""
import argparse
from pathlib import Path

def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("dataset", choices=["DrugBank", "BIOSNAP", "Davis"])
    args = parser.parse_args()
    import joblib
    from utils.protein_init import protein_init
    from utils.ligand_init import ligand_init
    rows = [line.split() for line in Path(f"DataSets/{args.dataset}.txt").read_text().splitlines() if line.strip()]
    if not rows or any(len(row) < 3 or row[-1] not in {"0", "1"} for row in rows):
        raise ValueError("Each row must end with: SMILES protein_sequence binary_label")
    proteins = sorted({row[-2] for row in rows})
    smiles = sorted({row[-3] for row in rows})
    output = Path("DataSets/Preprocessed")
    output.mkdir(parents=True, exist_ok=True)
    for suffix, values, builder in [("protein-new", proteins, protein_init),
                                    ("ligand-hi-new", smiles, lambda x: ligand_init(x, mode="BRICS"))]:
        target = output / f"{args.dataset}-{suffix}.pkl"
        existing = joblib.load(target) if target.exists() else {}
        missing = [value for value in values if value not in existing]
        if missing:
            existing.update(builder(missing))
            joblib.dump(existing, target)
        print(f"{target}: {len(existing)} entries")

if __name__ == "__main__":
    main()
