"""
Builds the harmonized TCGA+GTEx+PSCSR training cohort (aligned to a shared
mRNA gene space and a shared mature-miRNA space) and aligns the R2 /
human_smartseq held-out cohorts to those same spaces, writing everything to
data/harmonized/.

Usage:
    python scripts/prepare_covar_data.py
    python scripts/prepare_covar_data.py --subsample-per-class 20   # fast local smoke test
"""
import argparse
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from base.data.harmonize import build_training_cohort, load_eval_cohort, DATA_DIR


def _save_split(mrna, mirna, anno, outdir):
    outdir.mkdir(parents=True, exist_ok=True)
    mrna.to_csv(outdir / "mrna.tsv", sep="\t")
    mirna.to_csv(outdir / "mirna.tsv", sep="\t")
    anno.to_csv(outdir / "anno.tsv", sep="\t")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cohorts", nargs="+", default=["TCGA", "GTEx", "PSCSR"])
    parser.add_argument("--eval-cohorts", nargs="+", default=["R2", "human_smartseq"])
    parser.add_argument("--val-frac", type=float, default=0.15)
    parser.add_argument("--test-frac", type=float, default=0.15)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--subsample-per-class", type=int, default=None,
                         help="Cap samples per (cohort, label) group - for a fast local smoke test only.")
    parser.add_argument("--outdir", type=Path, default=DATA_DIR / "harmonized")
    args = parser.parse_args()

    print(f"Building training cohort from {args.cohorts} ...")
    splits, gene_master, mirna_master = build_training_cohort(
        cohorts=args.cohorts, val_frac=args.val_frac, test_frac=args.test_frac,
        seed=args.seed, subsample_per_class=args.subsample_per_class,
    )

    for split_name, (mrna, mirna, anno) in splits.items():
        print(f"  {split_name}: {mrna.shape[0]} samples, {mrna.shape[1]} genes, {mirna.shape[1]} miRNAs")
        _save_split(mrna, mirna, anno, args.outdir / split_name)

    args.outdir.mkdir(parents=True, exist_ok=True)
    pd.Series(gene_master).to_csv(args.outdir / "gene_master.tsv", sep="\t", index=False, header=False)
    pd.Series(mirna_master).to_csv(args.outdir / "mirna_master.tsv", sep="\t", index=False, header=False)

    for name in args.eval_cohorts:
        print(f"Aligning held-out cohort {name} ...")
        use_mirna_master = None if name == "human_smartseq" else mirna_master
        result = load_eval_cohort(name, gene_master, mirna_master=use_mirna_master)
        outdir = args.outdir / name
        outdir.mkdir(parents=True, exist_ok=True)
        result["mrna"].to_csv(outdir / "mrna.tsv", sep="\t")
        result["mirna_raw"].to_csv(outdir / "mirna_raw.tsv", sep="\t")
        if "mirna_aligned" in result:
            result["mirna_aligned"].to_csv(outdir / "mirna_aligned.tsv", sep="\t")
        result["anno"].to_csv(outdir / "anno.tsv", sep="\t")
        print(f"  {name}: {result['mrna'].shape[0]} samples, {result['mrna'].shape[1]} genes, "
              f"{result['mirna_raw'].shape[1]} raw miRNA features")

    print("Done.")


if __name__ == "__main__":
    main()
