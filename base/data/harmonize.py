'''
Harmonizes the five raw miDGD cohorts (TCGA, GTEx, PSCSR, R2, human_smartseq)
into a shared mRNA gene space and a shared mature-miRNA space, so they can be
combined into one training set (TCGA+GTEx+PSCSR) and two held-out,
never-trained-on evaluation sets (R2, human_smartseq).
'''
import re
from pathlib import Path

import numpy as np
import pandas as pd

DATA_DIR = Path(__file__).resolve().parents[2] / "data"
ANNOTATION_DIR = DATA_DIR / "annotation"


def _read_expression(path):
    '''Reads a samples x features TSV (index_col=0), downcast to float32.'''
    df = pd.read_table(path, sep="\t", index_col=0)
    return df.astype(np.float32)


def load_tcga(data_dir=DATA_DIR):
    mrna = _read_expression(data_dir / "TCGA" / "tcga_mrna.tsv")
    mirna = _read_expression(data_dir / "TCGA" / "tcga_mirna.tsv")
    anno = pd.read_table(data_dir / "TCGA" / "tcga_anno.tsv", sep="\t", index_col=0)
    anno = anno.loc[mrna.index].copy()
    anno["cohort"] = "TCGA"
    return mrna, mirna, anno


def load_gtex(data_dir=DATA_DIR):
    mrna = _read_expression(data_dir / "GTEx" / "gtex_mrna.tsv")
    mirna = _read_expression(data_dir / "GTEx" / "gtex_mirna.tsv")
    anno = pd.read_table(data_dir / "GTEx" / "gtex_anno.tsv", sep="\t", index_col=0)
    anno = anno.loc[mrna.index].copy()
    anno["cohort"] = "GTEx"
    return mrna, mirna, anno


def load_pscsr(data_dir=DATA_DIR):
    '''PSCSR ships genes/miRNAs x cells (transposed) and a cell-level anno
    schema with no cancer_type/tissue_type/sample_type/color - those are
    synthesized from cell_line/CL_short/cols so PSCSR fits the same shape as
    the other cohorts.'''
    mrna = _read_expression(data_dir / "PSCSR" / "hs_PCSCRv2_mrna_counts.tsv").T
    mirna = _read_expression(data_dir / "PSCSR" / "hs_PCSCRv2_mirna_counts_mirbase.tsv").T
    anno = pd.read_table(data_dir / "PSCSR" / "hs_PCSCRv2_cell_anno.tsv", sep="\t").set_index("barcode")
    anno = anno.loc[mrna.index].copy()
    anno["cancer_type"] = anno["cell_line"]
    anno["primary_site"] = anno["CL_short"]
    anno["tissue_type"] = "cell_line"
    anno["sample_type"] = "cell_line"
    anno["color"] = anno["cols"]
    anno["cohort"] = "PSCSR"
    return mrna, mirna, anno


def load_r2(data_dir=DATA_DIR):
    mrna = _read_expression(data_dir / "R2" / "R2_mrna.tsv")
    mirna = _read_expression(data_dir / "R2" / "R2_mirna.tsv")
    anno = pd.read_table(data_dir / "R2" / "R2_annot.tsv", sep="\t", index_col=0)
    anno = anno.loc[mrna.index].copy()
    anno["cohort"] = "R2"
    return mrna, mirna, anno


def load_human_smartseq(data_dir=DATA_DIR):
    mrna = _read_expression(data_dir / "human_smartseq" / "sc_mrna.tsv")
    mirna = _read_expression(data_dir / "human_smartseq" / "sc_mirna.tsv")
    anno = pd.read_table(data_dir / "human_smartseq" / "sc_anno.tsv", sep="\t", index_col=0)
    anno = anno.loc[mrna.index].copy()
    anno["cohort"] = "human_smartseq"
    return mrna, mirna, anno


COHORT_LOADERS = {
    "TCGA": load_tcga,
    "GTEx": load_gtex,
    "PSCSR": load_pscsr,
    "R2": load_r2,
    "human_smartseq": load_human_smartseq,
}


def load_gene_master(data_dir=DATA_DIR):
    '''Master mRNA feature space: gene_anno.tsv's Ensembl gene list (already
    exactly TCGA/GTEx's own gene set).'''
    gene_anno = pd.read_table(data_dir / "annotation" / "gene_anno.tsv", sep="\t", index_col=0)
    return gene_anno["ensembl_id"].tolist()


def load_mirna_primary_annotation(data_dir=DATA_DIR):
    return pd.read_table(data_dir / "annotation" / "hs_mir_primary_transcript_anno_HGNCmatch.tsv",
                          sep="\t", index_col=0)


def align_columns(dfs: dict, master=None):
    '''Reindexes every dataframe in `dfs` to the same column list, filling
    anything a cohort doesn't measure with NaN (the model's NB loss and
    library-size calculations already tolerate NaN targets).'''
    if master is None:
        master = sorted(set().union(*[df.columns for df in dfs.values()]))
    return {name: df.reindex(columns=master) for name, df in dfs.items()}


def collapse_mirna_df(df: pd.DataFrame, mirna_anno: pd.DataFrame) -> pd.DataFrame:
    """
    Collapse mature miRNA expression columns to base primary miRNA families.
    All loci (e.g., hsa-mir-9-1, hsa-mir-9-2, hsa-mir-9-3) are summed under the family (e.g., hsa-mir-9).
    Single-locus miRNAs (e.g., hsa-mir-122) remain unchanged.

    Parameters:
        df (pd.DataFrame): Expression matrix (samples x mature miRNAs)
        mirna_anno (pd.DataFrame): miRNA annotation with 'primary_name' and mature miRNA columns

    Returns:
        pd.DataFrame: Collapsed expression matrix (samples x base primary miRNA families)
    """

    def normalize_primary(name: str) -> str:
        """
        Remove locus suffixes (e.g., -1, -2) from primary_name, but preserve family numbers.
        """
        # Only remove -N if it's a locus, not part of the family name (e.g., hsa-mir-9-1 → hsa-mir-9, but hsa-mir-122 stays)
        if name.count('-') > 2 and re.search(r'-\d+$', name):
            return re.sub(r'-\d+$', '', name)
        return name

    # Build mapping: mature miRNA name (normalized) → set of base primary names
    mature_to_baseprimary = {}
    for _, row in mirna_anno.iterrows():
        base_primary = normalize_primary(row['primary_name'])
        for arm in ['3p', '5p', 'NA']:
            mature_col = f'mature_mir_{arm}_name'
            if pd.notna(row.get(mature_col, None)):
                mature_name = re.sub(r'_\d+$', '', str(row[mature_col])).lower()
                mature_to_baseprimary.setdefault(mature_name, set()).add(base_primary)

    # Group df columns by base primary name
    baseprimary_to_columns = {}
    for col in df.columns:
        base_col = re.sub(r'_\d+$', '', col).lower()
        if base_col in mature_to_baseprimary:
            for base_primary in mature_to_baseprimary[base_col]:
                baseprimary_to_columns.setdefault(base_primary, []).append(col)

    # Collapse columns by summing within each base primary group
    collapsed = {
        base_primary: df[cols].sum(axis=1)
        for base_primary, cols in baseprimary_to_columns.items()
    }

    return pd.DataFrame(collapsed, index=df.index)


def _subsample_per_group(anno, group_cols, n, seed=0):
    '''Caps each group (e.g. cohort x label) to at most `n` samples.'''
    rng = np.random.default_rng(seed)
    keep = []
    for _, idx in anno.groupby(group_cols).groups.items():
        idx = np.asarray(idx)
        if len(idx) > n:
            idx = rng.choice(idx, size=n, replace=False)
        keep.extend(idx)
    return anno.loc[keep]


def stratified_split(anno, label_col, group_col, val_frac=0.15, test_frac=0.15, seed=0, min_per_stratum=5):
    '''
    Splits `anno`'s index into train/val/test, stratified on the
    combination of `group_col` (e.g. cohort) and `label_col` (e.g.
    cancer_type/cell_line) so both cohort balance and class balance are
    preserved in every split. A stratum with fewer than `min_per_stratum`
    members (too small to reliably split three ways) goes entirely to
    train.
    '''
    rng = np.random.default_rng(seed)
    strata = anno[group_col].astype(str) + "||" + anno[label_col].astype(str)

    train_idx, val_idx, test_idx = [], [], []
    for _, idx in strata.groupby(strata).groups.items():
        idx = np.asarray(idx)
        if len(idx) < min_per_stratum:
            train_idx.extend(idx)
            continue
        idx = idx.copy()
        rng.shuffle(idx)
        n = len(idx)
        n_val = max(1, int(round(n * val_frac)))
        n_test = max(1, int(round(n * test_frac)))
        n_val = min(n_val, n - 2)
        n_test = min(n_test, n - n_val - 1)
        val_idx.extend(idx[:n_val])
        test_idx.extend(idx[n_val:n_val + n_test])
        train_idx.extend(idx[n_val + n_test:])

    return list(train_idx), list(val_idx), list(test_idx)


def build_training_cohort(
    cohorts=("TCGA", "GTEx", "PSCSR"),
    val_frac=0.15, test_frac=0.15, seed=0,
    subsample_per_class=None,
    label_col="cancer_type", group_col="cohort",
    extra_label_cols=("primary_site", "tissue_type", "sample_type", "color"),
    data_dir=DATA_DIR,
):
    '''
    Loads, aligns and concatenates `cohorts`, then splits into
    train/val/test stratified on (cohort, label_col). Returns
    {"train": (mrna_df, mirna_df, anno_df), "val": (...), "test": (...)}
    plus the master gene/miRNA feature lists actually used, so evaluation
    cohorts can be aligned to the exact same spaces.

    `extra_label_cols` are carried through in `anno_df` (but don't affect
    the split) so they're available as additional `GeneExpressionDataset`
    labels or for plotting - e.g. `primary_site` is a better label than
    `cancer_type` for checking whether same-origin samples from different
    cohorts cluster together (TCGA's cancer_type is tumor-histology
    vocabulary that won't string-match GTEx's normal-tissue equivalent even
    for the same site); `color` is each sample's curated hex color (keyed
    by its label category) for building `label -> color` plot mappings
    consistent with the existing (non-covariate) pipeline's convention,
    rather than an auto-generated palette; `tissue_type`/`sample_type` are
    carried through for the same reason.
    '''
    keep_cols = [group_col, label_col] + [c for c in extra_label_cols if c != label_col]
    mrna_raw, mirna_raw, annos = {}, {}, []
    for name in cohorts:
        mrna, mirna, anno = COHORT_LOADERS[name](data_dir)
        mrna_raw[name] = mrna
        mirna_raw[name] = mirna
        annos.append(anno[keep_cols])

    gene_master = load_gene_master(data_dir)
    mrna_aligned = align_columns(mrna_raw, master=gene_master)

    mirna_master = sorted(set().union(*[df.columns for df in mirna_raw.values()]))
    mirna_aligned = align_columns(mirna_raw, master=mirna_master)

    mrna_all = pd.concat([mrna_aligned[name] for name in cohorts], axis=0)
    mirna_all = pd.concat([mirna_aligned[name] for name in cohorts], axis=0)
    anno_all = pd.concat(annos, axis=0)

    if anno_all.index.duplicated().any():
        new_index = anno_all[group_col].astype(str) + "::" + anno_all.index.astype(str)
        mrna_all.index = new_index
        mirna_all.index = new_index
        anno_all.index = new_index

    if subsample_per_class is not None:
        anno_all = _subsample_per_group(anno_all, [group_col, label_col], subsample_per_class, seed=seed)
        mrna_all = mrna_all.loc[anno_all.index]
        mirna_all = mirna_all.loc[anno_all.index]

    train_idx, val_idx, test_idx = stratified_split(
        anno_all, label_col, group_col, val_frac=val_frac, test_frac=test_frac, seed=seed)

    splits = {}
    for split_name, idx in [("train", train_idx), ("val", val_idx), ("test", test_idx)]:
        splits[split_name] = (mrna_all.loc[idx], mirna_all.loc[idx], anno_all.loc[idx])

    return splits, gene_master, mirna_master


def load_eval_cohort(name, gene_master, mirna_master=None, data_dir=DATA_DIR):
    '''
    Loads a held-out cohort (e.g. "R2" or "human_smartseq") and aligns its
    mRNA (and, if `mirna_master` is given, its miRNA) to the exact feature
    spaces fixed by `build_training_cohort`. `mirna_raw` is always also
    returned unaligned - needed for human_smartseq, whose miRNA naming is
    inherently collapsed and isn't reindexed against the mature master list.
    '''
    mrna, mirna_raw, anno = COHORT_LOADERS[name](data_dir)
    mrna_aligned = align_columns({name: mrna}, master=gene_master)[name]

    result = {"mrna": mrna_aligned, "mirna_raw": mirna_raw, "anno": anno}
    if mirna_master is not None:
        result["mirna_aligned"] = align_columns({name: mirna_raw}, master=mirna_master)[name]
    return result
