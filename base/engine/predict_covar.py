import numpy as np
import pandas as pd
import torch
from scipy import stats
from tqdm import tqdm

from base.dgd.latent import RepresentationLayer

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")


def _fixed_covariates_for_batch(dgd, labels, batch_size, unseen_covariates, device):
    '''
    Builds the per-batch z_covariates dict used to decode new samples with
    CovariateDGD: covariates in `unseen_covariates` are held at the prior
    mean over all trained categories (a neutral stand-in for a category
    never seen during training); every other covariate is looked up per
    sample from its known, previously-seen category in `labels`.
    '''
    z_covariates = {}
    for name in dgd.covariate_names:
        if name in unseen_covariates:
            z_covariates[name] = dgd.covariate_prior_mean(name).unsqueeze(0).expand(batch_size, -1).to(device)
        else:
            gmm = dgd.gmm_covariates[name]
            class_means = gmm.mean.view(gmm.Nclass, gmm.Ncpc, -1).mean(dim=1)
            z_covariates[name] = class_means[labels[name].to(device)]
    return z_covariates


def learn_new_representation_covar(
    dgd, data_loader, device,
    unseen_covariates=(),
    test_epochs=50, learning_rates=1e-2, weight_decay=0., betas=(0.5, 0.7),
    reduction_type="sum",
):
    '''
    Learns a new biological RepresentationLayer for samples in `data_loader`
    against a trained CovariateDGD, using only the mRNA reconstruction and
    main GMM loss (mirrors `learn_new_representation` in
    base/engine/predict.py for the plain DGD).

    Covariate representations are held FIXED throughout (never optimized):
    for a covariate whose category was seen during training, `z_covariates`
    is looked up from `data_loader.dataset`'s label of the same name
    (integer-encoded with the exact same categories used at training time);
    for a covariate listed in `unseen_covariates` (e.g. a wholly new cohort,
    such as R2/human_smartseq here), it defaults to the prior mean over all
    trained categories instead. Holding it fixed rather than jointly
    learning it is what keeps batch signal from leaking into the inferred
    biological representation.
    '''
    dgd.eval()
    n_samples = len(data_loader.dataset)
    new_rep = RepresentationLayer(n_rep=dgd.rep_dim, n_sample=n_samples).to(device)
    test_rep_optimizer = torch.optim.AdamW(new_rep.parameters(), lr=learning_rates, weight_decay=weight_decay, betas=betas)

    for _ in tqdm(range(test_epochs)):
        test_rep_optimizer.zero_grad()
        for (mrna_data, mirna_data, lib_mrna, lib_mirna, index, labels) in data_loader:
            z_covariates = _fixed_covariates_for_batch(dgd, labels, len(index), unseen_covariates, device)
            z_rep_batch = new_rep(index)
            y = dgd.forward(z_rep_batch, z_covariates)
            mrna_recon_loss = dgd.decoder.loss(
                y, [mirna_data.to(device), mrna_data.to(device)],
                [lib_mirna.unsqueeze(1).to(device), lib_mrna.unsqueeze(1).to(device)],
                reduction=reduction_type, type="combined",
            )[1]
            gmm_loss = dgd.gmm(z_rep_batch)
            gmm_loss = gmm_loss.sum() if reduction_type == "sum" else gmm_loss.mean()
            loss = mrna_recon_loss + gmm_loss
            loss.backward()
        test_rep_optimizer.step()

    return new_rep


def learn_new_representation_unseen_cohort(dgd, data_loader, device, covariate_name="cohort", **kwargs):
    '''
    Convenience wrapper around `learn_new_representation_covar` for the
    common case: every sample in `data_loader` comes from a cohort/batch
    the model never saw during training (e.g. R2 or human_smartseq here).
    '''
    return learn_new_representation_covar(dgd, data_loader, device, unseen_covariates=(covariate_name,), **kwargs)


def correct_batch_effect(dgd, z_rep, device, covariate_name, reference_class, other_covariates=None, scale=None):
    '''
    Decodes `z_rep` (n_samples, rep_dim) as if every sample had been
    measured under `reference_class` of `covariate_name` - i.e. the
    batch-corrected reconstruction. Any other covariate the model has is
    held at its own per-sample representation if given in
    `other_covariates` (dict name -> (n_samples, dim) tensor), otherwise at
    its prior mean. `scale`, if given, is a [mirna_lib, mrna_lib] pair of
    (n_samples, 1) tensors used to rescale the decoder's probabilities into
    predicted counts (as in setup_predict.ipynb).
    '''
    n = z_rep.shape[0]
    other_covariates = other_covariates or {}
    z_covariates = {}
    for name in dgd.covariate_names:
        if name == covariate_name:
            z_covariates[name] = dgd.covariate_class_mean(name, reference_class).unsqueeze(0).expand(n, -1).to(device)
        elif name in other_covariates:
            z_covariates[name] = other_covariates[name].to(device)
        else:
            z_covariates[name] = dgd.covariate_prior_mean(name).unsqueeze(0).expand(n, -1).to(device)

    dgd.eval()
    with torch.no_grad():
        mirna_prob, mrna_prob = dgd.forward(z_rep.to(device), z_covariates)
        if scale is not None:
            mirna_prob = mirna_prob * scale[0].to(device)
            mrna_prob = mrna_prob * scale[1].to(device)
        return mirna_prob, mrna_prob


def evaluate_mirna_prediction(pred_df, truth_df, collapse_anno=None):
    '''
    Per-miRNA Spearman/Pearson/R2 between predicted and true miRNA
    expression, NaN-tolerant (only overlapping, non-NaN samples per miRNA
    are used).

    `pred_df` is assumed to be at mature (5p/3p) resolution. If
    `collapse_anno` is given (the `hs_mir_primary_transcript_anno_HGNCmatch`
    -style annotation dataframe), `pred_df` is first collapsed to base
    miRNA-family resolution with `collapse_mirna_df` before comparing - the
    path needed for human_smartseq, whose ground truth is inherently
    collapsed.
    '''
    if collapse_anno is not None:
        from base.data.harmonize import collapse_mirna_df
        pred_df = collapse_mirna_df(pred_df, collapse_anno)

    common_samples = pred_df.index.intersection(truth_df.index)
    common_mirna = pred_df.columns.intersection(truth_df.columns)
    pred_df = pred_df.loc[common_samples, common_mirna]
    truth_df = truth_df.loc[common_samples, common_mirna]

    rows = []
    for col in common_mirna:
        p = pred_df[col].values.astype(float)
        t = truth_df[col].values.astype(float)
        mask = ~np.isnan(t) & ~np.isnan(p)
        if mask.sum() < 2 or np.std(t[mask]) == 0:
            continue
        rho = stats.spearmanr(p[mask], t[mask]).statistic
        r = stats.pearsonr(p[mask], t[mask]).statistic
        ss_res = np.sum((t[mask] - p[mask]) ** 2)
        ss_tot = np.sum((t[mask] - t[mask].mean()) ** 2)
        r2 = 1 - ss_res / ss_tot if ss_tot > 0 else np.nan
        rows.append({"miRNA": col, "spearman": rho, "pearson": r, "r2": r2, "n": int(mask.sum())})

    return pd.DataFrame(rows)
