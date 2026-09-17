import torch
import torch.nn as nn
from base.dgd.latent import RepresentationLayer
from base.plotting.plot import plot_latent_space, auto_color_mapping

from torchmetrics.functional.regression import r2_score, pearson_corrcoef, spearman_corrcoef

from tqdm import tqdm
import wandb


def beta_schedule(epoch, warmup_epochs, beta_start, beta_end):
    '''Linear beta-VAE-style warmup: beta_start -> beta_end over warmup_epochs,
    held at beta_end afterwards. warmup_epochs <= 0 disables warmup (beta_end always).'''
    if warmup_epochs <= 0:
        return beta_end
    frac = min(1.0, epoch / warmup_epochs)
    return beta_start + frac * (beta_end - beta_start)


def _masked_corr_metrics(pred_feature, true_feature):
    '''r2/spearman/pearson for one feature column, ignoring samples where the
    target is NaN (a cohort that didn't measure this feature).'''
    mask = ~torch.isnan(true_feature)
    if mask.sum() < 2:
        nan = torch.tensor(float('nan'))
        return nan, nan, nan
    pred_valid = pred_feature[mask]
    true_valid = true_feature[mask]
    return (
        r2_score(pred_valid, true_valid),
        spearman_corrcoef(pred_valid, true_valid),
        pearson_corrcoef(pred_valid, true_valid),
    )


def train_midgd_covar(
    dgd, train_loader, validation_loader, device,
    learning_rates={'dec': 0.0001, 'rep': 0.01, 'gmm': 0.01},
    weight_decay={'dec': 0., 'rep': 0., 'gmm': 0.},
    learning_rates_covar={'rep': 0.01, 'gmm': 0.01},
    weight_decay_covar={'rep': 0., 'gmm': 0.},
    betas=(0.9, 0.999), scheduler={'type': 'none'},
    beta_warmup_epochs=50, beta_start=0.0, beta_end=1.0,
    nepochs=100, fold=None, pr=1, plot=10,
    reduction_type="sum", scaling_type="mean", subset=0,
    wandb_log=False, early_stopping=50, is_plot=True, plot_bio_labels=("primary_site",),
    color_mappings=None,
):
    '''
    Trains a CovariateDGD: a biological representation (unsupervised GMM)
    plus one representation + supervised GMM per covariate in
    dgd.covariate_names (read from `train_loader.dataset`/`validation_loader.dataset`
    labels of the same name, added there via `GeneExpressionDataset.add_labels`).

    A beta-VAE-style linear warmup (beta_start -> beta_end over
    beta_warmup_epochs) scales every GMM prior term (main + each covariate);
    reconstruction terms are never scaled.

    `plot_bio_labels` names extra (non-covariate) labels on the dataset -
    e.g. "primary_site" - used to additionally color the biological latent
    space plot, so it's visually clear whether same-origin samples from
    different cohorts cluster together (batch corrected) rather than by
    cohort (not corrected). Labels not present on the dataset are skipped.

    `color_mappings`, if given, is a dict of {label_name: {category: color}}
    used instead of an auto-generated palette for that label's plots (e.g.
    the curated hex colors carried through by `build_training_cohort`,
    consistent with the existing non-covariate pipeline's convention) -
    any label not in it still falls back to `auto_color_mapping`.
    '''
    color_mappings = color_mappings or {}
    covariate_names = dgd.covariate_names

    if reduction_type == "sum":
        tlen_mirna = len(train_loader.dataset) * dgd.decoder.n_out_features_mirna
        vlen_mirna = len(validation_loader.dataset) * dgd.decoder.n_out_features_mirna
        tlen_mrna = len(train_loader.dataset) * dgd.decoder.n_out_features_mrna
        vlen_mrna = len(validation_loader.dataset) * dgd.decoder.n_out_features_mrna
        tlen_gmm = len(train_loader.dataset) * dgd.gmm.n_mix_comp * dgd.gmm.dim
        vlen_gmm = len(validation_loader.dataset) * dgd.gmm.n_mix_comp * dgd.gmm.dim
        tlen_gmm_covar = {
            name: len(train_loader.dataset) * dgd.gmm_covariates[name].Nclass
            * dgd.gmm_covariates[name].Ncpc * dgd.gmm_covariates[name].dim
            for name in covariate_names
        }
        vlen_gmm_covar = {
            name: len(validation_loader.dataset) * dgd.gmm_covariates[name].Nclass
            * dgd.gmm_covariates[name].Ncpc * dgd.gmm_covariates[name].dim
            for name in covariate_names
        }
    else:
        tlen_mirna = tlen_mrna = len(train_loader)
        vlen_mirna = vlen_mrna = len(validation_loader)
        tlen_gmm = len(train_loader)
        vlen_gmm = len(validation_loader)
        tlen_gmm_covar = {name: len(train_loader) for name in covariate_names}
        vlen_gmm_covar = {name: len(validation_loader) for name in covariate_names}

    # Representation layer initialization
    Ntrain = len(train_loader.dataset)
    if dgd.train_rep is None:
        dgd.train_rep = RepresentationLayer(dgd.rep_dim, Ntrain).to(device)
        dgd.train_rep_covariates = nn.ModuleDict({
            name: RepresentationLayer(dgd.covariate_dims[name], Ntrain).to(device)
            for name in covariate_names
        })

    Nval = len(validation_loader.dataset)
    if dgd.val_rep is None:
        dgd.val_rep = RepresentationLayer(dgd.rep_dim, Nval).to(device)
        dgd.val_rep_covariates = nn.ModuleDict({
            name: RepresentationLayer(dgd.covariate_dims[name], Nval).to(device)
            for name in covariate_names
        })

    # Optimizer initialization
    dec_optimizer = torch.optim.AdamW(dgd.decoder.parameters(), lr=learning_rates['dec'], weight_decay=weight_decay['dec'], betas=betas)
    gmm_optimizer = torch.optim.AdamW(dgd.gmm.parameters(), lr=learning_rates['gmm'], weight_decay=weight_decay['gmm'], betas=betas)
    train_rep_optimizer = torch.optim.AdamW(dgd.train_rep.parameters(), lr=learning_rates['rep'], weight_decay=weight_decay['rep'], betas=betas)
    val_rep_optimizer = torch.optim.AdamW(dgd.val_rep.parameters(), lr=learning_rates['rep'], weight_decay=weight_decay['rep'], betas=betas)

    gmm_covar_optimizers = {
        name: torch.optim.AdamW(dgd.gmm_covariates[name].parameters(),
                                 lr=learning_rates_covar['gmm'], weight_decay=weight_decay_covar['gmm'], betas=betas)
        for name in covariate_names
    }
    train_rep_covar_optimizers = {
        name: torch.optim.AdamW(dgd.train_rep_covariates[name].parameters(),
                                 lr=learning_rates_covar['rep'], weight_decay=weight_decay_covar['rep'], betas=betas)
        for name in covariate_names
    }
    val_rep_covar_optimizers = {
        name: torch.optim.AdamW(dgd.val_rep_covariates[name].parameters(),
                                 lr=learning_rates_covar['rep'], weight_decay=weight_decay_covar['rep'], betas=betas)
        for name in covariate_names
    }

    # Scheduler initialization
    if scheduler['type'] == "step":
        dec_scheduler = torch.optim.lr_scheduler.StepLR(dec_optimizer, step_size=scheduler['step_size'], gamma=scheduler['gamma_step'])
        gmm_scheduler = torch.optim.lr_scheduler.StepLR(gmm_optimizer, step_size=scheduler['step_size'], gamma=scheduler['gamma_step'])
        train_rep_scheduler = torch.optim.lr_scheduler.StepLR(train_rep_optimizer, step_size=scheduler['step_size'], gamma=scheduler['gamma_step'])
        val_rep_scheduler = torch.optim.lr_scheduler.StepLR(val_rep_optimizer, step_size=scheduler['step_size'], gamma=scheduler['gamma_step'])
    elif scheduler['type'] == "exponential":
        dec_scheduler = torch.optim.lr_scheduler.ExponentialLR(dec_optimizer, gamma=scheduler['gamma_exp'])
        gmm_scheduler = torch.optim.lr_scheduler.ExponentialLR(gmm_optimizer, gamma=scheduler['gamma_exp'])
        train_rep_scheduler = torch.optim.lr_scheduler.ExponentialLR(train_rep_optimizer, gamma=scheduler['gamma_exp'])
        val_rep_scheduler = torch.optim.lr_scheduler.ExponentialLR(val_rep_optimizer, gamma=scheduler['gamma_exp'])

    # Metrics logger initialization
    loss_tab = {
        "epoch": [], "beta": [],
        "train_loss": [], "test_loss": [],
        "train_recon_mirna": [], "train_recon_mrna": [],
        "test_recon_mirna": [], "test_recon_mrna": [],
        "train_gmm": [], "test_gmm": [],
        "train_r2": [], "test_r2": [],
        "train_spearman": [], "test_spearman": [],
        "train_pearson": [], "test_pearson": [],
    }
    for name in covariate_names:
        loss_tab[f"train_gmm_{name}"] = []
        loss_tab[f"test_gmm_{name}"] = []

    best_loss = 1e20
    best_epoch = -1
    gmm_loss_flag = True

    print(f"Training CovariateDGD with {len(train_loader.dataset)} training samples "
          f"and {len(validation_loader.dataset)} validation samples.")
    print(f"Using {dgd.rep_dim} biological representation dimensions.")
    for name in covariate_names:
        print(f"Covariate '{name}': {dgd.gmm_covariates[name].Nclass} classes, "
              f"{dgd.covariate_dims[name]} representation dimensions.")

    for epoch in tqdm(range(nepochs)):
        beta = beta_schedule(epoch, beta_warmup_epochs, beta_start, beta_end)

        loss_tab["epoch"].append(epoch)
        loss_tab["beta"].append(beta)
        loss_tab["train_loss"].append(0.)
        loss_tab["train_recon_mirna"].append(0.)
        loss_tab["train_recon_mrna"].append(0.)
        loss_tab["train_gmm"].append(0.)
        loss_tab["train_r2"].append(0.)
        loss_tab["train_spearman"].append(0.)
        loss_tab["train_pearson"].append(0.)
        for name in covariate_names:
            loss_tab[f"train_gmm_{name}"].append(0.)

        train_rep_optimizer.zero_grad()
        for opt in train_rep_covar_optimizers.values():
            opt.zero_grad()
        dgd.train()

        for (mrna_data, mirna_data, lib_mrna, lib_mirna, index, labels) in train_loader:
            dec_optimizer.zero_grad()
            if gmm_loss_flag:
                gmm_optimizer.zero_grad()
                for opt in gmm_covar_optimizers.values():
                    opt.zero_grad()

            z_covariates = {name: dgd.train_rep_covariates[name](index) for name in covariate_names}
            covariate_labels = {name: labels[name].to(device) for name in covariate_names}

            mirna_recon_loss, mrna_recon_loss, gmm_loss, gmm_covar_losses = dgd.forward_and_loss(
                z_rep=dgd.train_rep(index),
                z_covariates=z_covariates,
                covariate_labels=covariate_labels,
                target=[mirna_data.to(device), mrna_data.to(device)],
                scale=[lib_mirna.unsqueeze(1).to(device), lib_mrna.unsqueeze(1).to(device)],
                gmm_loss=gmm_loss_flag,
                reduction=reduction_type,
                type="combined",
                beta=beta,
            )

            loss_tab["train_recon_mirna"][-1] += mirna_recon_loss.item()
            loss_tab["train_recon_mrna"][-1] += mrna_recon_loss.item()
            loss_tab["train_gmm"][-1] += gmm_loss.item()
            for name in covariate_names:
                loss_tab[f"train_gmm_{name}"][-1] += gmm_covar_losses[name].item()

            loss = mrna_recon_loss + mirna_recon_loss + gmm_loss + sum(gmm_covar_losses.values())
            loss.backward()
            dec_optimizer.step()
            if gmm_loss_flag:
                gmm_optimizer.step()
                for opt in gmm_covar_optimizers.values():
                    opt.step()
        train_rep_optimizer.step()
        for opt in train_rep_covar_optimizers.values():
            opt.step()

        if scheduler['type'] in ("step", "exponential"):
            dec_scheduler.step()
            gmm_scheduler.step()
            train_rep_scheduler.step()

        # Metrics (on one representative miRNA feature, NaN-masked)
        with torch.inference_mode():
            if scaling_type == 'mean':
                scaling = torch.nanmean(train_loader.dataset.mirna_data, axis=1)
            elif scaling_type == 'max':
                scaling = torch.nanmax(train_loader.dataset.mirna_data, axis=1).values
            elif scaling_type == 'sum':
                scaling = torch.nansum(train_loader.dataset.mirna_data, axis=1)

            z_covariates_full = {name: dgd.train_rep_covariates[name]() for name in covariate_names}
            mirna_recon, _ = dgd.forward(dgd.train_rep(), z_covariates_full)
            mirna_recon = mirna_recon * scaling.unsqueeze(1).to(device)
            mirna_data_full = train_loader.dataset.mirna_data.to(device)

            r2, spearman, pearson = _masked_corr_metrics(mirna_recon[:, subset], mirna_data_full[:, subset])
            loss_tab["train_r2"][-1] += r2.item()
            loss_tab["train_spearman"][-1] += spearman.item()
            loss_tab["train_pearson"][-1] += pearson.item()

        loss_tab["train_recon_mirna"][-1] /= tlen_mirna
        loss_tab["train_recon_mrna"][-1] /= tlen_mrna
        loss_tab["train_gmm"][-1] /= tlen_gmm
        for name in covariate_names:
            loss_tab[f"train_gmm_{name}"][-1] /= tlen_gmm_covar[name]
        loss_tab["train_loss"][-1] = (
            loss_tab["train_recon_mirna"][-1] + loss_tab["train_recon_mrna"][-1] + loss_tab["train_gmm"][-1]
            + sum(loss_tab[f"train_gmm_{name}"][-1] for name in covariate_names)
        )

        # Validation step
        loss_tab["test_loss"].append(0.)
        loss_tab["test_recon_mrna"].append(0.)
        loss_tab["test_recon_mirna"].append(0.)
        loss_tab["test_gmm"].append(0.)
        loss_tab["test_r2"].append(0.)
        loss_tab["test_spearman"].append(0.)
        loss_tab["test_pearson"].append(0.)
        for name in covariate_names:
            loss_tab[f"test_gmm_{name}"].append(0.)

        val_rep_optimizer.zero_grad()
        for opt in val_rep_covar_optimizers.values():
            opt.zero_grad()
        dgd.eval()
        for (mrna_data, mirna_data, lib_mrna, lib_mirna, index, labels) in validation_loader:
            z_covariates = {name: dgd.val_rep_covariates[name](index) for name in covariate_names}
            covariate_labels = {name: labels[name].to(device) for name in covariate_names}

            mirna_recon_loss, mrna_recon_loss, gmm_loss, gmm_covar_losses = dgd.forward_and_loss(
                z_rep=dgd.val_rep(index),
                z_covariates=z_covariates,
                covariate_labels=covariate_labels,
                target=[mirna_data.to(device), mrna_data.to(device)],
                scale=[lib_mirna.unsqueeze(1).to(device), lib_mrna.unsqueeze(1).to(device)],
                gmm_loss=gmm_loss_flag,
                reduction=reduction_type,
                type="combined",
                beta=beta,
            )
            loss_tab["test_recon_mirna"][-1] += mirna_recon_loss.item()
            loss_tab["test_recon_mrna"][-1] += mrna_recon_loss.item()
            loss_tab["test_gmm"][-1] += gmm_loss.item()
            for name in covariate_names:
                loss_tab[f"test_gmm_{name}"][-1] += gmm_covar_losses[name].item()

            # only mRNA drives the validation representation, matching train_midgd
            loss = mrna_recon_loss + gmm_loss + sum(gmm_covar_losses.values())
            loss.backward()
        val_rep_optimizer.step()
        for opt in val_rep_covar_optimizers.values():
            opt.step()

        if scheduler['type'] in ("step", "exponential"):
            val_rep_scheduler.step()

        with torch.inference_mode():
            if scaling_type == 'mean':
                scaling = torch.nanmean(validation_loader.dataset.mirna_data, axis=1)
            elif scaling_type == 'max':
                scaling = torch.nanmax(validation_loader.dataset.mirna_data, axis=1).values
            elif scaling_type == 'sum':
                scaling = torch.nansum(validation_loader.dataset.mirna_data, axis=1)

            z_covariates_full = {name: dgd.val_rep_covariates[name]() for name in covariate_names}
            mirna_recon, _ = dgd.forward(dgd.val_rep(), z_covariates_full)
            mirna_recon = mirna_recon * scaling.unsqueeze(1).to(device)
            mirna_data_full = validation_loader.dataset.mirna_data.to(device)

            r2, spearman, pearson = _masked_corr_metrics(mirna_recon[:, subset], mirna_data_full[:, subset])
            loss_tab["test_r2"][-1] += r2.item()
            loss_tab["test_spearman"][-1] += spearman.item()
            loss_tab["test_pearson"][-1] += pearson.item()

        loss_tab["test_recon_mirna"][-1] /= vlen_mirna
        loss_tab["test_recon_mrna"][-1] /= vlen_mrna
        loss_tab["test_gmm"][-1] /= vlen_gmm
        for name in covariate_names:
            loss_tab[f"test_gmm_{name}"][-1] /= vlen_gmm_covar[name]
        loss_tab["test_loss"][-1] = (
            loss_tab["test_recon_mrna"][-1] + loss_tab["test_recon_mirna"][-1] + loss_tab["test_gmm"][-1]
            + sum(loss_tab[f"test_gmm_{name}"][-1] for name in covariate_names)
        )

        if pr >= 0 and (epoch) % pr == 0:
            print(epoch, f"beta: {beta:.4f}",
                  f"train_loss: {loss_tab['train_loss'][-1]}",
                  f"train_recon_mirna: {loss_tab['train_recon_mirna'][-1]}",
                  f"train_recon_mrna: {loss_tab['train_recon_mrna'][-1]}",
                  f"train_gmm: {loss_tab['train_gmm'][-1]}",
                  *[f"train_gmm_{name}: {loss_tab[f'train_gmm_{name}'][-1]}" for name in covariate_names])
            print(epoch,
                  f"test_loss: {loss_tab['test_loss'][-1]}",
                  f"test_recon_mirna: {loss_tab['test_recon_mirna'][-1]}",
                  f"test_recon_mrna: {loss_tab['test_recon_mrna'][-1]}",
                  f"test_gmm: {loss_tab['test_gmm'][-1]}",
                  *[f"test_gmm_{name}: {loss_tab[f'test_gmm_{name}'][-1]}" for name in covariate_names])

        if is_plot and plot >= 0 and (epoch) % plot == 0:
            rep_train, means_train, samples_train = dgd.get_latent_space_values("train", 3000)
            for name in covariate_names:
                labels_train = train_loader.dataset.raw_labels(name)
                color_mapping = color_mappings.get(name) or auto_color_mapping(labels_train)
                plot_latent_space(rep_train, means_train, samples_train, labels_train,
                                   color_mapping, epoch=epoch, dataset=f"Train (biological, colored by {name})")

                rep_covar, means_covar, samples_covar = dgd.get_covariate_latent_space_values(name, "train", 3000)
                plot_latent_space(rep_covar, means_covar, samples_covar, labels_train,
                                   color_mapping, epoch=epoch, dataset=f"Train (covariate '{name}')")

            for name in plot_bio_labels:
                if not train_loader.dataset.has_labels(name):
                    continue
                labels_train = train_loader.dataset.raw_labels(name)
                color_mapping = color_mappings.get(name) or auto_color_mapping(labels_train)
                plot_latent_space(rep_train, means_train, samples_train, labels_train,
                                   color_mapping, epoch=epoch, dataset=f"Train (biological, colored by {name})")

        if wandb_log:
            log = {
                "fold": fold, "epoch": epoch, "beta": beta,
                "train_loss": loss_tab["train_loss"][-1],
                "train_recon_mrna": loss_tab["train_recon_mrna"][-1],
                "train_recon_mirna": loss_tab["train_recon_mirna"][-1],
                "train_gmm": loss_tab["train_gmm"][-1],
                "train_r2": loss_tab["train_r2"][-1],
                "train_spearman": loss_tab["train_spearman"][-1],
                "train_pearson": loss_tab["train_pearson"][-1],
                "test_loss": loss_tab["test_loss"][-1],
                "test_recon_mrna": loss_tab["test_recon_mrna"][-1],
                "test_recon_mirna": loss_tab["test_recon_mirna"][-1],
                "test_gmm": loss_tab["test_gmm"][-1],
                "test_r2": loss_tab["test_r2"][-1],
                "test_spearman": loss_tab["test_spearman"][-1],
                "test_pearson": loss_tab["test_pearson"][-1],
            }
            for name in covariate_names:
                log[f"train_gmm_{name}"] = loss_tab[f"train_gmm_{name}"][-1]
                log[f"test_gmm_{name}"] = loss_tab[f"test_gmm_{name}"][-1]
            wandb.log(log)

        # Early stopping
        if epoch > 100:
            if early_stopping:
                current_loss = loss_tab["test_recon_mrna"][-1] + loss_tab["test_recon_mirna"][-1]
                if current_loss < best_loss:
                    best_loss = current_loss
                    best_epoch = epoch
                    checkpoint = dgd
                elif epoch - best_epoch > early_stopping:
                    print(f"Early stopped training at epoch {epoch} with loss {best_loss}")
                    dgd = checkpoint
                    break

    return loss_tab
