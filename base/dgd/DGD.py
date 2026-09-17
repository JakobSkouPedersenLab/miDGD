from base.dgd.latent import GaussianMixture, GaussianMixtureSupervised
import torch.nn as nn
import torch

class DGD(nn.Module):
    def __init__(self, decoder, n_mix, rep_dim, gmm_spec={}, is_supervised=False, comp_per_class = 2):
        super(DGD, self).__init__()
        self.decoder = decoder
        self.rep_dim = rep_dim      # Dimension of representation

        self.gmm = GaussianMixture(n_mix, rep_dim, **gmm_spec, covariance_type="diagonal")
        self.train_rep = None
        self.val_rep = None
        self.test_rep = None

    def forward(self, z):
        return self.decoder(z)

    def loss(self, z, y, target, scale, gmm_loss=True, reduction="sum", type="combined"):
        if type == "combined":  # Both mRNA and miRNA data are passed
            self.dec_loss_mirna, self.dec_loss_mrna = self.decoder.loss(
                y, target, scale, reduction=reduction, type=type)
        elif type == "mrna" or type == "mirna":  
            self.dec_loss = self.decoder.loss(
                y, target, scale, mod_id="single", reduction=reduction, type=type)
        elif type == "midgd":
            self.dec_loss = self.decoder.loss(
                y[1], target[1], scale[1], mod_id="mrna", reduction=reduction, type=type)
        elif type == "switch":
            self.dec_loss = self.decoder.loss(
                y[0], target[0], scale[0], mod_id="mirna", reduction=reduction, type=type)
            
        if not gmm_loss:
            if type == "combined":
                return self.dec_loss_mirna, self.dec_loss_mrna, None
            else:
                return self.dec_loss, None
        else:
            self.gmm_loss = self.gmm(z)
            if reduction == "mean":
                self.gmm_loss = self.gmm_loss.mean()
            elif reduction == "sum":
                self.gmm_loss = self.gmm_loss.sum()

            if type == "combined":
                return self.dec_loss_mirna, self.dec_loss_mrna, self.gmm_loss
            else:
                return self.dec_loss, self.gmm_loss

    def forward_and_loss(self, z, target, scale, gmm_loss=True, reduction="sum", type="combined"):
        y = self.decoder(z)

        return self.loss(z, y, target, scale, gmm_loss, reduction, type)

    def get_representations(self, type="train"):
        if type == "train":
            return self.train_rep.z.detach().cpu().numpy()
        elif type == "val":
            return self.val_rep.z.detach().cpu().numpy()
        elif type == "test":
            return self.test_rep.z.detach().cpu().numpy()

    def get_gmm_means(self):
        return self.gmm.mean.detach().cpu().numpy()

    def get_latent_space_values(self, rep_type="train", n_samples=1000):
        # get representations
        if rep_type == "train":
            rep = self.train_rep.z.clone().detach().cpu().numpy()
        elif rep_type == "val":
            rep = self.val_rep.z.clone().detach().cpu().numpy()
        elif rep_type == "test":
            rep = self.test_rep.z.clone().detach().cpu().numpy()

        # get gmm means
        gmm_means = self.gmm.mean.clone().detach().cpu().numpy()

        # get some gmm samples
        gmm_samples = self.gmm.sample(n_samples).detach().cpu().numpy()

        return rep, gmm_means, gmm_samples
    
class SupervisedDGD(DGD):
    def __init__(self, 
                 decoder, 
                 n_mix, 
                 rep_dim, 
                 gmm_spec={}, 
                 comp_per_class = 2):
        super(SupervisedDGD, self).__init__(decoder, n_mix, rep_dim, gmm_spec=gmm_spec, comp_per_class=comp_per_class)
        self.gmm = GaussianMixtureSupervised(n_mix, comp_per_class, rep_dim, **gmm_spec, covariance_type="diagonal")
    
    def loss(self, z, y, target, scale, gmm_loss=True, reduction="sum", type="combined", label=None):
        if type == "combined":  # Both mRNA and miRNA data are passed
            self.dec_loss_mirna, self.dec_loss_mrna = self.decoder.loss(
                y, target, scale, reduction=reduction, type=type)
        elif type == "mrna" or type == "mirna":  
            self.dec_loss = self.decoder.loss(
                y, target, scale, mod_id="single", reduction=reduction, type=type)
        elif type == "midgd":
            self.dec_loss = self.decoder.loss(
                y[1], target[1], scale[1], mod_id="mrna", reduction=reduction, type=type)
        elif type == "switch":
            self.dec_loss = self.decoder.loss(
                y[0], target[0], scale[0], mod_id="mirna", reduction=reduction, type=type)
            
        if not gmm_loss:
            if type == "combined":
                return self.dec_loss_mirna, self.dec_loss_mrna, None
            else:
                return self.dec_loss, None
        else:
            self.gmm_loss = self.gmm(z, label)
            if reduction == "mean":
                self.gmm_loss = self.gmm_loss.mean()
            elif reduction == "sum":
                self.gmm_loss = self.gmm_loss.sum()

            if type == "combined":
                return self.dec_loss_mirna, self.dec_loss_mrna, self.gmm_loss
            else:
                return self.dec_loss, self.gmm_loss
    
    def forward_and_loss(self, z, target, scale, gmm_loss=True, reduction="sum", type="combined", label=None):
        y = self.decoder(z)

        return self.loss(z, y, target, scale, gmm_loss, reduction, type, label)


class CovariateDGD(DGD):
    """
    DGD extended with one or more covariate representations for batch-effect
    correction (multiDGD-style). Each covariate (e.g. "cohort") gets its own
    small representation, modeled by a GaussianMixtureSupervised prior with
    one Gaussian per covariate category. The covariate representations are
    concatenated with the main biological representation before decoding, so
    the decoder can absorb covariate-driven variation while the biological
    representation stays comparable across covariate categories.

    covariate_specs: dict mapping covariate name -> {
        "n_classes": int, "rep_dim": int,
        "comp_per_class": int (default 1), "gmm_spec": dict (default {})
    }
    """

    def __init__(self, decoder, n_mix, rep_dim, covariate_specs, gmm_spec={}):
        super(CovariateDGD, self).__init__(
            decoder=decoder, n_mix=n_mix, rep_dim=rep_dim, gmm_spec=gmm_spec
        )
        self.covariate_names = list(covariate_specs.keys())
        self.covariate_dims = {name: spec["rep_dim"] for name, spec in covariate_specs.items()}
        self.gmm_covariates = nn.ModuleDict({
            name: GaussianMixtureSupervised(
                spec["n_classes"], spec.get("comp_per_class", 1), spec["rep_dim"],
                **spec.get("gmm_spec", {}), covariance_type="diagonal",
            )
            for name, spec in covariate_specs.items()
        })
        self.train_rep_covariates = None
        self.val_rep_covariates = None
        self.test_rep_covariates = None

    def _concat(self, z_rep, z_covariates):
        return torch.cat([z_rep] + [z_covariates[name] for name in self.covariate_names], dim=1)

    def forward(self, z_rep, z_covariates):
        return self.decoder(self._concat(z_rep, z_covariates))

    def loss(self, z_rep, z_covariates, covariate_labels, y, target, scale,
             gmm_loss=True, reduction="sum", type="combined", beta=1.0):
        if type == "combined":  # Both mRNA and miRNA data are passed
            self.dec_loss_mirna, self.dec_loss_mrna = self.decoder.loss(
                y, target, scale, reduction=reduction, type=type)
        elif type == "mrna" or type == "mirna":
            self.dec_loss = self.decoder.loss(
                y, target, scale, mod_id="single", reduction=reduction, type=type)
        elif type == "midgd":
            self.dec_loss = self.decoder.loss(
                y[1], target[1], scale[1], mod_id="mrna", reduction=reduction, type=type)
        elif type == "switch":
            self.dec_loss = self.decoder.loss(
                y[0], target[0], scale[0], mod_id="mirna", reduction=reduction, type=type)

        if not gmm_loss:
            if type == "combined":
                return self.dec_loss_mirna, self.dec_loss_mrna, None, {}
            else:
                return self.dec_loss, None, {}
        else:
            self.gmm_loss = self.gmm(z_rep)
            self.gmm_covariate_losses = {
                name: self.gmm_covariates[name](z_covariates[name], covariate_labels[name])
                for name in self.covariate_names
            }

            if reduction == "mean":
                self.gmm_loss = self.gmm_loss.mean()
                self.gmm_covariate_losses = {k: v.mean() for k, v in self.gmm_covariate_losses.items()}
            elif reduction == "sum":
                self.gmm_loss = self.gmm_loss.sum()
                self.gmm_covariate_losses = {k: v.sum() for k, v in self.gmm_covariate_losses.items()}

            self.gmm_loss = beta * self.gmm_loss
            self.gmm_covariate_losses = {k: beta * v for k, v in self.gmm_covariate_losses.items()}

            if type == "combined":
                return self.dec_loss_mirna, self.dec_loss_mrna, self.gmm_loss, self.gmm_covariate_losses
            else:
                return self.dec_loss, self.gmm_loss, self.gmm_covariate_losses

    def forward_and_loss(self, z_rep, z_covariates, covariate_labels, target, scale,
                          gmm_loss=True, reduction="sum", type="combined", beta=1.0):
        y = self.forward(z_rep, z_covariates)
        return self.loss(z_rep, z_covariates, covariate_labels, y, target, scale,
                          gmm_loss, reduction, type, beta)

    def covariate_class_mean(self, name, class_idx):
        """Mean representation for one category of covariate `name`, averaged
        over its `comp_per_class` mixture components."""
        gmm = self.gmm_covariates[name]
        means = gmm.mean.view(gmm.Nclass, gmm.Ncpc, -1)
        return means[class_idx].mean(dim=0)

    def covariate_prior_mean(self, name):
        """Mean representation for covariate `name` averaged over ALL its
        categories — a neutral stand-in used for a category never seen
        during training (e.g. a new cohort at inference time)."""
        gmm = self.gmm_covariates[name]
        return gmm.mean.view(gmm.Nclass, gmm.Ncpc, -1).mean(dim=(0, 1))

    def get_representations_covar(self, name, type="train"):
        reps = getattr(self, f"{type}_rep_covariates")
        return reps[name].z.detach().cpu().numpy()

    def get_gmm_covariate_means(self, name):
        return self.gmm_covariates[name].mean.detach().cpu().numpy()

    def get_covariate_latent_space_values(self, name, rep_type="train", n_samples=1000):
        reps = getattr(self, f"{rep_type}_rep_covariates")
        rep = reps[name].z.clone().detach().cpu().numpy()

        gmm = self.gmm_covariates[name]
        gmm_means = gmm.mean.clone().detach().cpu().numpy()
        gmm_samples = gmm.sample(n_samples).detach().cpu().numpy()

        return rep, gmm_means, gmm_samples