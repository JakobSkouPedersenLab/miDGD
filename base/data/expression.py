import torch
from torch.utils.data import Dataset
import numpy as np


class GeneExpressionDataset(Dataset):
    '''
    Minimal gene expression dataset for miDGD: only needs mRNA and miRNA
    expression matrices (samples x features), nothing else. No fixed
    annotation schema is required to use miDGD.

    Arbitrary per-sample labels (e.g. a "cohort"/batch covariate,
    cancer_type, cell_line, ...) can optionally be attached afterwards with
    `add_labels` - each is independently integer-encoded and returned as a
    dict from `__getitem__` (empty if none were ever added).
    '''

    def __init__(self, mrna_data, mirna_data, scaling_type='mean'):
        '''
        Args:
            mrna_data: pandas dataframe containing mRNA input data (samples x genes)
            mirna_data: pandas dataframe containing miRNA input data (samples x miRNAs)
            scaling_type: type of library-size scaling to apply ('mean', 'max', or 'sum')
        '''
        self.scaling_type = scaling_type
        self.sample_ids = mrna_data.index.values

        self.mrna_data = torch.tensor(mrna_data.values).float()
        self.mirna_data = torch.tensor(mirna_data.values).float()

        self._labels = {}

    def add_labels(self, name, values, categories=None):
        '''
        Attach an arbitrary array of per-sample labels under `name`.
        `values` must have one entry per sample, in the same row order as
        the dataset. Labels are integer-encoded internally; the original
        values can be recovered with `label_categories`/`get_original_labels`.

        Pass `categories` explicitly (e.g. `train_dataset.label_categories(name)`)
        when building a val/test/eval dataset that must share the exact same
        category -> integer mapping as another dataset (e.g. so covariate
        class indices line up with a model's GaussianMixtureSupervised).
        Otherwise categories default to `sorted(set(values))`.
        '''
        values = np.asarray(values)
        if len(values) != self.__len__():
            raise ValueError(
                f"labels for '{name}' have {len(values)} entries, expected {self.__len__()}")
        if categories is None:
            categories = sorted(set(values))
        else:
            missing = set(values) - set(categories)
            if missing:
                raise ValueError(f"values for '{name}' contain categories not in the given list: {missing}")
        cat_to_idx = {c: i for i, c in enumerate(categories)}
        self._labels[name] = {
            "values": np.array([cat_to_idx[v] for v in values]),
            "raw_values": values,
            "categories": categories,
        }

    def has_labels(self, name):
        return name in self._labels

    def n_classes(self, name):
        return len(self._labels[name]["categories"])

    def label_categories(self, name):
        return self._labels[name]["categories"]

    def get_original_labels(self, name, indices):
        categories = self._labels[name]["categories"]
        return [categories[int(i)] for i in indices]

    def raw_labels(self, name):
        '''Original (pre-encoding) per-sample label values for `name`.'''
        return self._labels[name]["raw_values"]

    def __len__(self):
        return self.mrna_data.shape[0]

    def __getitem__(self, idx):
        if idx is None:
            idx = np.arange(self.__len__())
        mrna_expression = self.mrna_data[idx, :]
        mirna_expression = self.mirna_data[idx, :]

        if self.scaling_type == 'mean':
            mrna_lib = torch.nanmean(mrna_expression, dim=-1)
            mirna_lib = torch.nanmean(mirna_expression, dim=-1)
        elif self.scaling_type == 'max':
            mrna_lib = torch.nanmax(mrna_expression, dim=-1).values
            mirna_lib = torch.nanmax(mirna_expression, dim=-1).values
        elif self.scaling_type == 'sum':
            mrna_lib = torch.nansum(mrna_expression, dim=-1)
            mirna_lib = torch.nansum(mirna_expression, dim=-1)
        else:
            raise ValueError(
                "scaling_type must be one of 'mean', 'max', or 'sum'")

        labels = {name: info["values"][idx] for name, info in self._labels.items()}

        return mrna_expression, mirna_expression, mrna_lib, mirna_lib, idx, labels
