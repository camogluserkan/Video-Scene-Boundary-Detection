import os
import glob

import torch
import h5py
import numpy as np


class OSG_VSD_DATASET(torch.utils.data.Dataset):
    def __init__(self, path_to_h5, device):
        self.path_to_h5 = path_to_h5
        self.device = device
        # Look for both .h5 and .hdf5
        self.h5s = glob.glob(os.path.join(path_to_h5, "*.h5")) + glob.glob(os.path.join(path_to_h5, "*.hdf5"))
        # Filter out mean_std file if present
        self.h5s = sorted([f for f in self.h5s if "mean_std" not in f])

    def __len__(self):
        return len(self.h5s)

    def __getitem__(self, idx):
        try:
            # self.h5s contains full paths from glob
            data = h5py.File(self.h5s[idx], "r")

            x = torch.tensor(data["x"][:], dtype=torch.float, device=self.device)
            t = torch.tensor(data["t"][:], dtype=torch.float, device=self.device)
            return x, t
        except Exception as e:
            print(f"Error loading file {self.h5s[idx]}: {e}. Skipping/Using another file.")
            # Fallback to index 0 (assuming it is valid)
            # Or pick random valid
            return self.__getitem__((idx + 1) % len(self.h5s))


my_collate_err_msg_format = "default_collate: batch must contain tensors, numpy arrays, numbers, dicts or lists; found {}"


def my_collate(batch):
    r"""Puts each data field into a tensor with outer dimension batch size"""
    if isinstance(batch[0], tuple):
        return (my_collate(samples) for samples in zip(*batch))

    if not isinstance(batch[0], torch.Tensor):
        raise TypeError(my_collate_err_msg_format.format(type(batch[0])))

    return torch.nn.utils.rnn.pad_sequence(batch, batch_first=True, padding_value=-1)
