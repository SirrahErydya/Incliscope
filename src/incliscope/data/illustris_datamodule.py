from . import RawIllustrisDataset, PresavedIllustrisDataset
from lightning.pytorch.cli import LightningDataModule
from torch.utils.data import DataLoader, random_split, ConcatDataset
import numpy as np


class IllustrisDataModule(LightningDataModule):
    """
    PyTorch Lightning Wrapper Class for our Illustris Datasets
    """
    def __init__(self,
                 batch_size : int,
                 num_workers : int,
                 training_path : str,
                 validation_path : str,
                 test_path : str,
                 test_batch_size : int = 1,
                 img_size : int = 128,
                 train_limit=np.inf,
                 test_limit=np.inf):
        super().__init__()
        self.batch_size = batch_size
        self.test_batch_size = test_batch_size
        self.num_workers = num_workers

        # Data set parameters
        self.training_path = training_path
        self.validation_path = validation_path
        self.test_path = test_path
        self.img_size = img_size
        self.train_limit = train_limit
        self.test_limit = test_limit



    def setup(self, stage : str):
        if stage == 'fit':
            self.training_set = PresavedIllustrisDataset(self.training_path, self.img_size, self.train_limit)
            self.validation_set = PresavedIllustrisDataset(self.validation_path, self.img_size)

        if stage == 'test':
            self.test_set = PresavedIllustrisDataset(self.test_path, self.img_size, self.test_limit)

    def train_dataloader(self):
        return DataLoader(
            self.training_set,
            batch_size=self.batch_size,
            shuffle=True,
            num_workers=self.num_workers,
            pin_memory=True,
            persistent_workers=True
        )

    def val_dataloader(self):
        return DataLoader(
            self.validation_set,
            batch_size=self.batch_size,
            shuffle=False,
            num_workers=self.num_workers,
            pin_memory=True,
            persistent_workers=True
        )

    def test_dataloader(self):
        return DataLoader(
            self.test_set,
            batch_size=self.test_batch_size,
            shuffle=False,
            num_workers=self.num_workers,
            persistent_workers=True
        )


