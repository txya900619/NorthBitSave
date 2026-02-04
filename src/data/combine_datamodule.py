import os
from glob import glob
from typing import Any, Dict, Optional, Tuple

import torch
from lightning import LightningDataModule
from torch import Tensor
from torch.utils.data import DataLoader, Dataset, random_split
from torchvision.io import ImageReadMode, read_image
from torchvision.transforms.v2 import RandomCrop


class CombineDataset(Dataset):
    def __init__(self, image_input_list: list[str]):
        self.image_input_list = image_input_list

    def __getitem__(self, index) -> Tuple[Tensor, Tensor, Tensor, Tensor]:
        return read_image(self.image_input_list[index], mode=ImageReadMode.RGB)

    def __len__(self) -> int:
        return len(self.image_input_list)


class CombineDataModule(LightningDataModule):
    """Combine DIV2K and Flickr2K datasets."""

    def __init__(
        self,
        DIV2K_train_dir: str,
        DIV2K_valid_dir: str,
        flickr2K_dir: str,
        train_val_test_split: Tuple[float, float, float] = [0.8, 0.1, 0.1],
        batch_size: int = 64,
        num_workers: int = 0,
        pin_memory: bool = False,
    ) -> None:
        super().__init__()

        self.save_hyperparameters(logger=False)

        self.DIV2K_train_dir = DIV2K_train_dir
        self.DIV2K_valid_dir = DIV2K_valid_dir
        self.flickr2K_dir = flickr2K_dir
        self.train_val_test_split = train_val_test_split
        self.batch_size = batch_size
        self.num_workers = num_workers
        self.pin_memory = pin_memory

        self.data_train: Optional[Dataset] = None
        self.data_val: Optional[Dataset] = None
        self.data_test: Optional[Dataset] = None

    def prepare_data(self) -> None:
        pass

    def setup(self, stage: str) -> None:
        if not self.data_train and not self.data_val and not self.data_test:
            div2k_train_image_list = glob(os.path.join(self.DIV2K_train_dir, "*.png"))
            div2k_test_image_list = glob(os.path.join(self.DIV2K_valid_dir, "*.png"))
            flickr2k_image_list = glob(os.path.join(self.flickr2K_dir, "*.png"))

            train_image_list, val_image_list, test_image_list = [], [], []

            div2k_train_image_list, div2k_valid_image_list = random_split(
                div2k_train_image_list, [0.9, 0.1]
            )
            train_image_list += list(div2k_train_image_list)
            val_image_list += list(div2k_valid_image_list)
            test_image_list += list(div2k_test_image_list)

            (
                flickr2k_train_image_list,
                flickr2k_valid_image_list,
                flickr2k_test_image_list,
            ) = random_split(flickr2k_image_list, self.train_val_test_split)
            train_image_list += list(flickr2k_train_image_list)
            val_image_list += list(flickr2k_valid_image_list)
            test_image_list += list(flickr2k_test_image_list)

            self.data_train = CombineDataset(train_image_list)
            self.data_val = CombineDataset(val_image_list)
            self.data_test = CombineDataset(test_image_list)
            print(
                f"Train: {len(self.data_train)}, Val: {len(self.data_val)}, Test: {len(self.data_test)}"
            )

    def collate_fn(self, batch: list[Tensor]) -> Tensor:
        # random crop to minimum size
        min_height = min([img.shape[1] for img in batch])
        min_width = min([img.shape[2] for img in batch])
        crop_transform = RandomCrop((min_height, min_width))
        batch = [crop_transform(img) for img in batch]

        return torch.stack(batch)

    def train_dataloader(self) -> DataLoader:
        return DataLoader(
            dataset=self.data_train,
            batch_size=self.batch_size,
            num_workers=self.num_workers,
            pin_memory=self.pin_memory,
            prefetch_factor=2,
            shuffle=True,
            collate_fn=self.collate_fn,
        )

    def val_dataloader(self) -> DataLoader:
        return DataLoader(
            dataset=self.data_val,
            batch_size=self.batch_size,
            num_workers=self.num_workers,
            pin_memory=self.pin_memory,
            prefetch_factor=2,
            shuffle=False,
            collate_fn=self.collate_fn,
        )

    def test_dataloader(self) -> DataLoader:
        return DataLoader(
            dataset=self.data_test,
            batch_size=self.batch_size,
            num_workers=self.num_workers,
            pin_memory=self.pin_memory,
            prefetch_factor=2,
            shuffle=False,
            collate_fn=self.collate_fn,
        )

    def teardown(self, stage: Optional[str] = None) -> None:
        """Clean up after fit or test."""
        pass

    def state_dict(self):
        """Extra things to save to checkpoint."""
        return {}

    def load_state_dict(self, state_dict: Dict[str, Any]) -> None:
        """Things to do when loading checkpoint."""
        pass


if __name__ == "__main__":
    _ = CombineDataModule()
