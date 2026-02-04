from itertools import chain
from typing import Tuple

import torch
import wandb
from einops import rearrange
from lightning import LightningModule
from torch import Tensor
from torchmetrics import MaxMetric, MeanMetric
from torchvision.transforms.v2 import Compose
from transformers import AutoImageProcessor, PreTrainedModel
from vmaf_torch import VMAF

from src.data.components.transforms import rgb_to_ycbcr
from src.models.components.JPEG_proxy.encode_decode_intra import EncodeDecodeIntra


def to_255(x: Tensor) -> Tensor:
    # Scale the tensor to the range [0, 255] for uint8 representation
    return x.mul(torch.iinfo(torch.uint8).max + 1.0 - 1e-3)


class BitSaveLitModule(LightningModule):
    """A LightningModule organizes your PyTorch code into 6 sections:

        - Initialization (__init__)
        - Train Loop (training_step)
        - Validation loop (validation_step)
        - Test loop (test_step)
        - Prediction Loop (predict_step)
        - Optimizers and LR Schedulers (configure_optimizers)

    Docs:
        https://lightning.ai/docs/pytorch/latest/common/lightning_module.html
    """

    def __init__(
        self,
        net: torch.nn.Module,
        augmentation: Compose,
        optimizer: torch.optim.Optimizer,
        vmaf_weight: float,
        rate_weight: float,
        un_compressed_weight: float,
        proxy: torch.nn.Module = None,
        clip_model: PreTrainedModel = None,
        clip_image_processor: AutoImageProcessor = None,
    ):
        super().__init__()

        self._strict_loading = False

        # this line allows to access init params with 'self.hparams' attribute
        # also ensures init params will be stored in ckpt
        self.save_hyperparameters(logger=False)

        if proxy is None:
            proxy = EncodeDecodeIntra()

        self.net = net
        self.proxy = proxy
        self.augmentation = augmentation
        self.rate_weight = rate_weight
        self.un_compressed_weight = un_compressed_weight
        self.vmaf_weight = vmaf_weight
        self.clip_model = clip_model
        self.clip_image_processor = clip_image_processor

        for param in self.clip_model.parameters():
            param.requires_grad = False
        self.clip_model.eval()

        self.vmaf = VMAF(enable_motion=False, temporal_pooling=True, NEG=True)
        self.vmaf.compile()

        # loss function
        self.l1_loss = torch.nn.L1Loss()

        # for averaging loss across batches
        self.train_loss = MeanMetric()
        self.train_l1_loss = MeanMetric()
        self.train_un_compressed_l1_loss = MeanMetric()
        self.train_vmaf = MeanMetric()
        self.train_rate = MeanMetric()

        self.val_loss = MeanMetric()
        self.val_l1_loss = MeanMetric()
        self.val_un_compressed_l1_loss = MeanMetric()
        self.val_vmaf = MeanMetric()
        self.val_rate = MeanMetric()

        self.test_vmaf = MeanMetric()

        # for tracking best so far validation accuracy
        self.val_vmaf_best = MaxMetric()

    def process_batch(self, batch: Tensor):
        batch = self.augmentation(batch)  # maybe aug first then clip?
        image_for_clip = self.clip_image_processor(batch, return_tensors="pt", do_rescale=False)
        clip_features = self.clip_model(**image_for_clip, return_dict=True).pooler_output
        batch = rgb_to_ycbcr(batch)
        batch_y = batch[:, :1, ...]

        return batch_y, clip_features

    def forward(self, x: Tensor, clip_features: Tensor) -> Tensor:
        processed_y = self.net(x, clip_features)

        compressed_y = rearrange(processed_y, "b c h w -> b h w c")

        compressed_y = to_255(compressed_y)
        compressed_y, rate = self.proxy(compressed_y)
        rate = rate.sum() / x.shape.numel()
        compressed_y = compressed_y * (1.0 / torch.iinfo(torch.uint8).max)

        compressed_y = rearrange(compressed_y, "b h w c -> b c h w")

        return processed_y, compressed_y, rate

    def on_train_start(self):
        # by default lightning executes validation step sanity checks before training starts,
        # so it's worth to make sure validation metrics don't store results from these checks
        self.val_loss.reset()
        self.val_l1_loss.reset()
        self.val_un_compressed_l1_loss.reset()
        self.val_vmaf.reset()
        self.val_rate.reset()
        self.val_vmaf_best.reset()

    def model_step(self, original_y: Tuple[Tensor], clip_feature: Tensor) -> Tensor:
        processed_y, compressed_y, rate = self.forward(original_y, clip_feature)

        l1_loss = self.l1_loss(compressed_y, original_y)
        un_compressed_l1_loss = self.l1_loss(processed_y, original_y)
        vmaf_score = self.vmaf(to_255(original_y), to_255(compressed_y))
        vmaf_loss = 100 - vmaf_score
        loss = (
            l1_loss
            + self.rate_weight * rate
            + self.un_compressed_weight * un_compressed_l1_loss
            + self.vmaf_weight * vmaf_loss
        )
        return loss, l1_loss, un_compressed_l1_loss, rate, vmaf_score, compressed_y

    def on_train_epoch_start(self):
        optimizer = self.optimizers()
        optimizer.train()

    def training_step(self, batch: Tensor, batch_idx: int):
        original_y, clip_features = self.process_batch(batch)
        loss, l1_loss, un_compressed_l1_loss, rate, vmaf_score, _ = self.model_step(
            original_y, clip_features
        )

        # update and log metrics
        self.train_loss(loss)
        self.log("train/loss", self.train_loss, on_step=False, on_epoch=True, prog_bar=True)

        self.train_l1_loss(l1_loss)
        self.train_rate(rate)
        self.train_un_compressed_l1_loss(un_compressed_l1_loss)
        self.train_vmaf(vmaf_score)

        loss_dict = {
            "train/l1_loss": self.train_l1_loss,
            "train/rate": self.train_rate,
            "train/un_compressed_l1_loss": self.train_un_compressed_l1_loss,
            "train/vmaf": self.train_vmaf,
        }

        self.log_dict(
            loss_dict,
            on_step=False,
            on_epoch=True,
            prog_bar=False,
        )

        # return loss or backpropagation will fail
        return loss

    def on_train_epoch_end(self):
        pass

    def on_validation_epoch_start(self):
        optimizer = self.optimizers()
        optimizer.eval()

    def validation_step(self, batch: Tuple[Tensor, Tensor, Tensor, Tensor], batch_idx: int):
        original_y, clip_features = self.process_batch(batch)
        loss, l1_loss, un_compressed_l1_loss, rate, vmaf_score, compressed_y = self.model_step(
            original_y, clip_features
        )

        # update and log metrics
        self.val_loss(loss)
        self.log("val/loss", self.val_loss, on_step=False, on_epoch=True, prog_bar=True)

        self.val_l1_loss(l1_loss)
        self.val_un_compressed_l1_loss(un_compressed_l1_loss)
        self.val_rate(rate)
        self.val_vmaf(vmaf_score)

        loss_dict = {
            "val/l1_loss": self.val_l1_loss,
            "val/un_compressed_l1_loss": self.val_un_compressed_l1_loss,
            "val/rate": self.val_rate,
            "val/vmaf": self.val_vmaf,
        }

        self.log_dict(
            loss_dict,
            on_step=False,
            on_epoch=True,
            prog_bar=False,
        )

        if batch_idx == 0:
            self.logger.experiment.log(
                {
                    "val/y": [
                        wandb.Image(original_y[:10, ...], caption="Original Y"),
                        wandb.Image(compressed_y[:10, ...], caption="Compressed Y"),
                    ]
                }
            )

    def on_validation_epoch_end(self):
        loss = self.val_vmaf.compute()  # get current val acc
        self.val_vmaf_best(loss)  # update best so far val acc
        # log `val_acc_best` as a value through `.compute()` method, instead of as a metric object
        # otherwise metric would be reset by lightning after each epoch
        self.log("val/vmaf_best", self.val_vmaf_best.compute(), sync_dist=True, prog_bar=True)

    def test_step(self, batch: Tuple[Tensor, Tensor, Tensor, Tensor], batch_idx: int):
        original_y, clip_feature = self.process_batch(batch)

        loss, _, _, _, vmaf_score, _ = self.model_step(original_y, clip_feature)

        # update and log metrics
        self.test_vmaf(vmaf_score)
        self.log("test/loss", loss, on_step=False, on_epoch=True, prog_bar=True)
        self.log("test/vmaf", self.test_vmaf, on_step=False, on_epoch=True, prog_bar=True)

    def on_test_epoch_end(self):
        pass

    def setup(self, stage: str) -> None:
        """Lightning hook that is called at the beginning of fit (train + validate), validate,
        test, or predict.

        This is a good hook when you need to build models dynamically or adjust something about
        them. This hook is called on every process when using DDP.

        :param stage: Either `"fit"`, `"validate"`, `"test"`, or `"predict"`.
        """
        # if self.hparams.compile and stage == "fit":
        #     self.net = torch.compile(self.net)
        if stage == "fit":
            self.vmaf = torch.compile(self.vmaf)

    def configure_optimizers(self):
        """Choose what optimizers and learning-rate schedulers to use in your optimization.
        Normally you'd need one. But in the case of GANs or similar you might have multiple.

        Examples:
            https://lightning.ai/docs/pytorch/latest/common/lightning_module.html#configure-optimizers
        """
        optimizer = self.hparams.optimizer(
            params=chain(self.net.parameters(), self.proxy.parameters())
        )
        return optimizer


if __name__ == "__main__":
    _ = BitSaveLitModule(None, None, None)
