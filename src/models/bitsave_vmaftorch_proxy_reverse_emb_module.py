from typing import Tuple

import torch
from einops import rearrange
from lightning import LightningModule
from torch import Tensor, nn
from torchmetrics import MaxMetric, MeanMetric
from torchvision.transforms.v2 import Compose
from vmaf_torch import VMAF

from src.data.components.transforms import rgb_to_ycbcr
from src.models.components.JPEG_proxy.encode_decode_intra import EncodeDecodeIntra

CKPT_PATH = (
    "/home/wayne/NorthBitSave/logs/train/runs/2025-06-08_20-27-42/checkpoints/epoch_029.ckpt"
)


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
        proxy: torch.nn.Module = None,
    ):
        super().__init__()

        self._strict_loading = False

        # this line allows to access init params with 'self.hparams' attribute
        # also ensures init params will be stored in ckpt
        self.save_hyperparameters(logger=False)

        if proxy is None:
            proxy = EncodeDecodeIntra()

        self.net = net
        self.reverse_emb = nn.Parameter(torch.randn(1152))
        self.proxy = proxy
        self.augmentation = augmentation

        state_dict = torch.load(CKPT_PATH, weights_only=False, map_location=self.device)[
            "state_dict"
        ]
        net_state_dict = {
            k.replace("net.", "", 1): v for k, v in state_dict.items() if k.startswith("net.")
        }
        self.net.load_state_dict(net_state_dict)

        for param in self.net.parameters():
            param.requires_grad = False
        self.net.eval()

        proxy_state_dict = {
            k.replace("proxy.", "", 1): v for k, v in state_dict.items() if k.startswith("proxy.")
        }
        self.proxy.load_state_dict(proxy_state_dict)

        for param in self.proxy.parameters():
            param.requires_grad = False
        self.proxy.eval()

        del state_dict

        self.vmaf = VMAF(enable_motion=False, temporal_pooling=True, NEG=True)
        self.vmaf.compile()

        self.train_vmaf = MeanMetric()

        self.val_vmaf = MeanMetric()

        self.test_vmaf = MeanMetric()

        # for tracking best so far validation accuracy
        self.val_vmaf_best = MaxMetric()

    def process_batch(self, batch: Tensor):
        batch = self.augmentation(batch)  # maybe aug first then clip?

        clip_features = self.reverse_emb.unsqueeze(0).repeat(batch.shape[0], 1)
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
        self.val_vmaf.reset()
        self.val_vmaf_best.reset()

    def model_step(self, original_y: Tuple[Tensor], clip_feature: Tensor) -> Tensor:
        processed_y, compressed_y, rate = self.forward(original_y, clip_feature)
        vmaf_score = self.vmaf(to_255(original_y), to_255(compressed_y))

        return vmaf_score

    def on_train_epoch_start(self):
        optimizer = self.optimizers()
        optimizer.train()

    def training_step(self, batch: Tensor, batch_idx: int):
        original_y, clip_features = self.process_batch(batch)
        vmaf_score = self.model_step(original_y, clip_features)

        self.train_vmaf(vmaf_score)

        self.log("train/vmaf", self.train_vmaf, on_step=False, on_epoch=True, prog_bar=True)

        return vmaf_score

    def on_train_epoch_end(self):
        pass

    def on_validation_epoch_start(self):
        optimizer = self.optimizers()
        optimizer.eval()

    def validation_step(self, batch: Tuple[Tensor, Tensor, Tensor, Tensor], batch_idx: int):
        original_y, clip_features = self.process_batch(batch)
        vmaf_score = self.model_step(original_y, clip_features)

        # update and log metrics
        self.val_vmaf(vmaf_score)

        self.log("val/vmaf", self.val_vmaf, on_step=False, on_epoch=True, prog_bar=True)

        return vmaf_score

    def on_validation_epoch_end(self):
        loss = self.val_vmaf.compute()  # get current val acc
        self.val_vmaf_best(loss)  # update best so far val acc
        # log `val_acc_best` as a value through `.compute()` method, instead of as a metric object
        # otherwise metric would be reset by lightning after each epoch
        self.log("val/vmaf_best", self.val_vmaf_best.compute(), sync_dist=True, prog_bar=True)

    def test_step(self, batch: Tuple[Tensor, Tensor, Tensor, Tensor], batch_idx: int):
        original_y, clip_feature = self.process_batch(batch)

        vmaf_score = self.model_step(original_y, clip_feature)

        # update and log metrics
        self.test_vmaf(vmaf_score)
        self.log("test/vmaf", self.test_vmaf, on_step=False, on_epoch=True, prog_bar=True)
        return vmaf_score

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
        optimizer = self.hparams.optimizer(params=[self.reverse_emb])
        return optimizer


if __name__ == "__main__":
    _ = BitSaveLitModule(None, None, None)
