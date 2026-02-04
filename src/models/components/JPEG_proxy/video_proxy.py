import math

import torch
import torch.nn.functional as F
import torchvision
from einops import rearrange
from oflibpytorch import Flow
from torch import Tensor, nn

from src.models.components.utils import derive_inter_vs_intra_mask


# source: https://discuss.pytorch.org/t/tf-extract-image-patches-in-pytorch/43837/9
def extract_image_patches(x, kernel, device, stride=1, dilation=1):
    # Do TF 'SAME' Padding
    b, c, h, w = x.shape
    h2 = math.ceil(h / stride)
    w2 = math.ceil(w / stride)
    pad_row = (h2 - 1) * stride + (kernel - 1) * dilation + 1 - h
    pad_col = (w2 - 1) * stride + (kernel - 1) * dilation + 1 - w
    x = F.pad(x, (pad_row // 2, pad_row - pad_row // 2, pad_col // 2, pad_col - pad_col // 2))
    x.to(device)
    # Extract patches
    patches = x.unfold(2, kernel, stride).unfold(3, kernel, stride)
    patches.to(device)
    patches = patches.permute(0, 4, 5, 1, 2, 3).contiguous()
    patches.to(device)
    return patches.view(b, -1, patches.shape[-2], patches.shape[-1])


def preprocess_image(image):
    image = torchvision.transforms.v2.Resize((368, 496))(image)
    return image


class VideoProxy(nn.Module):
    def __init__(
        self,
        intra_compression_layer: nn.Module,
        qstep_init: float,
    ):
        super().__init__()

        self.intra_compression_layer = intra_compression_layer
        self.qstep_inter = nn.Parameter(torch.tensor(qstep_init))
        self.qstep_intra = nn.Parameter(torch.tensor(qstep_init))

    def compression_fn(self, x: Tensor) -> Tensor:
        return self.intra_compression_layer(x, input_qstep=self.qstep_intra)

    def forward(self, processed_y, optical_flow):
        # b f c h w, b f c h w
        frame_size = processed_y.shape[1]
        prev_compressed_y = rearrange(processed_y[:, 0, ...], "b c h w  -> b h w c")
        prev_compressed_y, rate = self.compression_fn(prev_compressed_y)
        prev_compressed_y = rearrange(prev_compressed_y, "b h w c -> b c h w")
        rate = rate.sum() / processed_y.shape.numel()

        total_rate = rate
        compressed_y_list = [prev_compressed_y]

        for i in range(1, frame_size):
            flow_class = Flow(optical_flow[:, i - 1, ...])
            warped_y = flow_class.apply(prev_compressed_y)

            # torchvision.utils.save_image(
            #     prev_compressed_y[1].detach().cpu() / 255, "prev_compressed_y.png"
            # )
            # torchvision.utils.save_image(
            #     processed_y[1, i, ...].detach().cpu() / 255, "current_y.png"
            # )
            # torchvision.utils.save_image(warped_y[1].detach().cpu() / 255, "warp_y.png")

            # exit()

            _, compensated_bottleneck = derive_inter_vs_intra_mask(
                processed_y[:, i, ...], warped_y, compression_fn=self.compression_fn
            )
            bottleneck = prev_compressed_y - compensated_bottleneck
            bottleneck += 128

            bottleneck = rearrange(bottleneck, "b c h w -> b h w c")
            compressed_bottleneck, rate = self.intra_compression_layer(
                bottleneck, self.qstep_inter, image_max=255
            )
            compressed_bottleneck = rearrange(compressed_bottleneck, "b h w c -> b c h w")

            total_rate += rate.sum() / processed_y.shape.numel()
            compressed_bottleneck -= 128

            compressed_bottleneck += compensated_bottleneck

            prev_compressed_y = compressed_bottleneck
            compressed_y_list.append(compressed_bottleneck)

        compressed_y_list = torch.stack(compressed_y_list, dim=1)
        return compressed_y_list, total_rate
