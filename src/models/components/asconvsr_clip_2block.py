import torch
from torch import Tensor, nn

from src.models.components.AsConvSR.Assembled_conv_clip import (
    ClipAssembledBlock,
    SimpleClipAssembledBlock,
)


class AsConvSR(nn.Module):
    def __init__(
        self,
        hidden_channels=32,
        E=3,
        temperature=30,
        ratio=4,
        global_residual=True,
    ):
        super().__init__()

        self.global_residual = global_residual

        self.pixelUnShuffle = nn.PixelUnshuffle(2)
        self.conv1 = nn.Conv2d(4, hidden_channels, kernel_size=3, stride=1, padding=1)
        self.assemble = ClipAssembledBlock(
            hidden_channels,
            hidden_channels,
            E=E,
            kernel_size=3,
            stride=1,
            padding=1,
            temperature=temperature,
            ratio=ratio,
            clip_hidden_channels=1152,  # 1152 from CLIP
        )
        self.assemble2 = ClipAssembledBlock(
            hidden_channels,
            hidden_channels,
            E=E,
            kernel_size=3,
            stride=1,
            padding=1,
            temperature=temperature,
            ratio=ratio,
            clip_hidden_channels=1152,  # 1152 from CLIP
        )
        self.conv2 = nn.Conv2d(hidden_channels, 4, kernel_size=3, stride=1, padding=1)
        self.pixelShuffle = nn.PixelShuffle(2)
        self.simplified = False

    def forward(self, x: Tensor, clip_feature: Tensor = None) -> Tensor:
        out1 = self.pixelUnShuffle(x)
        out2 = self.conv1(out1)  # B, C, H, W

        if self.simplified:
            out2 = self.assemble(out2)
            out3 = self.assemble2(out2)
        else:
            out2 = self.assemble(out2, clip_feature)
            out3 = self.assemble2(out2, clip_feature)
        out4 = self.conv2(out3)
        result = self.pixelShuffle(out4)

        if self.global_residual:
            result = torch.add(result, x)

        return result

    def simplify(self, clip_feature: Tensor = None):
        self.assemble = SimpleClipAssembledBlock.from_assembled_block(self.assemble, clip_feature)
        self.assemble2 = SimpleClipAssembledBlock.from_assembled_block(
            self.assemble2, clip_feature
        )
        self.simplified = True


class AsConvSRWithClip(nn.Module):
    def __init__(
        self,
        asconvsr: AsConvSR,
        clip_model: nn.Module,
    ):
        super().__init__()
        self.asconvsr = asconvsr
        self.clip_model = clip_model

    def forward(self, x: Tensor, clip_input: Tensor) -> Tensor:
        clip_features = self.clip_model(
            pixel_values=clip_input,
            return_dict=True,
        ).pooler_output
        out = self.asconvsr(x, clip_features)
        return out
