import enum
from typing import Any, Callable, Dict, Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F


@enum.unique
class ModelConfiguration(enum.IntEnum):
    """Configurations that help construct better optimized models."""

    MLPS_ONLY = enum.auto()
    MLPS_AND_UNET_POST = enum.auto()
    FULL_MODEL = enum.auto()


def resample_at_coords(source: torch.Tensor, coords: torch.Tensor) -> torch.Tensor:
    """Resample the source image at the passed coordinates.

    Args:
        source: Batch of images to be resampled [B,C,H,W]
        coords: Batch of coordinates in the image [B,H,W,2]

    Returns:
        The resampled image
    """
    # Convert coordinates to range [-1,1] expected by grid_sample
    H, W = source.shape[-2:]
    coords = coords.clone()
    coords[..., 0] = 2.0 * coords[..., 0] / (H - 1) - 1.0
    coords[..., 1] = 2.0 * coords[..., 1] / (W - 1) - 1.0

    # Move channels to last dim for grid_sample
    source = source.permute(0, 2, 3, 1)

    output = F.grid_sample(source, coords, align_corners=True)
    return output.permute(0, 3, 1, 2)


def flow_to_warp(flow: torch.Tensor) -> torch.Tensor:
    """Compute the warp from the flow field."""
    B, C, H, W = flow.shape

    # Create meshgrid
    y_grid, x_grid = torch.meshgrid(
        torch.linspace(0, H - 1, H, device=flow.device),
        torch.linspace(0, W - 1, W, device=flow.device),
        indexing="ij",
    )
    grid = torch.stack([y_grid, x_grid], dim=-1).unsqueeze(0)

    # Add flow to grid
    return grid + flow.permute(0, 2, 3, 1)


def derive_inter_vs_intra_mask(
    orig_frame: torch.Tensor,
    mc_prediction: torch.Tensor,
    block_size: int = 8,
    compression_fn: Optional[Callable[[torch.Tensor], torch.Tensor]] = None,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Derives a mask where motion-compensated prediction outperforms intra pred."""

    def get_patch_mse(picture):
        # Extract patches using unfold
        patches = picture.unfold(2, block_size, block_size).unfold(3, block_size, block_size)
        return torch.sum(patches**2, dim=(-1, -2))

    # Compress original frame if compression function provided
    compressed_orig_frame = compression_fn(orig_frame) if compression_fn else orig_frame

    # Simple intra-prediction via downsampling + upsampling
    new_size = [s // block_size for s in orig_frame.shape[-2:]]
    intra_prediction_proxy = F.interpolate(
        compressed_orig_frame, size=new_size, mode="bicubic", align_corners=True
    )
    intra_prediction_proxy = F.interpolate(
        intra_prediction_proxy, size=orig_frame.shape[-2:], mode="nearest"
    )

    # Calculate MSE per block
    intra_pred_mse = get_patch_mse(orig_frame - intra_prediction_proxy)
    mc_pred_mse = get_patch_mse(orig_frame - mc_prediction)

    # Create mask where MC beats intra
    mc_mask = (intra_pred_mse >= mc_pred_mse).float()
    mc_mask = mc_mask.unsqueeze(1)  # Add channel dim

    # Resize mask to full resolution
    new_size = [s * block_size for s in mc_mask.shape[-2:]]
    mc_mask = F.interpolate(mc_mask, size=new_size, mode="nearest")

    # Apply mask
    masked_mc_prediction = mc_mask * mc_prediction + (1 - mc_mask) * intra_prediction_proxy

    return mc_mask, masked_mc_prediction


class PreprocessCompressPostprocessInter(nn.Module):
    """Main model class for video compression with neural pre/post processing."""

    def __init__(
        self,
        model_keys: Tuple[str, ...] = ("clip",),
        preprocessor_layer: Optional[nn.Module] = None,
        postprocessor_layer: Optional[nn.Module] = None,
        intra_compression_layer: Optional[nn.Module] = None,
        loop_filter_layer: Optional[nn.Module] = None,
        downsample_factor: int = 1,
        gamma: Optional[float] = None,
        bottleneck_channels: int = 1,
        output_channels: int = 3,
        num_mlp_layers: int = 2,
        num_mlp_nodes: int = 16,
        qstep_init: float = 1.0,
        min_qstep: float = 0.0,
        model_config_thresholds: Any = None,
        name: str = "PreprocessCompressPostprocessInter",
        intra_dir: Optional[str] = None,
        video_is_420: bool = False,
        codec_proxy_is_420: bool = False,
        custom_postprocessor_layer: Optional[nn.Module] = None,
    ):
        super().__init__()

        self.model_keys = model_keys
        self.register_buffer("qstep_inter", torch.tensor(qstep_init))
        self.min_qstep = min_qstep
        self.custom_postprocessor_layer = custom_postprocessor_layer
        self.downsample_factor = downsample_factor

        # Initialize other parameters and layers
        # ... rest of initialization code converted to PyTorch ...

    def forward(self, input_dict: Dict[str, torch.Tensor]) -> Dict[str, Any]:
        """Forward pass of the model."""
        # ... convert forward pass logic to PyTorch ...
        pass
