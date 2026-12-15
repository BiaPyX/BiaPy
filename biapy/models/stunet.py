"""
Standalone STU-Net (STUNet) implementation extracted from OrgMIM (https://github.com/yanchaoz/OrgMIM).

This file is self-contained (PyTorch only) and provides:

- BasicResBlock
- Upsample_Layer_nearest
- STUNet (3D segmentation network)
- Convenience constructors: STUNet_small / STUNet_base / STUNet_large
- Optional pretrained-encoder loading helpers (compatible with OrgMIM checkpoints)

Origin:

- Adapted from OrgMIM: https://github.com/yanchaoz/OrgMIM

Notes:

- Supports both 2D (Conv2d/InstanceNorm2d) and 3D (Conv3d/InstanceNorm3d), selected from
  the number of dimensions in ``image_shape`` (see ``STUNet.ndim``).
- forward() returns the full resolution output. If deep supervision is enabled (deep_supervision=True),
  in training mode it also returns the outputs of the lower resolution decoder stages, like nnU-Net:
  [full_res, aux1, aux2, ...] (see ``STUNet.forward``).
"""

from __future__ import annotations

from collections import OrderedDict
from typing import Any, Dict, List, Optional, Sequence, Tuple, Union

import torch
from torch import nn

from biapy.models.blocks import PermInvariantChannelSetEncoder, init_weights, prepare_activation_layers

class BasicResBlock(nn.Module):
    """
    Residual block used by OrgMIM's STUNet.

    conv -> instancenorm -> leakyrelu -> conv -> instancenorm -> residual add -> leakyrelu
    Optionally uses a 1x1 conv on the skip path to match channels/stride. Runs as Conv2d/
    InstanceNorm2d or Conv3d/InstanceNorm3d depending on ``ndim``.
    """
    def __init__(
        self,
        input_channels: int,
        output_channels: int,
        kernel_size: Union[int, Sequence[int]] = 3,
        padding: Union[int, Sequence[int]] = 1,
        stride: Union[int, Sequence[int]] = 1,
        use_1x1conv: bool = False,
        ndim: int = 3,
    ):
        super().__init__()
        conv_op = nn.Conv3d if ndim == 3 else nn.Conv2d
        norm_op = nn.InstanceNorm3d if ndim == 3 else nn.InstanceNorm2d

        self.conv1 = conv_op(
            input_channels, output_channels,
            kernel_size=kernel_size, stride=stride, padding=padding
        )
        self.norm1 = norm_op(output_channels, affine=True)
        self.act1 = nn.LeakyReLU(inplace=True)

        self.conv2 = conv_op(output_channels, output_channels, kernel_size=kernel_size, padding=padding)
        self.norm2 = norm_op(output_channels, affine=True)
        self.act2 = nn.LeakyReLU(inplace=True)

        self.conv3 = conv_op(input_channels, output_channels, kernel_size=1, stride=stride) if use_1x1conv else None

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        y = self.conv1(x)
        y = self.act1(self.norm1(y))
        y = self.norm2(self.conv2(y))
        if self.conv3 is not None:
            x = self.conv3(x)
        y = y + x
        return self.act2(y)


class Upsample_Layer_nearest(nn.Module):
    """
    Nearest-neighbor upsampling followed by a 1x1(x1) conv to set channel count.
    """
    def __init__(
        self,
        input_channels: int,
        output_channels: int,
        pool_op_kernel_size: Sequence[int],
        mode: str = "nearest",
        ndim: int = 3,
    ):
        super().__init__()
        conv_op = nn.Conv3d if ndim == 3 else nn.Conv2d
        self.conv = conv_op(input_channels, output_channels, kernel_size=1)
        self.pool_op_kernel_size = tuple(int(i) for i in pool_op_kernel_size)
        self.mode = mode

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = nn.functional.interpolate(x, scale_factor=self.pool_op_kernel_size, mode=self.mode)
        x = self.conv(x)
        return x


def _elementwise_prod(kernels: Sequence[Sequence[int]]) -> List[int]:
    """Element-wise product over a list of kernel-size vectors."""
    if len(kernels) == 0:
        return []
    out = [1] * len(kernels[0])
    for k in kernels:
        for i, v in enumerate(k):
            out[i] *= int(v)
    return out

class STUNet(nn.Module):
    """
    OrgMIM STUNet segmentation model (2D or 3D, inferred from ``image_shape``).
    Reference: https://github.com/yanchaoz/OrgMIM

    Parameters
    ----------
    image_shape : Tuple[int, ...]
        Shape of the input image (including channels as last dimension).

    output_channels : list of int, optional
        Output channels of the network. If one value is provided, the model will have a single output head. 
        If two values are provided, the model will have two output heads (e.g. for multi-task learning with 
        instance segmentation and classification).

    output_channel_info : list of str, optional
        Information about the type of output channels. Possible values are:
        - "X": where X is a letter, e.g. "F" for foreground, "D" for distance, "R" for rays, "C" for cpntours, etc.
        - "class": classification (e.g. for multi-task learning)

    explicit_activations : bool, optional
        If True, uses explicit activation functions in the last layers.
    
    head_activations : List[str], optional
        Activation functions to apply to each output head if `explicit_activations` is True.

    depth : Sequence[int]
        Number of residual blocks per stage.

    dims : Sequence[int]
        Number of feature channels per stage.

    pool_op_kernel_sizes : Optional[Sequence[Sequence[int]]]
        Pooling kernel sizes per stage.

    conv_kernel_sizes : Optional[Sequence[Sequence[int]]]
        Convolution kernel sizes per stage.

    explicit_activations : bool, optional
        If True, uses explicit activation functions in the last layers.

    head_activations : List[List[str]], optional
        Activation functions to apply to the outputs if `explicit_activations` is True.

    deep_supervision : bool
        Whether to enable deep supervision: in training mode the model also returns the output of each
        lower resolution decoder stage (see ``STUNet.forward``), to be used with
        ``biapy.engine.metrics.core.deep_supervision_loss``. In evaluation mode only the full resolution
        output is returned, so inference is not affected.

    class_set_idxs : sequence of int, optional
        Indices (into ``image_shape``'s channel axis) of an "exchangeable" group of input
        channels whose channel-to-semantic mapping isn't stable (e.g. unsupervised per-slice
        cluster ids). When given, these channels are routed through a
        ``PermInvariantChannelSetEncoder`` (see ``biapy.models.blocks``) instead of the network's
        regular first layer, so the result is invariant to their order. The remaining channels
        are passed through unchanged. Requires ``class_set_out_channels > 0``.

    class_set_out_channels : int, optional
        Output width of the ``class_set_idxs`` group's pooled encoding. Only used when
        ``class_set_idxs`` is given.

    class_set_pooling : str, optional
        ``'max'`` or ``'mean'`` pooling across the ``class_set_idxs`` group. Only used when
        ``class_set_idxs`` is given.

    return_one_tensor : bool
        If True, concatenates all outputs into a single tensor along the channel dimension.

    Returns
    -------
    STUNet
        STUNet model instance.
    """
    def __init__(
        self,
        image_shape: Tuple[int, ...] = (256, 256, 1),
        output_channels: List[int] = [1],
        output_channel_info=["F"],
        explicit_activations: bool = False,
        head_activations: List[str] = ["ce_sigmoid"],
        depth: Sequence[int] = (1, 1, 1, 1, 1, 1),
        dims: Sequence[int] = (32, 64, 128, 256, 512, 512),
        pool_op_kernel_sizes: Optional[Sequence[Sequence[int]]] = None,
        conv_kernel_sizes: Optional[Sequence[Sequence[int]]] = None,
        return_one_tensor: bool = False,
        *,
        deep_supervision: bool = True,
        class_set_idxs: Optional[Sequence[int]] = None,
        class_set_out_channels: int = 0,
        class_set_pooling: str = "max",
    ):
        super().__init__()

        if len(output_channels) == 0:
            raise ValueError("'output_channels' needs to has at least one value")
        print("Selected output channels:")        
        for i, info in enumerate(output_channel_info):
            print(f"  - {i} channel for {info} output")
        self.output_channels = output_channels
        self.output_channel_info = output_channel_info
        self.explicit_activations = explicit_activations
        self.return_one_tensor = return_one_tensor
        self.return_class = True if "class" in output_channel_info else False
        self.image_shape = image_shape
        self.ndim = 3 if len(image_shape) == 4 else 2
        self.input_channels = int(image_shape[-1])

        self.class_set_idxs = list(class_set_idxs) if class_set_idxs else []
        if self.class_set_idxs:
            if class_set_out_channels <= 0:
                raise ValueError("'class_set_out_channels' must be > 0 when 'class_set_idxs' is given.")
            self.regular_idxs = [i for i in range(self.input_channels) if i not in self.class_set_idxs]
            self.class_set_encoder = PermInvariantChannelSetEncoder(
                out_channels=class_set_out_channels, ndim=self.ndim, pooling=class_set_pooling
            )
            # Everything downstream (stage0's first conv included) is built at the post-adapter
            # width: len(regular channels) + the pooled group's width, not the raw input width.
            self.input_channels = len(self.regular_idxs) + class_set_out_channels
        else:
            self.regular_idxs = []
            self.class_set_encoder = None

        if self.explicit_activations:
            assert len(head_activations) == sum(output_channels), "If 'explicit_activations' is True, 'head_activations' needs to "
            "have the same number of values as 'output_channels'"
            self.head_activations, self.class_head_activations = prepare_activation_layers(head_activations, output_channel_info, output_channels)
            if self.return_class and self.class_head_activations is None:
                raise ValueError("If 'return_class' is True, 'head_activations' must be provided.")

        if self.ndim == 3:
            self.conv_op = nn.Conv3d
            # self.norm_func = get_norm_3d
            # self.dropout = nn.Dropout3d
            # mpool = (2, 2, 2) if self.z_down else (1, 2, 2)
        else:
            self.conv_op = nn.Conv2d
            # self.norm_func = get_norm_2d
            # self.dropout = nn.Dropout2d
            # mpool = (2, 2)

        self.final_nonlin = nn.Identity()  # logits
        self._deep_supervision = bool(deep_supervision)

        if conv_kernel_sizes is None or pool_op_kernel_sizes is None:
            raise ValueError("pool_op_kernel_sizes and conv_kernel_sizes must be provided (see STUNet_* helpers).")

        self.input_shape_must_be_divisible_by = _elementwise_prod(pool_op_kernel_sizes)

        self.pool_op_kernel_sizes = [list(map(int, k)) for k in pool_op_kernel_sizes]
        self.conv_kernel_sizes = [list(map(int, k)) for k in conv_kernel_sizes]

        self.conv_pad_sizes: List[List[int]] = []
        for krnl in self.conv_kernel_sizes:
            self.conv_pad_sizes.append([i // 2 for i in krnl])

        num_pool = len(self.pool_op_kernel_sizes)
        if num_pool != len(dims) - 1:
            raise ValueError(f"Expected len(pool_op_kernel_sizes)=len(dims)-1, got {num_pool} vs {len(dims)-1}")

        dims = list(map(int, dims))
        depth = list(map(int, depth))

        # -----------------------------------------
        # Encoder (downsampling via strided conv in first block of each stage)
        # -----------------------------------------
        self.conv_blocks_context = nn.ModuleList()

        stage0 = nn.Sequential(
            BasicResBlock(
                self.input_channels, dims[0], self.conv_kernel_sizes[0], self.conv_pad_sizes[0],
                use_1x1conv=True, ndim=self.ndim,
            ),
            *[
                BasicResBlock(dims[0], dims[0], self.conv_kernel_sizes[0], self.conv_pad_sizes[0], ndim=self.ndim)
                for _ in range(depth[0] - 1)
            ],
        )
        self.conv_blocks_context.append(stage0)

        for d in range(1, num_pool + 1):
            stage = nn.Sequential(
                BasicResBlock(
                    dims[d - 1],
                    dims[d],
                    self.conv_kernel_sizes[d],
                    self.conv_pad_sizes[d],
                    stride=self.pool_op_kernel_sizes[d - 1],
                    use_1x1conv=True,
                    ndim=self.ndim,
                ),
                *[
                    BasicResBlock(dims[d], dims[d], self.conv_kernel_sizes[d], self.conv_pad_sizes[d], ndim=self.ndim)
                    for _ in range(depth[d] - 1)
                ],
            )
            self.conv_blocks_context.append(stage)

        # -----------------------------------------
        # Upsampling layers
        # -----------------------------------------
        self.upsample_layers = nn.ModuleList()
        for u in range(num_pool):
            upsample_layer = Upsample_Layer_nearest(
                dims[-1 - u], dims[-2 - u], self.pool_op_kernel_sizes[-1 - u], ndim=self.ndim
            )
            self.upsample_layers.append(upsample_layer)

        # -----------------------------------------
        # Decoder
        # -----------------------------------------
        self.conv_blocks_localization = nn.ModuleList()
        for u in range(num_pool):
            stage = nn.Sequential(
                BasicResBlock(
                    dims[-2 - u] * 2,
                    dims[-2 - u],
                    self.conv_kernel_sizes[-2 - u],
                    self.conv_pad_sizes[-2 - u],
                    use_1x1conv=True,
                    ndim=self.ndim,
                ),
                *[
                    BasicResBlock(
                        dims[-2 - u],
                        dims[-2 - u],
                        self.conv_kernel_sizes[-2 - u],
                        self.conv_pad_sizes[-2 - u],
                        ndim=self.ndim,
                    )
                    for _ in range(depth[-2 - u] - 1)
                ],
            )
            self.conv_blocks_localization.append(stage)

        # -----------------------------------------
        # Outputs (one per decoder stage with deep supervision, nnU-Net style)
        # -----------------------------------------
        self.seg_outputs = nn.ModuleList([self.conv_op(dims[0], output_channels[0], kernel_size=1, padding="same")])
        # Apart from 'seg_outputs' so checkpoints without deep supervision keep loading
        self.aux_seg_outputs = nn.ModuleList()
        if self._deep_supervision:
            for u in range(num_pool - 1):
                self.aux_seg_outputs.append(self.conv_op(dims[-2 - u], output_channels[0], kernel_size=1, padding="same"))

        # To store which head corresponds to which output channel in the multi-head scenario
        self.heads = nn.Sequential()
        for i, out_ch in enumerate(output_channels):
            self.heads.append(self.conv_op(output_channels[0], out_ch, kernel_size=1, padding="same"))

        init_weights(self)

    def forward(self, x: torch.Tensor):
        """
        Forward pass of the model.

        Parameters
        ----------
        x : torch.Tensor
            Input tensor of shape (batch_size, channels, height, width) for 2D or (batch_size, channels, depth, height, width) for 3D.

        Returns
        -------
        Dict, torch.Tensor or list
            Model output. Returns a dictionary if multi-head or contrastive outputs are enabled,
            otherwise returns the main prediction tensor. With deep supervision, and only in training
            mode, there is one output per decoder stage, from the full resolution one to the lowest
            resolution one: a list of tensors, or a dictionary of lists if it is multi-head.
        """
        skips: List[torch.Tensor] = []
        aux_outputs: List[torch.Tensor] = []

        if self.class_set_encoder is not None:
            regular = x[:, self.regular_idxs]
            pooled = self.class_set_encoder(x[:, self.class_set_idxs])
            x = torch.cat([regular, pooled], dim=1)

        # encoder (collect skips except bottleneck)
        for d in range(len(self.conv_blocks_context) - 1):
            x = self.conv_blocks_context[d](x)
            skips.append(x)

        # bottleneck
        x = self.conv_blocks_context[-1](x)

        # decoder
        for u in range(len(self.conv_blocks_localization)):
            x = self.upsample_layers[u](x)
            x = torch.cat((x, skips[-(u + 1)]), dim=1)
            x = self.conv_blocks_localization[u](x)
            if self.training and u < len(self.aux_seg_outputs):
                aux_outputs.append(self.final_nonlin(self.aux_seg_outputs[u](x)))

        seg_outputs = [self.final_nonlin(self.seg_outputs[0](x))] + aux_outputs[::-1]
        outputs = [self._heads_forward(feats) for feats in seg_outputs]
        if len(outputs) == 1:
            return outputs[0]
        if isinstance(outputs[0], dict):
            return {k: [o[k] for o in outputs] for k in outputs[0]}
        return outputs

    def _heads_forward(self, feats: torch.Tensor):
        """
        Pass the features of one decoder stage through the output heads.

        Parameters
        ----------
        feats : torch.Tensor
            Output of a ``seg_outputs``/``aux_seg_outputs`` layer.

        Returns
        -------
        Dict or torch.Tensor
            Output of the heads, as described in :meth:`forward` for a single output.
        """
        # Pass the features through the output heads
        class_outs, outs = [], []
        for i, head in enumerate(self.heads):
            if "class" not in self.output_channel_info[i]:
                outs.append(head(feats))
            else:
                class_outs.append(head(feats))  
        outs = torch.cat(outs, dim=1)

        # Apply head_activations to the output heads if explicit_activations is True
        if self.explicit_activations:
            # If there is only one activation, apply it to the whole tensor
            if len(self.head_activations) == 1:
                outs = self.head_activations[0](outs)
            else:
                for i, act in enumerate(self.head_activations):
                    outs[:, i:i+1] = act(outs[:, i:i+1])

            if self.return_class and self.class_head_activations is not None:
                for i, act in enumerate(self.class_head_activations):
                    class_outs[i] = act(class_outs[i])

        out_dict = {
            "pred": outs,
        }
        if self.return_class:
            out_dict["class"] = torch.cat(class_outs, dim=1)

        if len(out_dict.keys()) == 1:
            return out_dict["pred"]
        else:
            if self.return_one_tensor:
                if "class" in out_dict:
                    return torch.cat((out_dict["pred"], torch.argmax(out_dict["class"], dim=1).unsqueeze(1)), dim=1)
                else:
                    return out_dict["pred"]
            return out_dict

    def last_layer(self) -> torch.nn.Parameter:
        """Weight of the true final conv (pre output-activation), for VQGAN-style adaptive GAN weighting."""
        return self.heads[-1].weight


# --------------------------------------------------------------------------------------
# Convenience presets (same as OrgMIM)
# --------------------------------------------------------------------------------------

def _common_kernels(ndim: int = 3):
    """Default conv/pool kernel sizes for the small/base/large presets, sized for ``ndim``."""
    spatial_dims = 3 if ndim == 3 else 2
    conv_kernel_sizes = [[3] * spatial_dims] * 6
    pool_op_kernel_sizes = [[2] * spatial_dims] * 4 + [[1] * spatial_dims]
    return conv_kernel_sizes, pool_op_kernel_sizes


def _ndim_from_image_shape(image_shape: Tuple[int, ...]) -> int:
    return 3 if len(image_shape) == 4 else 2


def STUNet_base(image_shape: Tuple[int, ...] = (256, 256, 1), output_channels: List[int] = [1], output_channel_info: List[str] = ["F"],
                deep_supervision: bool = True, explicit_activations: bool = False, head_activations: List[str] = [],
                return_one_tensor: bool = False) -> STUNet:
    conv_kernel_sizes, pool_op_kernel_sizes = _common_kernels(_ndim_from_image_shape(image_shape))
    return STUNet(
        image_shape=image_shape,
        output_channels=output_channels,
        output_channel_info=output_channel_info,
        head_activations=head_activations,
        explicit_activations=explicit_activations,
        depth=[1] * 6,
        dims=[32, 64, 128, 256, 512, 512],
        pool_op_kernel_sizes=pool_op_kernel_sizes,
        conv_kernel_sizes=conv_kernel_sizes,
        deep_supervision=deep_supervision,
        return_one_tensor=return_one_tensor,
    )

def STUNet_small(image_shape: Tuple[int, ...] = (256, 256, 1), output_channels: List[int] = [1], output_channel_info: List[str] = ["F"],
                 deep_supervision: bool = True, explicit_activations: bool = False, head_activations: List[str] = [],
                 return_one_tensor: bool = False) -> STUNet:
    conv_kernel_sizes, pool_op_kernel_sizes = _common_kernels(_ndim_from_image_shape(image_shape))
    return STUNet(
        image_shape=image_shape,
        output_channels=output_channels,
        output_channel_info=output_channel_info,
        head_activations=head_activations,
        explicit_activations=explicit_activations,
        depth=[1] * 6,
        dims=[16, 32, 64, 128, 256, 256],
        pool_op_kernel_sizes=pool_op_kernel_sizes,
        conv_kernel_sizes=conv_kernel_sizes,
        deep_supervision=deep_supervision,
        return_one_tensor=return_one_tensor,
    )


def STUNet_large(image_shape: Tuple[int, ...] = (256, 256, 1), output_channels: List[int] = [1], output_channel_info: List[str] = ["F"],
                 deep_supervision: bool = True, explicit_activations: bool = False, head_activations: List[str] = [],
                 return_one_tensor: bool = False) -> STUNet:
    conv_kernel_sizes, pool_op_kernel_sizes = _common_kernels(_ndim_from_image_shape(image_shape))
    return STUNet(
        image_shape=image_shape,
        output_channels=output_channels,
        output_channel_info=output_channel_info,
        head_activations=head_activations,
        explicit_activations=explicit_activations,
        depth=[2] * 6,
        dims=[64, 128, 256, 512, 1024, 1024],
        pool_op_kernel_sizes=pool_op_kernel_sizes,
        conv_kernel_sizes=conv_kernel_sizes,
        deep_supervision=deep_supervision,
        return_one_tensor=return_one_tensor,
    )

def download_pretrained_ckpt(url: str, map_location: str = "cpu") -> Dict[str, Any]:
    """
    Download checkpoint automatically (cached by torch).

    Returns the loaded checkpoint dict (typically contains 'model_weights').
    """
    return torch.hub.load_state_dict_from_url(url, map_location=map_location, check_hash=False)


def load_stunet_pretrained_encoder_from_ckpt(model: STUNet, checkpoint: Dict[str, Any]) -> None:
    """
    Load OrgMIM pretrained encoder weights into a segmentation STUNet.

    OrgMIM checkpoints store weights under checkpoint['model_weights'] and encoder keys include 'encoder'.
    """
    pretrained_dict = checkpoint["model_weights"]
    new_dict = OrderedDict()
    for k, v in pretrained_dict.items():
        if "encoder" in k:
            # remove 'sp_cnn.' prefix when present
            new_k = k.split("sp_cnn.")[-1]
            new_dict[new_k] = v
    model.load_state_dict(new_dict, strict=False)
    print("[STUNet] Pretrained encoder loaded")


def build_stunet(variant: str, image_shape: Tuple[int, ...] = (256, 256, 1), output_channels: List[int] = [1], output_channel_info=["F"],
                 explicit_activations: bool = False, head_activations: List[str] = ["ce_sigmoid"], deep_supervision: bool = True,
                 pretrained: Union[bool, str] = False, map_location: str = "cpu", return_one_tensor: bool = False,
                 depth: Optional[Sequence[int]] = None, dims: Optional[Sequence[int]] = None,
                 pool_op_kernel_sizes: Optional[Sequence[Sequence[int]]] = None,
                 conv_kernel_sizes: Optional[Sequence[Sequence[int]]] = None,
                 class_set_idxs: Optional[Sequence[int]] = None,
                 class_set_out_channels: int = 0,
                 class_set_pooling: str = "max") -> STUNet:
    """
    Build a STUNet model (small, base, large, custom) with optional pretrained encoder loading.

    Parameters
    ----------
    variant : str
        One of 'small', 'base', 'large', 'custom'.
    image_shape : Tuple[int, ...]
        Shape of the input image (including channels as last dimension).
    output_channels : List[int]
        Number of output channels (one value for single-head, two for multi-head).
    output_channel_info : list of str
        Information about the type of output channels. Possible values are:
        - "X": where X is a letter, e.g. "F" for foreground, "D" for distance, "R" for rays, "C" for cpntours, etc.
        - "class": classification (e.g. for multi-task learning)
    explicit_activations : bool
        Whether to apply explicit head_activations to outputs.
    head_activations : List[List[str]]
        Activation functions for outputs.
    deep_supervision : bool
        Whether to enable deep supervision: in training mode the model also returns the output of each
        lower resolution decoder stage (see ``STUNet.forward``), to be used with
        ``biapy.engine.metrics.core.deep_supervision_loss``. In evaluation mode only the full resolution
        output is returned, so inference is not affected.
    pretrained : Union[bool, str]
        If True, load default pretrained weights for the variant.
        If str, it can be a key in PRETRAINED_STUNET or a URL.
    map_location : str
        Device to map the loaded checkpoint.
    return_one_tensor : bool
        If True, concatenates all outputs into a single tensor along the channel dimension.
    depth : sequence of int, optional
        Only used when ``variant == "custom"``. Number of residual blocks per stage, see ``STUNet``.
    dims : sequence of int, optional
        Only used when ``variant == "custom"``. Number of channels per stage, see ``STUNet``.
    pool_op_kernel_sizes : sequence of sequence of int, optional
        Only used when ``variant == "custom"``. Per-stage (potentially anisotropic) pooling/stride
        sizes, one entry shorter than ``dims`` -- see ``STUNet``.
    conv_kernel_sizes : sequence of sequence of int, optional
        Only used when ``variant == "custom"``. Per-stage (potentially anisotropic) convolution
        kernel sizes, same length as ``dims`` -- see ``STUNet``.
    class_set_idxs, class_set_out_channels, class_set_pooling
        Only used when ``variant == "custom"`` (forwarded to ``STUNet`` -- see its docstring).
        Not supported together with a pretrained small/base/large checkpoint, whose stem weights
        assume the plain, unreduced input width.
    """
    v = variant.lower()
    if class_set_idxs and v != "custom":
        raise ValueError(
            f"'class_set_idxs' is only supported with variant == 'custom' (got variant={variant!r})."
        )
    if v == "small":
        model = STUNet_small(
            image_shape=image_shape, output_channels=output_channels, output_channel_info=output_channel_info,
            deep_supervision=deep_supervision, explicit_activations=explicit_activations, head_activations=head_activations,
            return_one_tensor=return_one_tensor,
        )
        default_key = "orgmim_cnn_small"
    elif v == "base":
        model = STUNet_base(
            image_shape=image_shape, output_channels=output_channels, output_channel_info=output_channel_info,
            deep_supervision=deep_supervision, explicit_activations=explicit_activations, head_activations=head_activations,
            return_one_tensor=return_one_tensor,
        )
        default_key = "orgmim_cnn_base"
    elif v == "large":
        model = STUNet_large(
            image_shape=image_shape, output_channels=output_channels, output_channel_info=output_channel_info,
            deep_supervision=deep_supervision, explicit_activations=explicit_activations, head_activations=head_activations,
            return_one_tensor=return_one_tensor,
        )
        default_key = "orgmim_cnn_large"
    elif v == "custom":
        if depth is None or dims is None or pool_op_kernel_sizes is None or conv_kernel_sizes is None:
            raise ValueError(
                "variant 'custom' requires 'depth', 'dims', 'pool_op_kernel_sizes' and 'conv_kernel_sizes' "
                "to all be provided (see MODEL.STUNET.DEPTH / DIMS / POOL_OP_KERNEL_SIZES / CONV_KERNEL_SIZES)."
            )
        model = STUNet(
            image_shape=image_shape, output_channels=output_channels, output_channel_info=output_channel_info,
            deep_supervision=deep_supervision, explicit_activations=explicit_activations, head_activations=head_activations,
            return_one_tensor=return_one_tensor,
            depth=depth, dims=dims, pool_op_kernel_sizes=pool_op_kernel_sizes, conv_kernel_sizes=conv_kernel_sizes,
            class_set_idxs=class_set_idxs, class_set_out_channels=class_set_out_channels,
            class_set_pooling=class_set_pooling,
        )
        if pretrained is True:
            raise ValueError(
                "'custom' STUNet variant has no default pretrained checkpoint (its architecture is "
                "user-defined and generally won't match any of the small/base/large checkpoints' shapes). "
                "Pass an explicit URL as 'pretrained' if you have a matching checkpoint, or set it to False."
            )
        default_key = None
    else:
        raise ValueError("variant must be one of: small | base | large | custom")

    # --------------------------------------------------------------------------------------
    # Optional: OrgMIM-compatible pretrained encoder loading
    # --------------------------------------------------------------------------------------

    PRETRAINED_STUNET: Dict[str, Dict[str, str]] = {
        "orgmim_cnn_base": {
            "url": "https://huggingface.co/yanchaoz/OrgMIM-models/resolve/main/orgmim_spark_b_learner.ckpt",
        },
        "orgmim_cnn_small": {
            "url": "https://huggingface.co/yanchaoz/OrgMIM-models/resolve/main/orgmim_spark_s_learner.ckpt",
        },
        "orgmim_cnn_large": {
            "url": "https://huggingface.co/yanchaoz/OrgMIM-models/resolve/main/orgmim_spark_l_learner.ckpt",
        },
    }

    if pretrained:
        if isinstance(pretrained, str):
            if pretrained in PRETRAINED_STUNET:
                url = PRETRAINED_STUNET[pretrained]["url"]
            elif pretrained.startswith("http://") or pretrained.startswith("https://"):
                url = pretrained
            else:
                raise ValueError(f"Unknown pretrained spec: {pretrained}")
        else:
            url = PRETRAINED_STUNET.get(default_key, PRETRAINED_STUNET["orgmim_cnn_base"])["url"]

        ckpt = download_pretrained_ckpt(url, map_location=map_location)
        load_stunet_pretrained_encoder_from_ckpt(model, ckpt)
        print(f"[STUNet] Built {variant} variant with pretrained encoder from {url}")
    else:
        print(f"[STUNet] Built {variant} variant without pretrained weights")

    return model
