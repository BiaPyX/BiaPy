"""
This package (`biapy.models`) is responsible for building and managing deep learning models within the BiaPy framework.

It provides functionalities to:

1.  **Dynamically build models**: Select and instantiate various neural network architectures
    (e.g., U-Net, ResUNet, ViT, ConvNeXt variants, etc.) based on configuration settings.
2.  **Integrate with BioImage Model Zoo (BMZ)**: Facilitate the loading and compatibility
    checking of pre-trained models from the BioImage Model Zoo, enabling easy reuse
    of community-contributed models.
3.  **Extract model source code**: Collect the necessary source code for a given model
    and its dependencies, which is crucial for reproducibility and export functionalities.

The module handles different problem types (e.g., semantic segmentation, super-resolution,
classification) and adapts model configurations (e.g., 2D/3D, input/output channels,
normalization, dropout) accordingly.
"""

from importlib import import_module
import os
import warnings
import math
import re
import threading
import torch
import torch.nn as nn
from torchinfo import summary
from typing import Iterable, Optional, Dict, Tuple, List, Callable, Any
from packaging.version import Version
from yacs.config import CfgNode as CN
import ast
from collections import deque, defaultdict
import requests
import pooch
import sys
import importlib
import yaml

from bioimageio.spec.utils import download
from bioimageio.core.backends.pytorch_backend import load_torch_model
from bioimageio.spec.model.v0_4 import ModelDescr as ModelDescr_v0_4
from bioimageio.spec.model.v0_5 import ModelDescr as ModelDescr_v0_5
from bioimageio.spec import load_description
from bioimageio.spec.model import v0_4, v0_5

from biapy.models.vit_backbones.common import load_pretrained_vit_backbone, vit_backbones_with_weights

def build_model(
    cfg: CN, 
    output_channels: List[int], 
    output_channel_info: List[str], 
    head_activations: List[str], 
    device: torch.device
) -> Tuple[nn.Module, str, Dict, set, List[str], Dict, Tuple[int, ...]]:
    # model, model_file, model_name, args
    """
    Build selected model.

    Parameters
    ----------
    cfg : YACS CN object
        Configuration.

    output_channels : List[int]
        Number of output channels for each head.

    output_channel_info : List[str]
        Information about each output channel.

    head_activations : List[str]
        Activation functions for each output head.

    device : Torch device
        Using device. Most commonly "cpu" or "cuda" for GPU, but also potentially "mps",
        "xpu", "xla" or "meta".

    Returns
    -------
    model : Pytorch model
        Selected model.
    """
    # Import the model
    if "efficientnet" in cfg.MODEL.ARCHITECTURE.lower():
        modelname = "efficientnet"
    elif "hrnet" in cfg.MODEL.ARCHITECTURE.lower():
        modelname = "hrnet"
    else:
        modelname = str(cfg.MODEL.ARCHITECTURE).lower()
    mdl = import_module("biapy.models." + modelname)
    model_file = os.path.abspath(mdl.__file__)  # type: ignore
    names = [x for x in mdl.__dict__ if not x.startswith("_")]
    globals().update({k: getattr(mdl, k) for k in names})

    ndim = 3 if cfg.PROBLEM.NDIM == "3D" else 2
    network_stride = None
    # Extra files/classes for 'extract_model' when the model is composed across more than one
    # file (e.g. NAFNet's GAN wrapper around a swapped-in STUNet generator).
    extra_model_files: List[str] = []
    extra_dependencies: List[Any] = []

    # Put again the specific model name
    if "hrnet" in cfg.MODEL.ARCHITECTURE.lower():
        modelname = cfg.MODEL.ARCHITECTURE.lower()

    # Model building
    if modelname in [
        "unet",
        "resunet",
        "resunet++",
        "seunet",
        "resunet_se",
        "attention_unet",
        "unext_v1",
        "unext_v2",
    ]:
        separated_decoders = False
        divide_decoder_feature_maps = False
        if cfg.PROBLEM.TYPE == "IMAGE_TO_IMAGE" and cfg.PROBLEM.IMAGE_TO_IMAGE.SEPARATED_DECODERS_PER_HEAD:
            separated_decoders = True
            divide_decoder_feature_maps = cfg.PROBLEM.IMAGE_TO_IMAGE.SEPARATED_DECODERS_DIVIDE_FEATURE_MAPS
        elif cfg.PROBLEM.TYPE == "INSTANCE_SEG" and cfg.PROBLEM.INSTANCE_SEG.SEPARATED_DECODERS_PER_HEAD:
            separated_decoders = True
            divide_decoder_feature_maps = cfg.PROBLEM.INSTANCE_SEG.SEPARATED_DECODERS_DIVIDE_FEATURE_MAPS
        elif cfg.PROBLEM.TYPE == "DETECTION" and cfg.PROBLEM.DETECTION.SEPARATED_DECODERS_PER_HEAD:
            separated_decoders = True
            divide_decoder_feature_maps = cfg.PROBLEM.DETECTION.SEPARATED_DECODERS_DIVIDE_FEATURE_MAPS

        args = dict(
            image_shape=cfg.DATA.PATCH_SIZE,
            activation=cfg.MODEL.ACTIVATION.lower(),
            feature_maps=cfg.MODEL.FEATURE_MAPS,
            drop_values=cfg.MODEL.DROPOUT_VALUES,
            normalization=cfg.MODEL.NORMALIZATION,
            k_size=cfg.MODEL.KERNEL_SIZE,
            upsample_layer=cfg.MODEL.UPSAMPLE_LAYER,
            yx_down=cfg.MODEL.YX_DOWN,
            z_down=cfg.MODEL.Z_DOWN,
            output_channels=output_channels,
            output_channel_info=output_channel_info,
            head_activations=head_activations,
            explicit_activations=False,
            contrast=cfg.LOSS.CONTRAST.ENABLE,
            contrast_proj_dim=cfg.LOSS.CONTRAST.PROJ_DIM,
            separated_decoders=separated_decoders,
            divide_decoder_feature_maps=divide_decoder_feature_maps,
            isotropy=cfg.MODEL.ISOTROPY,
            larger_io=cfg.MODEL.LARGER_IO,
            conv_layers=cfg.MODEL.CONV_LAYERS,
            conv_block_order=cfg.MODEL.CONV_BLOCK_ORDER,
            return_one_tensor=False,
        )
        if modelname == "unet":
            callable_model = U_Net  # type: ignore
        elif modelname == "resunet":
            callable_model = ResUNet  # type: ignore
        elif modelname == "resunet++":
            callable_model = ResUNetPlusPlus  # type: ignore
        elif modelname == "attention_unet":
            callable_model = Attention_U_Net  # type: ignore
        elif modelname == "seunet":
            callable_model = SE_U_Net  # type: ignore
        elif modelname == "resunet_se":
            callable_model = ResUNet_SE  # type: ignore
        elif modelname in ["unext_v1", "unext_v2"]:
            args["cn_layers"] = args.pop("conv_layers") # ConvNeXt calls its per-level layer count 'cn_layers' (sourced from MODEL.CONV_LAYERS)
            args["stochastic_depth_prob"] = cfg.MODEL.CONVNEXT_SD_PROB
            args["stem_k_size"] = cfg.MODEL.CONVNEXT_STEM_K_SIZE
            del args["activation"] # ConvNeXt uses GELU activation by default
            del args["drop_values"] # ConvNeXt uses DropPath for regularization, not standard dropout
            del args["normalization"] # ConvNeXt uses LayerNorm, not BatchNorm or GroupNorm
            del args["k_size"] # ConvNeXt uses 7x7 kernels in the early layers, but this is fixed in the model definition
            del args["larger_io"] # ConvNeXt does not use larger input/output layers, but this is fixed in the model definition
            del args["conv_block_order"] # ConvNeXt blocks have a fixed layer ordering, not the conv/norm/act blocks
            if modelname == "unext_v1":
                callable_model = U_NeXt_V1  # type: ignore
                args["layer_scale"] = cfg.MODEL.CONVNEXT_LAYER_SCALE
            else:
                callable_model = U_NeXt_V2  # type: ignore

        if cfg.PROBLEM.TYPE == "SUPER_RESOLUTION":
            args["upsampling_factor"] = cfg.PROBLEM.SUPER_RESOLUTION.UPSCALING
            args["upsampling_position"] = cfg.MODEL.UNET_SR_UPSAMPLE_POSITION

        network_stride = [1, 1]
        if ndim == 3:
            network_stride = [1] + network_stride
        model = callable_model(**args)

    elif "hrnet" in modelname:
        args = dict(
            image_shape=cfg.DATA.PATCH_SIZE,
            normalization=cfg.MODEL.NORMALIZATION,
            output_channels=output_channels,
            contrast=cfg.LOSS.CONTRAST.ENABLE,
            contrast_proj_dim=cfg.LOSS.CONTRAST.PROJ_DIM,
            head_type=cfg.MODEL.HRNET.HEAD_TYPE,
            head_activations=head_activations,
            output_channel_info=output_channel_info,
            explicit_activations=False,
            activation=cfg.MODEL.ACTIVATION.lower(),
            return_one_tensor=False,
        )

        variant = str(cfg.MODEL.HRNET.VARIANT).lower()
        if variant == "custom":
            # Pass the full custom configuration exactly as defined in the yaml/config
            args["cfg"] = cfg.MODEL.HRNET
        else:
            # Extract base channels directly from the variant string
            try:
                base_channels = int(variant.replace("w", ""))  # Remove 'w' prefix if present and convert to int
            except ValueError:
                raise ValueError(
                    f"Invalid MODEL.HRNET.VARIANT: '{variant}'. "
                    "Expected 'W18', 'W32', 'W48', 'W64', or 'custom'."
                )

            # Auto-generate standard HRNet topology
            num_stages = 3
            num_modules = [1, 4, 3]
            num_branches = [2, 3, 4]

            # Procedurally generate blocks and channels based on the number of branches
            num_blocks = [[4] * b for b in num_branches]
            num_channels = [[base_channels * (2**i) for i in range(b)] for b in num_branches]

            args["cfg"] = {
                'Z_DOWN': cfg.MODEL.HRNET.Z_DOWN,
                'YX_DOWN': cfg.MODEL.HRNET.YX_DOWN,
                'BLOCK_TYPE': cfg.MODEL.HRNET.BLOCK_TYPE,
                'NUM_STAGES': num_stages,
                'NUM_MODULES': num_modules,
                'NUM_BRANCHES': num_branches,
                'NUM_BLOCKS': num_blocks,
                'NUM_CHANNELS': num_channels,
            }

        callable_model = HighResolutionNet  # type: ignore
        model = callable_model(**args)

        # Calculate YX total stride (e.g., [2, 2, 2] -> 8)
        yx_schedule = args["cfg"].get("YX_DOWN", [2, 2, 2])
        yx_total_stride = math.prod(yx_schedule)
        network_stride = [yx_total_stride, yx_total_stride]
        if ndim == 3:
            z_schedule = args["cfg"].get("Z_DOWN")
            z_total_stride = math.prod(z_schedule)          
            network_stride = [z_total_stride] + network_stride

    elif "stunet" in modelname:
        callable_model = build_stunet  # type: ignore
        # The pretrained weights are not downloaded when resuming from a checkpoint, as the
        # checkpoint loaded afterwards would replace them anyway
        stunet_pretrained = cfg.MODEL.STUNET.PRETRAINED
        if stunet_pretrained and cfg.MODEL.LOAD_CHECKPOINT:
            print(
                "Skipping the download of STUNet's pretrained weights, as 'MODEL.LOAD_CHECKPOINT' is enabled "
                "and the checkpoint loaded afterwards would replace them"
            )
            stunet_pretrained = False
        args = dict(
            image_shape=cfg.DATA.PATCH_SIZE,
            output_channels=output_channels,
            variant=cfg.MODEL.STUNET.VARIANT,
            deep_supervision=cfg.MODEL.STUNET.DEEP_SUPERVISION,
            explicit_activations=False,
            head_activations=head_activations,
            output_channel_info=output_channel_info,
            return_one_tensor=False,
            pretrained=stunet_pretrained,
        )
        if str(cfg.MODEL.STUNET.VARIANT).lower() == "custom":
            args["depth"] = cfg.MODEL.STUNET.DEPTH
            args["dims"] = cfg.MODEL.STUNET.DIMS
            args["pool_op_kernel_sizes"] = cfg.MODEL.STUNET.POOL_OP_KERNEL_SIZES
            args["conv_kernel_sizes"] = cfg.MODEL.STUNET.CONV_KERNEL_SIZES
            if cfg.MODEL.STUNET.CLASS_SET_CHANNEL_IDXS:
                args["class_set_idxs"] = cfg.MODEL.STUNET.CLASS_SET_CHANNEL_IDXS
                args["class_set_out_channels"] = cfg.MODEL.STUNET.CLASS_SET_OUT_CHANNELS
                args["class_set_pooling"] = cfg.MODEL.STUNET.CLASS_SET_POOLING
        model = build_stunet(**args) # type: ignore
    else:
        if modelname == "simple_cnn":
            args = dict(
                image_shape=cfg.DATA.PATCH_SIZE,
                activation=cfg.MODEL.ACTIVATION.lower(),
                n_classes=cfg.DATA.N_CLASSES,
                explicit_activations=False,
                head_activations=head_activations,
                output_channel_info=output_channel_info,
            )
            model = simple_CNN(**args)  # type: ignore
            callable_model = simple_CNN  # type: ignore
        elif "efficientnet" in modelname:
            args = dict(
                efficientnet_name=cfg.MODEL.ARCHITECTURE.lower(),
                n_classes=cfg.DATA.N_CLASSES,
                explicit_activations=False,
                head_activations=head_activations,
                output_channel_info=output_channel_info,
            )
            model = efficientnet(**args)  # type: ignore
            callable_model = efficientnet  # type: ignore
        elif modelname == "vit":
            args = dict(
                img_size=cfg.DATA.PATCH_SIZE[0],
                patch_size=cfg.MODEL.VIT_TOKEN_SIZE,
                in_chans=cfg.DATA.PATCH_SIZE[-1],
                ndim=ndim,
                num_classes=cfg.DATA.N_CLASSES,
                explicit_activations=False,
                head_activations=head_activations,
                output_channel_info=output_channel_info,
            )
            if cfg.MODEL.VIT_MODEL == "custom":
                args2 = dict(
                    embed_dim=cfg.MODEL.VIT_EMBED_DIM,
                    depth=cfg.MODEL.VIT_NUM_LAYERS,
                    num_heads=cfg.MODEL.VIT_NUM_HEADS,
                    mlp_ratio=cfg.MODEL.VIT_MLP_RATIO,
                    drop_rate=cfg.MODEL.DROPOUT_VALUES[0],
                )
                args.update(args2)
            else:
                args["vit_model"] = cfg.MODEL.VIT_MODEL
            model = VisionTransformer(**args)  # type: ignore
            callable_model = VisionTransformer  # type: ignore
        elif modelname == "multiresunet":
            args = dict(
                input_channels=cfg.DATA.PATCH_SIZE[-1],
                ndim=ndim,
                alpha=1.67,
                z_down=cfg.MODEL.Z_DOWN,
                output_channels=output_channels,
                output_channel_info=output_channel_info,
                head_activations=head_activations,
                explicit_activations=False,
            )
            if cfg.PROBLEM.TYPE == "SUPER_RESOLUTION":
                args["upsampling_factor"] = cfg.PROBLEM.SUPER_RESOLUTION.UPSCALING
                args["upsampling_position"] = cfg.MODEL.UNET_SR_UPSAMPLE_POSITION

            model = MultiResUnet(**args)  # type: ignore
            callable_model = MultiResUnet  # type: ignore
        elif modelname == "unetr":
            args = dict(
                input_shape=cfg.DATA.PATCH_SIZE,
                patch_size=cfg.MODEL.VIT_TOKEN_SIZE,
                embed_dim=cfg.MODEL.VIT_EMBED_DIM,
                depth=cfg.MODEL.VIT_NUM_LAYERS,
                num_heads=cfg.MODEL.VIT_NUM_HEADS,
                mlp_ratio=cfg.MODEL.VIT_MLP_RATIO,
                vit_model=cfg.MODEL.UNETR_VIT_MODEL,
                num_filters=cfg.MODEL.UNETR_VIT_NUM_FILTERS,
                output_channels=output_channels,
                output_channel_info=output_channel_info,
                head_activations=head_activations,
                explicit_activations=False,
                decoder_activation=cfg.MODEL.ACTIVATION.lower(),
                ViT_hidd_mult=cfg.MODEL.UNETR_VIT_HIDD_MULT,
                normalization=cfg.MODEL.NORMALIZATION,
                dropout=cfg.MODEL.DROPOUT_VALUES[0],
                k_size=cfg.MODEL.KERNEL_SIZE,
                contrast=cfg.LOSS.CONTRAST.ENABLE,
                contrast_proj_dim=cfg.LOSS.CONTRAST.PROJ_DIM,
                return_one_tensor=False,
            )
            model = UNETR(**args)  # type: ignore
            callable_model = UNETR  # type: ignore
        elif modelname in ["dpt", "vit_readout"]:
            args = dict(
                input_shape=cfg.DATA.PATCH_SIZE,
                patch_size=cfg.MODEL.VIT_TOKEN_SIZE,
                embed_dim=cfg.MODEL.VIT_EMBED_DIM,
                depth=cfg.MODEL.VIT_NUM_LAYERS,
                num_heads=cfg.MODEL.VIT_NUM_HEADS,
                mlp_ratio=cfg.MODEL.VIT_MLP_RATIO,
                vit_model=cfg.MODEL.VIT_MODEL,
                token_stride=cfg.MODEL.VIT_TOKEN_STRIDE,
                drop_path_rate=cfg.MODEL.VIT_DROP_PATH_RATE,
                grad_checkpointing=cfg.MODEL.VIT_GRAD_CHECKPOINTING,
                normalization=cfg.MODEL.NORMALIZATION,
                decoder_activation=cfg.MODEL.ACTIVATION.lower(),
                output_channels=output_channels,
                output_channel_info=output_channel_info,
                head_activations=head_activations,
                explicit_activations=False,
                return_one_tensor=False,
            )
            if modelname == "dpt":
                args.update(
                    layers=list(cfg.MODEL.DPT.LAYERS),
                    features=cfg.MODEL.DPT.FEATURES,
                    reassemble_channels=list(cfg.MODEL.DPT.REASSEMBLE_CHANNELS),
                    readout=cfg.MODEL.DPT.READOUT,
                )
                callable_model = DPT  # type: ignore
            else:
                args.update(
                    readout_features=cfg.MODEL.VIT_READOUT.FEATURES,
                    refine_layers=cfg.MODEL.VIT_READOUT.REFINE_LAYERS,
                    input_skip=cfg.MODEL.VIT_READOUT.INPUT_SKIP,
                    k_size=cfg.MODEL.KERNEL_SIZE,
                    dropout=cfg.MODEL.DROPOUT_VALUES[0],
                )
                callable_model = ViTReadout  # type: ignore
            model = callable_model(**args)  # type: ignore
        elif modelname == "edsr":
            args = dict(
                ndim=ndim,
                num_filters=64,
                num_of_residual_blocks=16,
                upsampling_factor=cfg.PROBLEM.SUPER_RESOLUTION.UPSCALING,
                num_channels=cfg.DATA.PATCH_SIZE[-1],
            )
            model = EDSR(args)  # type: ignore
            callable_model = EDSR  # type: ignore
        elif modelname == "rcan":
            args = dict(
                ndim=ndim,
                filters=cfg.MODEL.RCAN_CONV_FILTERS,
                scale=cfg.PROBLEM.SUPER_RESOLUTION.UPSCALING if cfg.PROBLEM.TYPE == "SUPER_RESOLUTION" else 1,
                num_rg=cfg.MODEL.RCAN_RG_BLOCK_NUM,
                num_rcab=cfg.MODEL.RCAN_RCAB_BLOCK_NUM,
                reduction=cfg.MODEL.RCAN_REDUCTION_RATIO,
                num_channels=cfg.DATA.PATCH_SIZE[-1],
                upscaling_layer=cfg.MODEL.RCAN_UPSCALING_LAYER if cfg.PROBLEM.TYPE == "SUPER_RESOLUTION" else False,
                out_channels=sum(output_channels),
                head_activations=head_activations,
            )
            model = rcan(**args)  # type: ignore
            callable_model = rcan  # type: ignore
        elif modelname == "dfcan":
            args = dict(
                ndim=ndim,
                input_shape=cfg.DATA.PATCH_SIZE,
                scale=cfg.PROBLEM.SUPER_RESOLUTION.UPSCALING if cfg.PROBLEM.TYPE == "SUPER_RESOLUTION" else 1,
                n_ResGroup=4,
                n_RCAB=4,
                out_channels=sum(output_channels),
                head_activations=head_activations,
            )
            model = DFCAN(**args)  # type: ignore
            callable_model = DFCAN  # type: ignore
        elif modelname == "wdsr":
            args = dict(
                scale=cfg.PROBLEM.SUPER_RESOLUTION.UPSCALING if cfg.PROBLEM.TYPE == "SUPER_RESOLUTION" else 1,
                num_filters=32,
                num_res_blocks=8,
                res_block_expansion=6,
                num_channels=cfg.DATA.PATCH_SIZE[-1],
                out_channels=sum(output_channels),
                head_activations=head_activations,
            )
            model = wdsr(**args)  # type: ignore
            callable_model = wdsr  # type: ignore
        elif modelname == "wavelettention":
            args = dict(
                img_size=cfg.DATA.PATCH_SIZE[:ndim],
                in_chans=cfg.DATA.PATCH_SIZE[-1],
                upscale=cfg.PROBLEM.SUPER_RESOLUTION.UPSCALING if cfg.PROBLEM.TYPE == "SUPER_RESOLUTION" else 1,
                embed_dim=cfg.MODEL.WAVELETTENTION_EMBED_DIM,
                depths=cfg.MODEL.WAVELETTENTION_DEPTHS,
                num_heads=cfg.MODEL.WAVELETTENTION_NUM_HEADS,
                window_size=cfg.MODEL.WAVELETTENTION_WINDOW_SIZE,
                compress_ratio=cfg.MODEL.WAVELETTENTION_COMPRESS_RATIO,
                squeeze_factor=cfg.MODEL.WAVELETTENTION_SQUEEZE_FACTOR,
                conv_scale=cfg.MODEL.WAVELETTENTION_CONV_SCALE,
                overlap_ratio=cfg.MODEL.WAVELETTENTION_OVERLAP_RATIO,
                mlp_ratio=cfg.MODEL.WAVELETTENTION_MLP_RATIO,
                upsampler="pixelshuffle",
                ndim=ndim,
            )
            model = Wavelettention(**args)  # type: ignore
            callable_model = Wavelettention  # type: ignore
        elif modelname == "mae":
            args = dict(
                img_size=cfg.DATA.PATCH_SIZE[0],
                patch_size=cfg.MODEL.VIT_TOKEN_SIZE,
                in_chans=cfg.DATA.PATCH_SIZE[-1],
                ndim=ndim,
                embed_dim=cfg.MODEL.VIT_EMBED_DIM,
                depth=cfg.MODEL.VIT_NUM_LAYERS,
                num_heads=cfg.MODEL.VIT_NUM_HEADS,
                decoder_embed_dim=512,
                decoder_depth=8,
                decoder_num_heads=16,
                mlp_ratio=cfg.MODEL.VIT_MLP_RATIO,
                masking_type=cfg.MODEL.MAE_MASK_TYPE,
                mask_ratio=cfg.MODEL.MAE_MASK_RATIO,
                return_just_preds=False,
                device=device.type,
            )
            model = MaskedAutoencoderViT(**args)  # type: ignore
            callable_model = MaskedAutoencoderViT  # type: ignore
        elif modelname == "nafnet":
            if str(cfg.MODEL.NAFNET.GENERATOR_BACKBONE).lower() == "stunet":
                # Aliased: an unaliased import here would make 'build_stunet' local to the whole
                # 'build_model' function, shadowing the global the plain "stunet" branch relies on.
                from biapy.models.stunet import build_stunet as _build_stunet_backbone
                from biapy.models.gan_wrapper import GANGeneratorWrapper as _GANGeneratorWrapper

                extra_model_files.append(os.path.abspath(import_module("biapy.models.gan_wrapper").__file__))
                extra_model_files.append(os.path.abspath(import_module("biapy.models.stunet").__file__))

                stunet_pretrained = cfg.MODEL.STUNET.PRETRAINED
                if stunet_pretrained and cfg.MODEL.LOAD_CHECKPOINT:
                    print(
                        "Skipping the download of STUNet's pretrained weights, as 'MODEL.LOAD_CHECKPOINT' is enabled "
                        "and the checkpoint loaded afterwards would replace them"
                    )
                    stunet_pretrained = False
                stunet_args = dict(
                    image_shape=cfg.DATA.PATCH_SIZE,
                    output_channels=output_channels,
                    variant=cfg.MODEL.STUNET.VARIANT,
                    deep_supervision=False,
                    explicit_activations=False,
                    head_activations=head_activations,
                    output_channel_info=output_channel_info,
                    return_one_tensor=False,
                    pretrained=stunet_pretrained,
                )
                if str(cfg.MODEL.STUNET.VARIANT).lower() == "custom":
                    stunet_args["depth"] = cfg.MODEL.STUNET.DEPTH
                    stunet_args["dims"] = cfg.MODEL.STUNET.DIMS
                    stunet_args["pool_op_kernel_sizes"] = cfg.MODEL.STUNET.POOL_OP_KERNEL_SIZES
                    stunet_args["conv_kernel_sizes"] = cfg.MODEL.STUNET.CONV_KERNEL_SIZES
                generator = _build_stunet_backbone(**stunet_args)  # type: ignore
                extra_dependencies.append(type(generator))

                callable_model = _GANGeneratorWrapper  # type: ignore
                args = dict(
                    generator=generator,
                    discriminator_arch=cfg.MODEL.NAFNET.ARCHITECTURE_D,
                    ndim=ndim,
                    patchgan_base_filters=cfg.MODEL.NAFNET.PATCHGAN.BASE_FILTERS,
                    out_channels=sum(output_channels),
                )
                model = callable_model(**args)  # type: ignore
            else:
                args = dict(
                    img_channel=cfg.DATA.PATCH_SIZE[-1],
                    ndim=ndim,
                    feature_maps=cfg.MODEL.FEATURE_MAPS,
                    drop_values=cfg.MODEL.DROPOUT_VALUES,
                    k_size=cfg.MODEL.KERNEL_SIZE,
                    z_down=cfg.MODEL.Z_DOWN,
                    yx_down=cfg.MODEL.YX_DOWN,
                    isotropy=cfg.MODEL.ISOTROPY,
                    larger_io=cfg.MODEL.LARGER_IO,
                    middle_blk_num=cfg.MODEL.NAFNET.MIDDLE_BLK_NUM,
                    enc_blk_nums=cfg.MODEL.NAFNET.ENC_BLK_NUMS,
                    dec_blk_nums=cfg.MODEL.NAFNET.DEC_BLK_NUMS,
                    dw_expand=cfg.MODEL.NAFNET.DW_EXPAND,
                    ffn_expand=cfg.MODEL.NAFNET.FFN_EXPAND,
                    discriminator_arch=cfg.MODEL.NAFNET.ARCHITECTURE_D,
                    patchgan_base_filters=cfg.MODEL.NAFNET.PATCHGAN.BASE_FILTERS,
                    out_channels=sum(output_channels),
                    head_activations=head_activations,
                )
                callable_model = NAFNet   # type: ignore
                model = callable_model(**args)  # type: ignore
        elif modelname == "rdbm":
            args = dict(
                image_shape=cfg.DATA.PATCH_SIZE,
                output_channels=output_channels,
                base_dim=cfg.MODEL.RDBM.BASE_DIM,
                dim_mults=cfg.MODEL.RDBM.DIM_MULTS,
                timesteps=cfg.MODEL.RDBM.TIMESTEPS,
                sampling_timesteps=cfg.MODEL.RDBM.SAMPLING_TIMESTEPS,
                lamb=cfg.MODEL.RDBM.LAMB,
            )
            callable_model = RDBM  # type: ignore
            model = callable_model(**args)  # type: ignore

    # Initialize the ViT backbone with pretrained weights, if requested. It is done here, and not
    # within the models, so the architectures stay self-contained (e.g. when they are exported to
    # the BioImage Model Zoo, where the weights shipped are the trained ones).
    vit_backbone = cfg.MODEL.UNETR_VIT_MODEL if modelname == "unetr" else cfg.MODEL.VIT_MODEL
    if (
        modelname in ["vit", "unetr", "dpt", "vit_readout"]
        and vit_backbone in vit_backbones_with_weights()
        and cfg.MODEL.VIT_PRETRAINED_WEIGHTS != ""
    ):
        if cfg.MODEL.LOAD_CHECKPOINT:
            print(
                f"Skipping the download of '{vit_backbone}' pretrained weights, as 'MODEL.LOAD_CHECKPOINT' is "
                "enabled and the checkpoint loaded afterwards would replace them"
            )
        else:
            load_pretrained_vit_backbone(model, vit_backbone, cfg.MODEL.VIT_PRETRAINED_WEIGHTS)

    # Check the network created
    model.to(device)
    if cfg.PROBLEM.NDIM == "2D":
        sample_size = (
            1,
            cfg.DATA.PATCH_SIZE[2],
            cfg.DATA.PATCH_SIZE[0],
            cfg.DATA.PATCH_SIZE[1],
        )
    else:
        sample_size = (
            1,
            cfg.DATA.PATCH_SIZE[3],
            cfg.DATA.PATCH_SIZE[0],
            cfg.DATA.PATCH_SIZE[1],
            cfg.DATA.PATCH_SIZE[2],
        )

    summary(
        model,
        input_size=sample_size,
        col_names=("input_size", "output_size", "num_params"),
        depth=10,
        device=device.type,
    )

    # Queue for recursive dependency tracing
    dependency_queue = deque()
    dependency_queue.append(callable_model)
    for dep in extra_dependencies:
        dependency_queue.append(dep)

    collected_sources, all_import_lines, scanned_files = extract_model(
        dependency_queue, [model_file] + extra_model_files
    )
    all_import_lines = merge_import_lines(all_import_lines)

    # Special handling for instance segmentation models with sigma outputs
    if cfg.PROBLEM.TYPE == "INSTANCE_SEG" and "E_sigma" in cfg.PROBLEM.INSTANCE_SEG.DATA_CHANNELS:
        init_embedding_output(model, n_sigma=2 if cfg.PROBLEM.NDIM == "2D" else 3, output_channel_info=output_channel_info)

    return model, str(callable_model.__name__), collected_sources, all_import_lines, scanned_files, args, network_stride  # type: ignore


# Variables outside MODEL that also shape the network: its output heads (how many, their channels, one decoder each),
# the classes, the upsampling and the contrastive projection head. Per PROBLEM.TYPE, plus "all".
ARCH_KEYS_OUTSIDE_MODEL = {
    "all": ["LOSS.CONTRAST.ENABLE", "LOSS.CONTRAST.PROJ_DIM"],
    "SEMANTIC_SEG": ["DATA.N_CLASSES"],
    "INSTANCE_SEG": [
        "DATA.N_CLASSES",
        "PROBLEM.INSTANCE_SEG.CHANNELS_PER_HEAD_INFO",
        "PROBLEM.INSTANCE_SEG.SEPARATED_DECODERS_PER_HEAD",
        "PROBLEM.INSTANCE_SEG.SEPARATED_DECODERS_DIVIDE_FEATURE_MAPS",
    ],
    "DETECTION": [
        "DATA.N_CLASSES",
        "PROBLEM.DETECTION.SEPARATED_DECODERS_PER_HEAD",
        "PROBLEM.DETECTION.SEPARATED_DECODERS_DIVIDE_FEATURE_MAPS",
    ],
    "IMAGE_TO_IMAGE": [
        "PROBLEM.IMAGE_TO_IMAGE.OUTPUT_CHANNELS",
        "PROBLEM.IMAGE_TO_IMAGE.CHANNELS_PER_HEAD_INFO",
        "PROBLEM.IMAGE_TO_IMAGE.SEPARATED_DECODERS_PER_HEAD",
        "PROBLEM.IMAGE_TO_IMAGE.SEPARATED_DECODERS_DIVIDE_FEATURE_MAPS",
    ],
    "SUPER_RESOLUTION": ["PROBLEM.SUPER_RESOLUTION.UPSCALING"],
    "CLASSIFICATION": ["DATA.N_CLASSES"],
}
# MODEL variables that are about this job, not the architecture: kept when the architecture is loaded from a checkpoint
JOB_KEYS_IN_MODEL = ["BMZ", "OUT_CHECKPOINT_FORMAT", "SKIP_UNMATCHED_LAYERS"]


def load_model_arch_from_checkpoint(cfg: CN, checkpoint_cfg: CN):
    """
    Sets in ``cfg`` the model architecture of a checkpoint ("model_arch" in MODEL.ITEMS_TO_LOAD_FROM_CHECKPOINT), so the
    network is built as it was trained (e.g. with its two heads) whatever ``cfg`` says: MODEL (but
    :data:`JOB_KEYS_IN_MODEL`) and the variables outside it that shape the network (:data:`ARCH_KEYS_OUTSIDE_MODEL`).
    A different value of these in ``cfg`` is replaced, with a warning; with MODEL.SKIP_UNMATCHED_LAYERS they are kept
    instead (e.g. to train new heads).

    Parameters
    ----------
    cfg : YACS CN object
        Configuration of the job, modified in place.

    checkpoint_cfg : YACS CN object
        Configuration the checkpoint was trained with, in the current BiaPy version's format.
    """
    from biapy.utils.misc import update_dict_with_existing_keys

    job_keys = {k: cfg.MODEL[k].clone() if isinstance(cfg.MODEL[k], CN) else cfg.MODEL[k] for k in JOB_KEYS_IN_MODEL}
    update_dict_with_existing_keys(cfg["MODEL"], checkpoint_cfg["MODEL"])
    for k, v in job_keys.items():
        cfg["MODEL"][k] = v

    def plain(v):
        return [plain(x) for x in v] if isinstance(v, (list, tuple)) else v

    def lookup(c, key):
        for p in key.split("."):
            c = c[p]
        return c

    keys = ARCH_KEYS_OUTSIDE_MODEL["all"] + ARCH_KEYS_OUTSIDE_MODEL.get(cfg.PROBLEM.TYPE, [])
    for key in keys:
        try:
            saved = lookup(checkpoint_cfg, key)
        except (KeyError, TypeError):
            continue  # older checkpoint without it
        current = lookup(cfg, key)
        if plain(saved) == plain(current):
            continue
        if isinstance(current, tuple) and isinstance(saved, list):
            saved = tuple(saved)
        if cfg.MODEL.SKIP_UNMATCHED_LAYERS:
            print(
                "WARNING: '{}' is {} here but {} in the checkpoint. As MODEL.SKIP_UNMATCHED_LAYERS is set, this "
                "configuration's value is kept: the layers that do not match are not loaded".format(key, current, saved)
            )
            continue
        print(
            "WARNING: '{}' is {} here but {} in the checkpoint: the checkpoint's value is used, as the model "
            "architecture is loaded from it (MODEL.ITEMS_TO_LOAD_FROM_CHECKPOINT)".format(key, current, saved)
        )
        *path, last = key.split(".")
        lookup(cfg, ".".join(path))[last] = saved


def init_embedding_output(model: nn.Module, n_sigma: int = 2, output_channel_info: Optional[List[str]] = None) -> None:
    """
    Initialize the embedding output head(s), mirroring EmbedSeg's ``BranchedERFNet.init_output``.

    Two things are set so training starts from the same point as the original EmbedSeg:

    - **E_offset channels**: weight=0 and bias=0. With ``spatial_emb = tanh(offset) + coords``,
      a zero offset means every pixel's embedding starts exactly at its own coordinate (no
      displacement), which is the stable starting point the original relies on.
    - **E_sigma channels**: weight=0 and bias=1. The loss/clustering compute ``s = exp(sigma * 10)``,
      so bias=1 gives ``s = exp(10) ≈ 22026``, concentrating the soft mask near each object center.

    Reference: ``EmbedSeg/models/BranchedERFNet.py::BranchedERFNet.init_output``.

    Parameters
    ----------
    model : nn.Module
        The model to initialize. Must have a ``heads`` attribute (``nn.Sequential``
        where each element is the Conv layer for one output head).
    n_sigma : int
        Number of sigma channels (equal to the number of spatial dimensions).
    output_channel_info : List[str]
        One string per output head, each a ``"+"``-separated list of channel labels
        produced by ``define_activations_and_channels()``, e.g.
        ``["E_offset_0+E_offset_1+E_sigma_0+E_sigma_1+E_seediness"]``.
    """
    if output_channel_info is None:
        raise ValueError("output_channel_info must be provided to initialize embedding output")

    # Find which head and which offset within that head the E_offset / E_sigma channels start at.
    # E_offset and E_sigma always live in the same head (the instance decoder), with E_offset first.
    offset_head_idx = None
    offset_offset = None
    sigma_head_idx = None
    sigma_offset = None
    for head_idx, head_info in enumerate(output_channel_info):
        for ch_offset, ch_name in enumerate(head_info.split("+")):
            if offset_offset is None and ch_name.startswith("E_offset_"):
                offset_head_idx = head_idx
                offset_offset = ch_offset
            if sigma_offset is None and ch_name.startswith("E_sigma_"):
                sigma_head_idx = head_idx
                sigma_offset = ch_offset
        if sigma_head_idx is not None:
            break

    if sigma_head_idx is None:
        raise ValueError(
            "Could not find E_sigma channels in output_channel_info: {}".format(output_channel_info)
        )
    if offset_head_idx is None:
        raise ValueError(
            "Could not find E_offset channels in output_channel_info: {}".format(output_channel_info)
        )

    with torch.no_grad():
        # E_offset: weight=0, bias=0  -> initial embedding = pixel coordinate (no displacement)
        offset_conv = model.heads[offset_head_idx]
        print(
            "Initialize embedding offset channels: head {}, output indices [{}:{}], "
            "conv weight size: {}".format(offset_head_idx, offset_offset, offset_offset + n_sigma, offset_conv.weight.size())
        )
        offset_conv.weight[offset_offset : offset_offset + n_sigma].fill_(0)
        offset_conv.bias[offset_offset : offset_offset + n_sigma].fill_(0)

        # E_sigma: weight=0, bias=1  -> s = exp(sigma*10) = exp(10) at init (tight Gaussians)
        sigma_conv = model.heads[sigma_head_idx]
        print(
            "Initialize embedding sigma channels: head {}, output indices [{}:{}], "
            "conv weight size: {}".format(sigma_head_idx, sigma_offset, sigma_offset + n_sigma, sigma_conv.weight.size())
        )
        sigma_conv.weight[sigma_offset : sigma_offset + n_sigma].fill_(0)
        sigma_conv.bias[sigma_offset : sigma_offset + n_sigma].fill_(1)

def extract_model(
    dependency_queue: deque, model_file: str | List[str]
) -> Tuple[Dict[str, str], set, List[str]]:
    """
    Extract the source code of the model and its dependencies, ensuring
    dependencies are ordered before the definition that uses them.

    Parameters
    ----------
    dependency_queue : deque
        Queue of model dependencies to be processed.

    model_file : str or list of str
        Path to the main model file, or a list of files for a model composed across several files.

    Returns
    -------
    collected_sources : dict
        Dictionary containing the source code of the collected model dependencies,
        ordered so that dependencies appear before the main model.

    all_import_lines : set
        Set of all external import lines found in the model and its dependencies.

    scanned_files : list
        List of all files that were scanned for dependencies.
    """
    visited_files = set()
    visited_names = set()
    collected_sources: Dict[str, str] = {}
    all_import_lines = set()
    scanned_files = []
    queue = list(model_file) if isinstance(model_file, (list, tuple)) else [model_file]

    # {name: source_code} for all class/function/constant definitions
    name_to_source: Dict[str, str] = {}
    # {name: file that defined it}, used to detect ambiguous names across scanned files
    name_owner: Dict[str, str] = {}

    # === Step 1: Scan all relevant files and build name → source map ===
    while queue:
        filepath = os.path.abspath(queue.pop())
        if filepath in visited_files:
            continue
        visited_files.add(filepath)
        scanned_files.append(filepath)

        with open(filepath, "r", encoding="utf-8") as f:
            source_lines = f.readlines()
        source_text = "".join(source_lines)
        tree = ast.parse(source_text, filename=filepath)

        biapy_module_names = []

        for node in ast.walk(tree):
            # Import parsing
            if isinstance(node, ast.Import):
                for alias in node.names:
                    mod = alias.name
                    full = f"import {mod}" + (f" as {alias.asname}" if alias.asname else "")
                    if mod.startswith("biapy"):
                        biapy_module_names.append(mod)
                    else:
                        all_import_lines.add(full)
            elif isinstance(node, ast.ImportFrom):
                mod = node.module
                if not mod:
                    continue
                names = ", ".join(
                    f"{alias.name}" + (f" as {alias.asname}" if alias.asname else "") for alias in node.names
                )
                full = f"from {mod} import {names}"
                if mod.startswith("biapy"):
                    biapy_module_names.append(mod)
                else:
                    all_import_lines.add(full)

        # Extract all top-level definitions and map name → source. Classes and functions
        # are taken from their first decorator (if any) up to `end_lineno`, so decorated
        # definitions are not truncated. Module-level constants are collected too, as a
        # class/function body may reference them and they would otherwise be missing from
        # the generated file.
        for _node in tree.body:
            if isinstance(_node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
                defined_names = [_node.name]
                # Decorators live above the `def`/`class` line, so they must be included
                # explicitly: `_node.lineno` points at the `def`/`class` keyword.
                start_line = min([d.lineno for d in _node.decorator_list] + [_node.lineno]) - 1
            elif isinstance(_node, ast.Assign):
                defined_names = []
                for target in _node.targets:
                    if isinstance(target, ast.Name):
                        defined_names.append(target.id)
                    elif isinstance(target, (ast.Tuple, ast.List)):
                        defined_names += [e.id for e in target.elts if isinstance(e, ast.Name)]
                start_line = _node.lineno - 1
            elif isinstance(_node, ast.AnnAssign) and isinstance(_node.target, ast.Name):
                defined_names = [_node.target.id]
                start_line = _node.lineno - 1
            else:
                continue

            source = "".join(source_lines[start_line : _node.end_lineno])
            for name in defined_names:
                # A name defined by two different scanned files cannot be resolved: the
                # flat map would silently keep one body and the generated file would be
                # wrong in a way that still imports cleanly. Fail loudly instead.
                if name_owner.get(name, filepath) != filepath:
                    raise RuntimeError(
                        "Cannot generate a self-contained model file: '{}' is defined both in "
                        "{} and in {}. Rename one of them so every top-level symbol shipped "
                        "with BiaPy is unique.".format(name, name_owner[name], filepath)
                    )
                name_owner[name] = filepath
                name_to_source[name] = source

        # Follow BiaPy module imports (if file-based)
        visited = set()
        for name in biapy_module_names:
            if name in visited:
                continue
            visited.add(name)
            try:
                from importlib.util import find_spec

                spec = find_spec(name)
                if spec and spec.origin and os.path.isfile(spec.origin):
                    queue.append(spec.origin)
            except Exception as e:
                warnings.warn(f"Failed to resolve {name}: {e}")

    # === Step 2: Traverse the dependency tree, emitting each definition after its dependencies ===
    # The order is not the discovery order: the generated file is executed top to bottom, so a
    # definition whose body is evaluated at import time (a module-level constant, a base class,
    # a decorator or a default argument) must appear after everything it references. For instance
    # `VIT_BACKBONES` builds its "sam3_vit" entry out of `SAM3_VIT_PARAMS`, and writing it
    # first raises a NameError as soon as the model file is imported. A post-order DFS gives that
    # guarantee whatever the order in which the names show up.
    definition_list: List[Tuple[str, str]] = []

    class NameVisitor(ast.NodeVisitor):
        def __init__(self):
            self.names = []

        def visit_Name(self, node):
            self.names.append(node.id)
            self.generic_visit(node)

        def visit_Attribute(self, node):
            if isinstance(node.value, ast.Name):
                self.names.append(node.value.id)
            self.generic_visit(node)

    def collected_dependencies(source: str) -> List[str]:
        """Names referenced by ``source`` that are defined in one of the scanned files."""
        visitor = NameVisitor()
        visitor.visit(ast.parse(source))
        deps, seen = [], set()
        for dep_name in visitor.names:
            if dep_name in name_to_source and dep_name not in seen:
                seen.add(dep_name)
                deps.append(dep_name)
        return deps

    # Names whose dependencies are still being emitted. Reaching one again means the references
    # form a cycle (mutually recursive functions, a class using another one that uses it back).
    # No ordering can satisfy both sides, and none is needed: those lookups happen when the code
    # runs, not while the module is being executed.
    in_progress = set()

    def emit(name: str):
        if name in visited_names:
            return
        source = name_to_source.get(name)
        if not source:
            warnings.warn(f"Source not found for {name}")
            visited_names.add(name)
            return

        in_progress.add(name)
        for dep_name in collected_dependencies(source):
            if dep_name != name and dep_name not in in_progress:
                emit(dep_name)
        in_progress.discard(name)

        visited_names.add(name)
        definition_list.append((name, source))

    while dependency_queue:
        emit(dependency_queue.pop().__name__)

    # === Step 3: Populate collected_sources, keeping the dependencies-first order ===
    # A single statement can define several names (e.g. `A, B = 1, 2`), so its source is
    # emitted only once.
    emitted_sources = set()
    for name, source in definition_list:
        if source in emitted_sources:
            continue
        emitted_sources.add(source)
        collected_sources[name] = source

    # === Step 4: Ensure nothing shipped still reaches back into BiaPy ===
    # Only the `import biapy...` statements written at the top of a file are recognised in
    # Step 1 and replaced by the inlined definitions. A reference made any other way (an
    # `importlib.import_module("biapy...")` call, an import inside a function body) is copied
    # verbatim into the generated file, which then silently needs BiaPy installed to be
    # imported: the package still builds, and it only breaks later, for whoever consumes it.
    for name, source in collected_sources.items():
        references = biapy_references(source)
        if references:
            raise RuntimeError(
                "Cannot generate a self-contained model file: '{}' (defined in {}) reaches BiaPy at "
                "runtime through {}, which cannot be inlined. Import what it needs with a plain "
                "`from biapy... import ...` at the top of the file instead.".format(
                    name, name_owner[name], ", ".join(sorted(set(references)))
                )
            )

    return collected_sources, sorted(all_import_lines), scanned_files


def biapy_references(source: str) -> List[str]:
    """
    Find the references to BiaPy in ``source`` that ``extract_model()`` cannot inline.

    Top-level ``import biapy...`` statements are resolved by following the module and
    inlining the definitions it provides, so they are not reported here. Everything else
    survives into the generated file as-is and keeps it tied to a BiaPy installation.

    Parameters
    ----------
    source : str
        Source code of a single definition, as collected by ``extract_model()``.

    Returns
    -------
    references : list of str
        The BiaPy modules referenced, empty when the source is self-contained.
    """
    references = []
    for node in ast.walk(ast.parse(source)):
        # Imports nested in a function/class body: the module is scanned, but the statement
        # itself remains in the source that gets written out.
        if isinstance(node, ast.Import):
            references += [alias.name for alias in node.names if alias.name.split(".")[0] == "biapy"]
        elif isinstance(node, ast.ImportFrom):
            if node.module and node.module.split(".")[0] == "biapy":
                references.append(node.module)
        # Dynamic imports: the module is named by a string, so Step 1 never sees it.
        elif isinstance(node, ast.Call):
            func = node.func
            func_name = func.attr if isinstance(func, ast.Attribute) else getattr(func, "id", None)
            if func_name in ("import_module", "__import__"):
                for arg in node.args:
                    if isinstance(arg, ast.Constant) and isinstance(arg.value, str):
                        if arg.value.split(".")[0] == "biapy":
                            references.append(arg.value)
        # Use of the package itself, e.g. `biapy.__version__`.
        elif isinstance(node, ast.Name) and node.id == "biapy":
            references.append("biapy")

    return references


def merge_import_lines(import_lines: List[str]) -> List[str]:
    """
    Merge import lines by grouping them by module and sorting names within each module.

    Parameters
    ----------
    import_lines : list of str
        List of import lines to be merged.

    Returns
    -------
    merged : list of str
        Merged import lines, sorted and grouped by module.
    """
    grouped = defaultdict(set)
    standalone_imports = set()

    for line in import_lines:
        line = line.strip()
        if line.startswith("import "):
            # Regular import, keep it as-is
            standalone_imports.add(line)
        elif line.startswith("from "):
            try:
                parts = line.split(" import ")
                mod = parts[0][5:].strip()  # remove "from "
                names = parts[1].split(",")
                for name in names:
                    grouped[mod].add(name.strip())
            except Exception as e:
                warnings.warn(f"Could not parse import line '{line}': {e}")
        else:
            standalone_imports.add(line)

    merged = []

    for mod, names in grouped.items():
        sorted_names = sorted(names)
        merged.append(f"from {mod} import {', '.join(sorted_names)}")

    merged.extend(sorted(standalone_imports))
    return sorted(merged)

def adapt_bmz_model_kwargs(model_kwargs: Dict, model_to_consume: bool) -> Dict:
    """
    Adapt BMZ model arguments to be compatible with BiaPy's model building functions.

    Parameters
    ----------
    model_kwargs : dict
        Dictionary of model arguments to be adapted.

    model_to_consume : bool
        Whether the model is being adapted for consumption (True) or for exporting (False).

    Returns
    -------
    adapted_args : dict
        Dictionary of adapted arguments ready to be passed to the model building function.
    """
    adapted_args = model_kwargs.copy()

    if "explicit_activations" in model_kwargs:
        adapted_args["explicit_activations"] = not model_to_consume
    if "return_just_preds" in model_kwargs:
        adapted_args["return_just_preds"] = not model_to_consume
    if "return_one_tensor" in model_kwargs:
        adapted_args["return_one_tensor"] = not model_to_consume

    return adapted_args

def get_bmz_model_kwargs(model: ModelDescr_v0_4 | ModelDescr_v0_5) -> Dict:
    """
    Get the PyTorch state dict weight specification from a BMZ model description.

    Parameters
    ----------
    model : ModelDescr_v0_4 | ModelDescr_v0_5
        BMZ model description.

    Returns
    -------
    model_kwargs : dict
        Dictionary of model arguments extracted from the BMZ model description, ready to be adapted for BiaPy's model building functions.
    """
    assert model.weights.pytorch_state_dict
    weight_spec = model.weights.pytorch_state_dict
    if isinstance(weight_spec, v0_4.PytorchStateDictWeightsDescr):
        return weight_spec.kwargs
    elif isinstance(weight_spec, v0_5.PytorchStateDictWeightsDescr):
        return weight_spec.architecture.kwargs
    else:
        raise ValueError("Unsupported weight specification type in BMZ model description.")

def update_bmz_model_kwargs_to_biapy(new_biapy_model_kwargs: Dict, model: ModelDescr_v0_4 | ModelDescr_v0_5):
    """
    Build a model from Bioimage Model Zoo (BMZ).

    Parameters
    ----------
    new_biapy_model_kwargs : dict
        Dictionary of model arguments as expected by BiaPy's model building functions.

    model : ModelDescr
        BMZ model RDF that contains all the information of the model.

    Returns
    -------
    bmz_model_kwargs : dict
        Updated dictionary of model arguments to be used in the BMZ model RDF, ensuring compatibility with BiaPy.
    """
    bmz_model_kwargs = get_bmz_model_kwargs(model)
    for k, v in new_biapy_model_kwargs.items():
        if k in bmz_model_kwargs:
            if bmz_model_kwargs[k] != new_biapy_model_kwargs[k]:
                print(f"    Updating BMZ model argument '{k}' from '{bmz_model_kwargs[k]}' to '{new_biapy_model_kwargs[k]}'")
                bmz_model_kwargs[k] = new_biapy_model_kwargs[k]
        else:
            print(f"    Adding new argument '{k}' with value '{v}'")
            bmz_model_kwargs[k] = v
    return bmz_model_kwargs

# bioimageio.spec finds a zoo model by its id (e.g. "playful-scorpion") only through Hypha's ".../files/rdf.yaml" and,
# failing that, an id_map.json that is no longer updated (since 2025-09). But the zoo stores the description of a model
# with the name it was uploaded with ("bioimageio.yaml" in many recent ones), so those models are found by looking for it
# among the model's files.
BMZ_HYPHA_FILES_URL = "https://hypha.aicell.io/bioimage-io/artifacts/{}/files/"
# Names the description of a zoo model usually has, tried first; any other YAML file of the model is checked after them
BMZ_DESCRIPTION_NAMES = ["rdf.yaml", "bioimageio.yaml"]
# Description URL found for each model id (the search checks many models, and the same model is loaded several times)
_bmz_description_urls: Dict[str, str] = {}
# bioimageio.spec's YAML parser is not thread-safe: descriptions loaded at the same time (e.g. the models checked in
# parallel by BiaPy-Fiji's search) mix up their parsing and fail at random, so they are loaded one at a time
_load_description_lock = threading.Lock()


def _locked_load_description(source: str, **kwargs):
    """:func:`bioimageio.spec.load_description`, one call at a time (see :data:`_load_description_lock`)."""
    with _load_description_lock:
        return load_description(source, **kwargs)


def bmz_model_files(model_id: str, timeout: int = 30) -> List[Dict]:
    """
    Files of a BioImage Model Zoo model, as the zoo lists them.

    Parameters
    ----------
    model_id : str
        Model id (nickname), e.g. ``"playful-scorpion"``.

    timeout : int
        Timeout of the HTTP request in seconds.

    Returns
    -------
    files : list of dict
        Each file's ``name``, ``size`` (bytes) and ``last_modified``.

    Raises
    ------
    requests.RequestException
        If they could not be listed (e.g. no connection).
    """
    r = requests.get(BMZ_HYPHA_FILES_URL.format(model_id), timeout=timeout)
    r.raise_for_status()
    return [
        {"name": str(f["name"]), "size": int(f.get("size") or 0), "last_modified": f.get("last_modified")}
        for f in r.json()
        if isinstance(f, dict) and f.get("type", "file") == "file"
    ]


# Folder where download_bmz_model keeps the zoo models, one folder per model id (the system's cache folder)
BMZ_MODELS_CACHE = os.path.join(str(pooch.os_cache("biapy")), "bmz_models")
# Written in a model's folder once all its files are there: the files of the zoo it has and its description
BMZ_DOWNLOADED_FILE = "biapy_download.json"


def downloaded_bmz_model(model_id: str, folder: Optional[str] = None) -> Optional[str]:
    """
    Description of a zoo model downloaded with :func:`download_bmz_model`, or ``None`` if it was not (completely).

    Parameters
    ----------
    model_id : str
        Model id (nickname).

    folder : str, optional
        Folder of the model. By default ``BMZ_MODELS_CACHE/<model_id>``.

    Returns
    -------
    path : str or None
        Path of its description (to use as ``MODEL.BMZ.SOURCE_MODEL_ID``).
    """
    folder = folder or os.path.join(BMZ_MODELS_CACHE, model_id)
    try:
        with open(os.path.join(folder, BMZ_DOWNLOADED_FILE), "r", encoding="utf8") as f:
            path = os.path.join(folder, yaml.safe_load(f)["description"])
    except Exception:
        return None
    return path if os.path.isfile(path) else None


def download_bmz_model(
    model_id: str,
    folder: Optional[str] = None,
    callback: Optional[Callable[[int, int], Any]] = None,
    timeout: int = 30,
) -> str:
    """
    Downloads the files of a BioImage Model Zoo model, to load it later without the network (and much faster): its
    description, as ``MODEL.BMZ.SOURCE_MODEL_ID``. The files already downloaded and unchanged in the zoo are kept; with
    no connection, the model downloaded before is used.

    Parameters
    ----------
    model_id : str
        Model id (nickname), e.g. ``"playful-scorpion"``.

    folder : str, optional
        Where to put its files. By default ``BMZ_MODELS_CACHE/<model_id>``, in the system's cache folder.

    callback : callable, optional
        Called as ``callback(bytes_done, bytes_total)`` while downloading.

    timeout : int
        Timeout of each HTTP request in seconds.

    Returns
    -------
    path : str
        Path of the model's description.
    """
    folder = folder or os.path.join(BMZ_MODELS_CACHE, model_id)
    marker = os.path.join(folder, BMZ_DOWNLOADED_FILE)
    try:
        files = bmz_model_files(model_id, timeout=timeout)
    except requests.RequestException:
        path = downloaded_bmz_model(model_id, folder)
        if path is None:
            raise
        return path
    try:
        with open(marker, "r", encoding="utf8") as f:
            had = {(x["name"], x["size"], x["last_modified"]) for x in yaml.safe_load(f)["files"]}
    except Exception:
        had = set()
    todo = [
        f
        for f in files
        if (f["name"], f["size"], f["last_modified"]) not in had or not os.path.isfile(os.path.join(folder, f["name"]))
    ]
    os.makedirs(folder, exist_ok=True)
    # The files that are there, and the description once they all are (downloaded_bmz_model)
    kept = [f for f in files if f not in todo]

    def save(description=None):
        with open(marker, "w", encoding="utf8") as out:
            yaml.safe_dump({"description": description, "files": kept}, out)

    total, done = sum(f["size"] for f in todo), 0
    base = BMZ_HYPHA_FILES_URL.format(model_id)
    for f in todo:
        part = os.path.join(folder, f["name"] + ".part")
        with requests.get(base + f["name"], stream=True, timeout=timeout) as r:
            r.raise_for_status()
            with open(part, "wb") as out:
                for chunk in r.iter_content(chunk_size=1 << 20):
                    out.write(chunk)
                    done += len(chunk)
                    if callback is not None:
                        callback(done, total)
        os.replace(part, os.path.join(folder, f["name"]))
        kept.append(f)
        save()
    url = find_bmz_description_url(model_id, timeout=timeout)
    if url is None:
        raise ValueError("The BioImage Model Zoo model '{}' has no description among its files".format(model_id))
    save(url.rsplit("/", 1)[-1])
    return os.path.join(folder, url.rsplit("/", 1)[-1])


def find_bmz_description_url(model_id: str, timeout: int = 30) -> Optional[str]:
    """
    URL of the description (RDF) of a BioImage Model Zoo model among its files, whatever its name.

    Parameters
    ----------
    model_id : str
        Model id (nickname), e.g. ``"playful-scorpion"``.

    timeout : int
        Timeout of each HTTP request in seconds.

    Returns
    -------
    url : str or None
        URL of the description, or ``None`` if the model has none (or its files could not be listed).
    """
    if model_id in _bmz_description_urls:
        return _bmz_description_urls[model_id]
    base = BMZ_HYPHA_FILES_URL.format(model_id)
    try:
        files = bmz_model_files(model_id, timeout=timeout)
    except Exception:
        return None
    names = [str(f.get("name", "")) for f in files]
    yamls = [n for n in names if n.lower().endswith((".yaml", ".yml"))]
    candidates = [n for n in BMZ_DESCRIPTION_NAMES if n in yamls]
    candidates += sorted(n for n in yamls if n not in candidates)
    for name in candidates:
        try:
            r = requests.get(base + name, timeout=timeout)
            r.raise_for_status()
            content = yaml.safe_load(r.text)
        except Exception:
            continue
        # A description has its resource type and format version (environment.yaml and others don't)
        if isinstance(content, dict) and content.get("type") and content.get("format_version"):
            _bmz_description_urls[model_id] = base + name
            return base + name
    return None


def _load_description(source: str, **kwargs):
    """
    :func:`bioimageio.spec.load_description` that also finds the zoo models whose description is not called
    ``rdf.yaml`` (see :func:`find_bmz_description_url`).

    Parameters
    ----------
    source : str
        Model id, URL or file, as for :func:`bioimageio.spec.load_description`.

    **kwargs
        Passed to :func:`bioimageio.spec.load_description`.

    Returns
    -------
    description : ResourceDescr
        The description loaded.
    """
    url = _bmz_description_urls.get(source)
    if url is not None:
        return _locked_load_description(url, **kwargs)
    try:
        return _locked_load_description(source, **kwargs)
    except Exception as e:
        if os.path.exists(source) or not re.fullmatch(r"[a-z0-9]+(-[a-z0-9]+)+", str(source)):
            raise
        url = find_bmz_description_url(source)
        if url is None:
            raise
        try:
            return _locked_load_description(url, **kwargs)
        except Exception:
            raise e


def load_bmz_model_description(source: str) -> ModelDescr_v0_4 | ModelDescr_v0_5:
    """
    Description of a BioImage Model Zoo model (its id, e.g. "affable-shark", URL or file), checked: when it can't be
    validated (e.g. a file failed to download, or the model needs a newer bioimageio.spec) bioimageio returns an
    invalid description instead of failing, which would only break later. Here it fails with the reason.

    Parameters
    ----------
    source : str
        Model to load (``MODEL.BMZ.SOURCE_MODEL_ID``).

    Returns
    -------
    model : ModelDescr
        The model's description.
    """
    import bioimageio.spec

    description = _load_description(source)
    if not isinstance(description, (ModelDescr_v0_4, ModelDescr_v0_5)):
        try:
            details = description.validation_summary.format()
        except Exception:
            details = str(description)
        if "'index_key' is expected" in details:  # bioimageio.spec < 0.5.14.3 with pydantic 2.14+
            import pydantic

            raise ValueError(
                "The BioImage Model Zoo model '{}' could not be loaded: pydantic {} is not compatible with "
                "bioimageio.spec {}. Install an older pydantic with: pip install \"pydantic<2.14\"".format(
                    source, pydantic.VERSION, bioimageio.spec.__version__
                )
            )
        raise ValueError(
            "The BioImage Model Zoo model '{}' could not be loaded (bioimageio.spec {}). If a file failed to download, "
            "run it again; otherwise the model may need another version of bioimageio.spec. Details:\n{}".format(
                source, bioimageio.spec.__version__, details
            )
        )
    return description


def build_bmz_model(cfg: CN, model: ModelDescr_v0_4 | ModelDescr_v0_5, device: torch.device) -> nn.Module:
    """
    Build a model from Bioimage Model Zoo (BMZ).

    Parameters
    ----------
    cfg : YACS configuration
        Running configuration.

    model : ModelDescr
        BMZ model RDF that contains all the information of the model.

    device : Torch device
        Device used.

    Returns
    -------
    model_instance : Torch model
        Torch model.
    """
    assert model.weights.pytorch_state_dict
    # Adapt the kwargs on (shallow) copies, so the original description, which is used as is when exporting the
    # model again, is not changed. Not a deep copy: it would validate again the description's relative paths
    weight_spec = model.weights.pytorch_state_dict
    if isinstance(weight_spec, v0_4.PytorchStateDictWeightsDescr):
        weight_spec = weight_spec.model_copy(
            update={"kwargs": adapt_bmz_model_kwargs(weight_spec.kwargs, model_to_consume=True)}
        )
    elif isinstance(weight_spec, v0_5.PytorchStateDictWeightsDescr):
        architecture = weight_spec.architecture.model_copy(
            update={"kwargs": adapt_bmz_model_kwargs(weight_spec.architecture.kwargs, model_to_consume=True)}
        )
        weight_spec = weight_spec.model_copy(update={"architecture": architecture})

    model_instance = load_torch_model(weight_spec, load_state=True, devices=[device])

    # Check the network created
    if cfg.PROBLEM.NDIM == "2D":
        sample_size = (
            1,
            cfg.DATA.PATCH_SIZE[2],
            cfg.DATA.PATCH_SIZE[0],
            cfg.DATA.PATCH_SIZE[1],
        )
    else:
        sample_size = (
            1,
            cfg.DATA.PATCH_SIZE[3],
            cfg.DATA.PATCH_SIZE[0],
            cfg.DATA.PATCH_SIZE[1],
            cfg.DATA.PATCH_SIZE[2],
        )
    summary(
        model_instance,
        input_size=sample_size,
        col_names=("input_size", "output_size", "num_params"),
        depth=10,
        device=device.type,
    )

    return model_instance

def is_biapy_model(model: ModelDescr_v0_4 | ModelDescr_v0_5) -> bool:
    """
    Check if a model is a BiaPy model by looking for: 
        1) the presence of "danifranco" in the GitHub username or "Daniel Franco" in the author name.
        2) the presence of "biapy" in the model tags.
        3) the presence of a citation with the text "BiaPy: accessible deep learning on bioimages" in the citations of the model.

    Parameters
    ----------
    model : ModelDescr_v0_4 | ModelDescr_v0_5
        The model to check.

    Returns
    -------
    bool
        True if the model is a BiaPy model, False otherwise.
    """
    try:
        # Check authors for "danifranco" GitHub username or "Daniel Franco" name
        for author in model.authors:
            github_username = author.github_user if hasattr(author, "github_user") else ""
            author_name = author.name if hasattr(author, "name") else ""
            if github_username == "danifranco" or author_name in ["Daniel Franco-Barranco", "Daniel Franco Barranco", "Daniel Franco"]:
                return True
            
        tags = model.tags if hasattr(model, "tags") else [""]
        if "biapy" in tags:
            return True

        for cite in model.cite:
            cite_text = cite.text if hasattr(cite, "text") else ""
            if "BiaPy: accessible deep learning on bioimages" == cite_text:
                return True
    except Exception as e:
        warnings.warn(f"Could not determine if model is a BiaPy model due to error: {e}")

    return False

def find_bmz_models(
    model_ID: Optional[str] = None,
    url: str = "https://hypha.aicell.io/bioimage-io/artifacts/bioimage.io/children?limit=1000000",
    timeout: int = 30,
):
    """
    Query the BioImage.IO Hypha API for *models* and return those whose
    nickname/id/rdf_source contains `model_ID` (case-insensitive).

    Returns list of dicts with: id, alias, nickname, rdf_source, version,
    format_version, artifact_path (id used as path), and a few handy urls.

    Parameters
    ----------
    model_ID : str
        Model identifier. It can be either its ``DOI`` or ``nickname``. Leave it as None
        to get all available models.

    url : str
        URL to the BioImage.IO Hypha API endpoint to query for models.

    timeout : int
        Timeout for the HTTP request in seconds.

    Returns
    -------
    out : list of dict
        List of dictionaries containing model information. Each dictionary has the following
        keys: `id`, `alias`, `nickname`, `rdf_source`, `version`, `format_version`,
        `artifact_path`, `urls` (which contains `covers` and `documentation` URLs), and `raw`
        (the original item from the API response).
    """
    q = str(model_ID).lower() if model_ID else None

    r = requests.get(url, timeout=timeout)
    r.raise_for_status()
    items = r.json()

    if isinstance(items, dict) and "children" in items:
        items = items["children"]

    out = []
    for it in items or []:
        if (it or {}).get("type") != "model":
            continue

        # Pull common fields defensively from the manifest config
        cfg = ((it.get("manifest") or {}).get("config")) or {}
        b = cfg.get("bioimageio") or {}
        nickname = b.get("nickname") or it.get("alias")
        rdf_source = b.get("rdf_source") or b.get("source")  # some deployments use 'source'
        version = b.get("version") or cfg.get("version") or it.get("version")
        format_version = b.get("format_version") or cfg.get("format_version")

        # Build haystack for matching (old behavior)
        hay = [
            nickname or "",
            it.get("id") or "",
            rdf_source or "",
        ]
        if q and not any(q in h.lower() for h in hay):
            continue

        out.append(
            {
                "artifact_path": it.get("id"),  # usable as path for other calls
                "id": it.get("id"),
                "alias": it.get("alias"),
                "nickname": nickname,
                "rdf_source": rdf_source,
                "version": version,
                "format_version": format_version,
                "urls": {
                    "covers": (b.get("thumbnails") or {}),
                    "documentation": b.get("documentation"),
                },
                "raw": it,  # keep the original item in case you need more fields
            }
        )

    return out


def read_local_bmz_model(path: str) -> Dict:
    """
    Read a local BMZ package into the same structure :func:`find_bmz_models` returns.

    Parameters
    ----------
    path : str
        Package ``.zip``, its folder or its ``rdf.yaml``/``bioimageio.yaml``.

    Returns
    -------
    model : dict
        RDF in ``["raw"]["manifest"]`` and ``path`` as ``nickname``.
    """
    rdf_names = ["rdf.yaml", "bioimageio.yaml"]
    if os.path.isdir(path):
        rdf_file = next((os.path.join(path, n) for n in rdf_names if os.path.isfile(os.path.join(path, n))), None)
        if rdf_file is None:
            raise ValueError(f"No BMZ model description ({' or '.join(rdf_names)}) found in folder: {path}")
        with open(rdf_file, "r", encoding="utf-8") as f:
            rdf = yaml.safe_load(f)
    elif path.lower().endswith(".zip"):
        import zipfile

        with zipfile.ZipFile(path) as z:
            rdf_file = next((n for n in z.namelist() if os.path.basename(n) in rdf_names), None)
            if rdf_file is None:
                raise ValueError(f"No BMZ model description ({' or '.join(rdf_names)}) found in package: {path}")
            rdf = yaml.safe_load(z.read(rdf_file))
    else:
        with open(path, "r", encoding="utf-8") as f:
            rdf = yaml.safe_load(f)
    if not isinstance(rdf, dict) or rdf.get("type") != "model":
        raise ValueError(f"'{path}' does not describe a BMZ model")
    return {"nickname": path, "alias": None, "raw": {"manifest": rdf}}


# BiaPy's instance channel codes that a model can output
BIAPY_INSTANCE_CHANNELS = [
    "F", "B", "P", "C", "H", "V", "Z", "Db", "Dc", "Dn", "D", "R", "T", "A", "M",
    "E_offset", "E_sigma", "E_seediness", "Gv", "Gh", "Gz", "F_pre", "F_post", "F_cleft",
]


def _bmz_instance_channel_codes(rdf: Dict) -> Optional[List[str]]:
    """
    BiaPy channel codes of a BMZ model's single output, if its channels are named with them.

    The output of a model decoded with Cellpose's flow post-processing is described after it (one channel with the
    instances), so the codes of its raw output are taken from its architecture (see
    :func:`_bmz_cellpose_channel_codes`).
    """
    outputs = rdf.get("outputs") or []
    if len(outputs) != 1:
        return None
    cellpose_codes = _bmz_cellpose_channel_codes(rdf)
    if cellpose_codes is not None:
        return cellpose_codes
    for axis in outputs[0].get("axes") or []:
        if isinstance(axis, dict) and axis.get("type") == "channel":
            names = [str(n) for n in axis.get("channel_names") or []]
            if names and all(n in BIAPY_INSTANCE_CHANNELS for n in names):
                return names
    return None


# BMZ post-processing that turns Cellpose's flows into instances. bioimageio.core imports 'cellpose' only to run it
# and BiaPy never runs it (it decodes the flows itself), so 'cellpose' can be in the environment of a BiaPy model that
# declares it without being installed with BiaPy (see check_bmz_model_compatibility()).
BMZ_CELLPOSE_POSTPROCESSING = "cellpose_flow_dynamics"

# Raw output channels the 'cellpose_flow_dynamics' post-processing reads, in its order: vertical flow, horizontal
# flow (both x5, as Cellpose's) and cell probability
BMZ_CELLPOSE_CHANNELS = ["Gv", "Gh", "F"]

# Dependencies of a BMZ model's environment not checked when consuming it: PyTorch is already BiaPy's
BMZ_DEPENDENCY_ALLOWLIST = {"pytorch", "torch", "pytorch-cuda", "pytorch-mutex", "torchvision"}


def _bmz_output_postprocessing_ids(rdf: Dict) -> List[str]:
    """IDs of the post-processing steps of all the outputs of a BMZ model RDF."""
    ids = []
    for output in rdf.get("outputs") or []:
        if not isinstance(output, dict):
            continue
        for step in output.get("postprocessing") or []:
            if isinstance(step, dict) and step.get("id"):
                ids.append(str(step["id"]))
    return ids


def _bmz_cellpose_channel_codes(rdf: Dict) -> Optional[List[str]]:
    """
    BiaPy channel codes of the raw output of a BMZ model decoded with 'cellpose_flow_dynamics'.

    They come from the ``output_channel_info`` of its architecture, as BiaPy exports it (e.g. ``["Gv+Gh+F"]``), or, if
    the architecture has no such argument, from the ``representation:`` line of its description (e.g.
    ``representation: Gv+Gh+F``), as BiaPy writes it too.

    Parameters
    ----------
    rdf : dict
        BMZ model RDF.

    Returns
    -------
    codes : list of str or None
        The channel codes, or ``None`` if the model does not use that post-processing or its architecture does not
        name its output channels with BiaPy's codes.
    """
    if BMZ_CELLPOSE_POSTPROCESSING not in _bmz_output_postprocessing_ids(rdf):
        return None
    weights = (rdf.get("weights") or {}).get("pytorch_state_dict") or {}
    architecture = weights.get("architecture") if isinstance(weights, dict) else None
    kwargs = (architecture.get("kwargs") if isinstance(architecture, dict) else None) or weights.get("kwargs") or {}
    info = kwargs.get("output_channel_info") if isinstance(kwargs, dict) else None
    if info is not None:
        if not isinstance(info, list) or len(info) != 1:
            return None
        representation = str(info[0])
    else:
        match = re.search(r"representation:\s*(\S+)", str(rdf.get("description") or ""))
        if match is None:
            return None
        representation = match.group(1)
    codes = [c.strip() for c in representation.split("+")]
    return codes if all(c in BIAPY_INSTANCE_CHANNELS for c in codes) else None


def source_imports_module(source: str, module: str) -> bool:
    """
    Whether Python source code imports a module (or one of its submodules), found statically.

    Finds ``import <module>``, ``from <module> import ...`` and ``importlib.import_module("<module>")`` /
    ``__import__("<module>")`` calls with a literal name, anywhere in the code.

    Parameters
    ----------
    source : str
        Python source code.

    module : str
        Top-level module name, e.g. ``"cellpose"``.

    Returns
    -------
    imports : bool
        ``True`` if the code imports it, or if the code can not be parsed.
    """
    try:
        tree = ast.parse(source)
    except (SyntaxError, ValueError):
        return True

    def _is_module(name: str) -> bool:
        return name == module or name.startswith(module + ".")

    for node in ast.walk(tree):
        names: List[str] = []
        if isinstance(node, ast.Import):
            names = [alias.name for alias in node.names]
        elif isinstance(node, ast.ImportFrom) and node.level == 0 and node.module:
            names = [node.module]
        elif isinstance(node, ast.Call) and node.args:
            func = node.func
            func_name = func.attr if isinstance(func, ast.Attribute) else func.id if isinstance(func, ast.Name) else ""
            first = node.args[0]
            if func_name in ("import_module", "__import__") and isinstance(first, ast.Constant):
                names = [str(first.value)]
        if any(_is_module(n) for n in names):
            return True
    return False


def bmz_architecture_imports_module(model: ModelDescr_v0_4 | ModelDescr_v0_5, module: str) -> Optional[bool]:
    """
    Whether the PyTorch architecture of a BMZ model imports a module (see :func:`source_imports_module`).

    Parameters
    ----------
    model : ModelDescr
        BMZ model description.

    module : str
        Top-level module name, e.g. ``"cellpose"``.

    Returns
    -------
    imports : bool or None
        Whether it imports it, or ``None`` if its architecture can not be read (or the description is not v0.5).
    """
    try:
        weight_spec = model.weights.pytorch_state_dict
        if not isinstance(weight_spec, v0_5.PytorchStateDictWeightsDescr):
            return None
        architecture = weight_spec.architecture
        if isinstance(architecture, v0_5.ArchitectureFromLibraryDescr):
            name = str(architecture.import_from)
            return name == module or name.startswith(module + ".")
        raw = architecture.get_reader().read()
        source = raw.decode("utf-8", errors="replace") if isinstance(raw, bytes) else str(raw)
    except Exception:
        return None
    return source_imports_module(source, module)


def check_bmz_args(
    model_ID: str,
    cfg: Optional[CN] = None,
) -> Tuple[List, Dict, Dict]:
    """
    Check a BMZ model's compatibility and extract its configuration.

    Parameters
    ----------
    model_ID : str
        Model ``DOI``, ``nickname`` or path to a local BMZ package.

    cfg : YACS configuration, optional
        Running configuration. When provided, the model is checked against its workflow
        specs (``PROBLEM.TYPE``, ``PROBLEM.NDIM``, ``DATA.N_CLASSES``). When ``None``, the
        workflow is inferred from the model RDF instead (used to build a workflow directly
        from a BMZ id).

    Returns
    -------
    preproc_info : dict
        Preprocessing names that the model is using.

    opts : dict
        Configuration overrides extracted from the model RDF.

    workflow_info : dict
        Inferred workflow information (``workflow_type``, ``ndim``, ``nclasses``).
    """
    if os.path.exists(model_ID):
        model_dict = read_local_bmz_model(model_ID)
    else:
        # Checking BMZ model compatibility using the available model list provided by BMZ
        matches = find_bmz_models(model_ID)

        if len(matches) == 0:
            raise ValueError(f"No model found with the provided DOI/name: {model_ID}")
        if len(matches) > 1:
            raise ValueError(f"More than one model found with the provided DOI/name ({model_ID}). Contact BiaPy team.")
        model_dict = matches[0]

    workflow_specs = None
    if cfg is not None:
        workflow_specs = {
            "workflow_type": cfg.PROBLEM.TYPE,
            "ndim": cfg.PROBLEM.NDIM,
            "nclasses": cfg.DATA.N_CLASSES,
        }

    compat = check_bmz_model_compatibility(
        model_dict,
        workflow_specs=workflow_specs,
    )

    if compat["error"]:
        raise ValueError(f"Model {model_ID} can not be used in BiaPy. Message:\n{compat['reason_message']}\n")

    return compat["preproc_info"], compat["opts"], compat["workflow_info"]


# BioImage Model Zoo models that pass the checks of check_bmz_model_compatibility() but can't be used for a workflow
# (e.g. tagged just "segmentation", or their package is broken), so they are not offered nor used for it. Keyed by the model's nickname, each
# with the workflows (PROBLEM.TYPE, or "all") it is excluded from and why.
BMZ_MODEL_BLACKLIST: Dict[str, Dict[str, str]] = {
    "wild-whale": {
        "SEMANTIC_SEG": "it predicts the affinities of the cells' boundaries, to be used to create instances "
        "(instance segmentation), but it is only tagged as 'segmentation'",
    },
    "romantic-shark": {
        "all": "its package in the BioImage Model Zoo is incomplete (its documentation.md is missing), so it can't "
        "be downloaded",
    },
}


def bmz_model_blacklist_reason(model_rdf: Dict, workflow: str) -> Optional[str]:
    """
    Why the model can't be used in the workflow, if it is in :data:`BMZ_MODEL_BLACKLIST`.

    Parameters
    ----------
    model_rdf : dict
        Model as listed by :func:`find_bmz_models` or its RDF.

    workflow : str
        Workflow (``PROBLEM.TYPE``).

    Returns
    -------
    reason : str or None
        The reason, or ``None`` if the model is not excluded from the workflow.
    """
    m = (model_rdf.get("raw") or {}).get("manifest") or model_rdf
    # The nickname is in different places depending on where the description comes from and its format version
    names = {
        model_rdf.get("nickname"),
        model_rdf.get("alias"),
        ((m.get("config") or {}).get("bioimageio") or {}).get("nickname"),
        str(m.get("id") or "").split("/")[-1],
    }
    for name in names:
        excluded = BMZ_MODEL_BLACKLIST.get(name) if name else None
        if excluded:
            reason = excluded.get(workflow, excluded.get("all"))
            if reason:
                return f"Model '{name}' is excluded from the {workflow} workflow in BiaPy: {reason}"
    return None


def check_bmz_model_compatibility(
    model_rdf: Dict,
    workflow_specs: Optional[Dict] = None,
) -> Dict:
    """
    Check one model compatibility with BiaPy by looking at its RDF file provided by BMZ. This function is the one used in BMZ's continuous integration with BiaPy.

    Parameters
    ----------
    model_rdf : dict
        BMZ model RDF that contains all the information of the model.

    workflow_specs : dict
        Specifications of the workflow. If not provided all possible models will be considered.

    Returns
    -------
    result : dict
        Compatibility report with the following keys:

        - ``preproc_info`` (list): preprocessing names that the model is using.

        - ``error`` (bool): whether it there is a problem to consume the model in BiaPy or not.

        - ``reason_message`` (str): reason why the model can not be consumed if there is any.

        - ``opts`` (dict): configuration overrides extracted from the model RDF.

        - ``workflow_info`` (dict): inferred workflow information: ``workflow_type``
          (PROBLEM.TYPE), ``ndim`` (PROBLEM.NDIM) and ``nclasses`` (DATA.N_CLASSES)
          when available.
    """

    # --------- helpers ---------
    def g(d, *ks, default=None):
        cur = d
        for k in ks:
            if isinstance(cur, dict) and k in cur:
                cur = cur[k]
            else:
                return default
        return cur

    def _result(error: bool, reason_message: str = "") -> Dict:
        """Build the compatibility report returned by this function."""
        return {
            "preproc_info": preproc_info,
            "error": error,
            "reason_message": reason_message,
            "opts": opts,
            "workflow_info": workflow_info,
        }

    m = g(model_rdf, "raw", "manifest", default=model_rdf) or model_rdf

    specific_workflow = "all" if workflow_specs is None else workflow_specs["workflow_type"]
    specific_dims = "all" if workflow_specs is None else workflow_specs["ndim"]
    ref_classes = "all" if workflow_specs is None else workflow_specs["nclasses"]

    preproc_info: List = []
    opts = {}
    workflow_info: Dict = {}

    # --------- Accept only PyTorch state dict models with a single input ---------
    weights = g(m, "weights", "pytorch_state_dict")
    inputs = g(m, "inputs") or []

    if not (isinstance(weights, dict) and weights):
        reason_message = f"[{specific_workflow}] pytorch_state_dict not found in model RDF\n"
        return _result(True, reason_message)
    if not (isinstance(inputs, list) and len(inputs) == 1):
        reason_message = f"[{specific_workflow}] Model needs to have a single input.\n"
        return _result(True, reason_message)

    # Model format version (defaults to 0.5 for your legacy logic)
    model_version = Version("0.5")
    fmt = g(m, "format_version")
    if isinstance(fmt, str):
        try:
            model_version = Version(fmt)
        except Exception:
            pass

    # --------- Extract model kwargs ---------
    # Optional in the spec
    model_kwargs = None
    if "kwargs" in weights:
        model_kwargs = weights["kwargs"]
    elif "architecture" in weights and isinstance(weights["architecture"], dict):
        model_kwargs = weights["architecture"].get("kwargs", None)
    if model_kwargs is None:
        model_kwargs = {}
    if not isinstance(model_kwargs, dict):
        return _result(True, f"[{specific_workflow}] Couldn't extract kwargs from model description.\n")

    # --------- Problem type via tags ---------
    tags = g(m, "tags", default=[]) or []
    
    if (specific_workflow in ["all", "SEMANTIC_SEG"]) and (
        "semantic-segmentation" in tags or ("segmentation" in tags and "instance-segmentation" not in tags)
    ):
        workflow_info["workflow_type"] = "SEMANTIC_SEG"
        # classes
        classes = -1
        for k in ("n_classes", "out_channels", "output_channels", "classes"):
            if k in model_kwargs:
                classes = model_kwargs[k]
                break
        if isinstance(classes, list):
            classes = classes[-1]

        if not isinstance(classes, int):
            reason_message = (
                f"[{specific_workflow}] 'DATA.N_CLASSES' not extracted. Obtained {classes}. Please check it!\n"
            )
            return _result(True, reason_message)
        
        if (
            classes == -1
            and "architecture" in weights
            and isinstance(weights["architecture"], dict)
            and ("callable" in weights["architecture"] or "source" in weights["architecture"])
        ):
            # Check if the model is one of the known architectures and assume it returns 1 class (as is the default in BiaPy)
            for arch in [weights["architecture"].get("callable", None), weights["architecture"].get("source", None)]:
                if arch is not None:
                    arch = str(arch).lower().replace(".py", "")
                    if arch in [
                        "unet",
                        "resunet",
                        "resunet++",
                        "seunet",
                        "attention_unet",
                        "resunet_se",
                        "unetr",
                        "multiresunet",
                        "unext_v1",
                        "unext_v2",
                        "hrnet",
                    ]:
                        classes = 1
                if classes != -1:
                    print(f"[BMZ] Detected BiaPy model ({arch}) so assuming 1 as the class output, which is the default in BiaPy")
                    break 

        if isinstance(classes, int) and classes != -1:
            if ref_classes != "all":
                if classes > 2 and ref_classes != classes:
                    reason_message = f"[{specific_workflow}] 'DATA.N_CLASSES' does not match network's output classes. Please check it!\n"
                    return _result(True, reason_message)
        else:
            reason_message = f"[{specific_workflow}] Couldn't find the classes this model is returning so please be aware to match it\n"
            return _result(True, reason_message)

        opts["DATA.N_CLASSES"] = max(2, classes)

    elif specific_workflow in ["all", "INSTANCE_SEG"] and "instance-segmentation" in tags:
        workflow_info["workflow_type"] = "INSTANCE_SEG"
        # Assumed it's F + C. This needs a more elaborated process. Still deciding this:
        # https://github.com/bioimage-io/spec-bioimage-io/issues/621

        # Defaults
        channels = 2
        channel_code = ["F", "C"]
        classes = 2

        if "out_channels" in model_kwargs:
            channels = model_kwargs["out_channels"]
        elif "output_channels" in model_kwargs:
            channels = model_kwargs["output_channels"]

        if "biapy" in tags:
            if "description" in m and "representation:" in m["description"]:
                try:
                    representation = m["description"].split("representation:")[1].split("\n")[0].strip().split("+")
                    channel_code = [x.strip() for x in representation]
                except Exception:
                    print(f"[{specific_workflow}] couldn't extract channel representation from model RDF description: {m['description']}. Setting the default F+C\n")
            # CartoCell models
            if (
                "cyst" in tags
                and "3d" in tags
                and "fluorescence" in tags
            ):
                channel_code = ["F", "C", "M"]

            # Handle separated_class_channel
            assert isinstance(channels, list)
            if len(channels) == 2:
                classes = channels[-1]
            channels = channels[0]

        else:  # for other models set some defaults
            if isinstance(channels, list):
                channels = channels[-1]
            if channels == 1:
                channel_code = ["C"]
            elif channels == 2:
                channel_code = ["F", "C"]
            elif channels == 8:
                channel_code = ["A"] # wild-whale

        # Output channels named with BiaPy's channel codes (as BiaPy exports them) take precedence
        named = _bmz_instance_channel_codes(m)
        if named is not None:
            channel_code = named

        opts["PROBLEM.INSTANCE_SEG.DATA_CHANNELS"] = channel_code
        if any(c in channel_code for c in ("Gv", "Gh", "Gz")):
            # Cellpose flows: pad also the images of the patch size
            opts["DATA.TEST.FORCE_PADDING"] = True
        opts["PROBLEM.INSTANCE_SEG.DATA_CHANNEL_WEIGHTS"] = tuple([1] * len(channel_code))
        opts["PROBLEM.INSTANCE_SEG.DATA_CHANNELS_LOSSES"] = []
        if any([x for x in ["F_pre", "F_post", "F_cleft"] if x in channel_code]):
            opts["PROBLEM.INSTANCE_SEG.TYPE"] = "synapses"
        else:
            opts["PROBLEM.INSTANCE_SEG.TYPE"] = "regular"
        opts["PROBLEM.INSTANCE_SEG.WATERSHED.SEED_CHANNELS"] = []
        opts["PROBLEM.INSTANCE_SEG.WATERSHED.TOPOGRAPHIC_SURFACE_CHANNEL"] = ""
        opts["PROBLEM.INSTANCE_SEG.WATERSHED.GROWTH_MASK_CHANNELS"] = []
        opts["PROBLEM.INSTANCE_SEG.INSTANCE_CREATION_PROCESS"] = ""
        opts["PROBLEM.INSTANCE_SEG.DATA_CHANNELS_EXTRA_OPTS"] = [{}]

        if classes != 2:
            opts["DATA.N_CLASSES"] = max(2, classes)

    elif specific_workflow in ["all", "DETECTION"] and "detection" in tags:
        workflow_info["workflow_type"] = "DETECTION"
    elif specific_workflow in ["all", "DENOISING"] and "denoising" in tags:
        workflow_info["workflow_type"] = "DENOISING"
    elif specific_workflow in ["all", "SUPER_RESOLUTION"] and ("super-resolution" in tags or "superresolution" in tags):
        workflow_info["workflow_type"] = "SUPER_RESOLUTION"
    elif specific_workflow in ["all", "SELF_SUPERVISED"] and "self-supervision" in tags:
        workflow_info["workflow_type"] = "SELF_SUPERVISED"
    elif specific_workflow in ["all", "CLASSIFICATION"] and "classification" in tags:
        workflow_info["workflow_type"] = "CLASSIFICATION"
    elif specific_workflow in ["all", "IMAGE_TO_IMAGE"] and any(
        t in tags for t in ("pix2pix", "image-reconstruction", "image-to-image", "image-restoration")
    ):
        workflow_info["workflow_type"] = "IMAGE_TO_IMAGE"
    else:
        reason_message = f"[{specific_workflow}] no workflow tag recognized in {tags}.\n"
        return _result(True, reason_message)

    # --------- Models known not to fit the workflow found ---------
    blacklisted = bmz_model_blacklist_reason(model_rdf, workflow_info["workflow_type"])
    if blacklisted:
        return _result(True, f"[{specific_workflow}] {blacklisted}\n")

    # --------- Axes checks ---------
    axes_order = g(inputs[0], "axes")
    input_image_shape = []

    # Model version > 5   
    if isinstance(axes_order, str):
        shape = inputs[0].get("shape", {})
        # spec 0.4: fixed shape (list) or parametrized ({min, step})
        input_image_shape = list(shape) if isinstance(shape, list) else shape.get("min", [])
    elif isinstance(axes_order, list):
        _axes_order = ""
        for axis in axes_order:
            if "type" in axis:
                if axis["type"] == "batch":
                    _axes_order += "b"
                    input_image_shape += [1]
                elif axis["type"] == "channel":
                    _axes_order += "c"
                    input_image_shape += [len(axis.get("channel_names") or [None])]
                elif "id" in axis:
                    if isinstance(axis.get("size"), int):
                        input_image_shape += [axis["size"]]
                    elif isinstance(axis.get("size"), dict) and "min" in axis["size"]:
                        input_image_shape += [axis["size"]["min"]]
                    _axes_order += axis["id"]
            elif "id" in axis:
                if axis["id"] == "channel":
                    _axes_order += "c" 
                    input_image_shape += [1]
                else:
                    if isinstance(axis.get("size"), int):
                        input_image_shape += [axis["size"]]
                    elif isinstance(axis.get("size"), dict) and "min" in axis["size"]:
                        input_image_shape += [axis["size"]["min"]]
                    _axes_order += axis["id"]
        axes_order = _axes_order
    
    for x in input_image_shape:
        if not isinstance(x, int):
            reason_message = f"[{specific_workflow}] couldn't extract input image shape from model RDF: {input_image_shape}\n"
            return _result(True, reason_message)

    try:
        opts["DATA.PATCH_SIZE"] = tuple(input_image_shape[2:] + [input_image_shape[1]]) # (z) y x c
    except Exception:
        reason_message = f"[{specific_workflow}] couldn't extract input image shape from model RDF: {input_image_shape}\n"
        return _result(True, reason_message)

    if axes_order == "bcyx":
        workflow_info["ndim"] = "2D"
    elif axes_order == "bczyx":
        workflow_info["ndim"] = "3D"
    if "DATA.N_CLASSES" in opts:
        workflow_info["nclasses"] = opts["DATA.N_CLASSES"]

    if specific_dims == "2D":
        if axes_order != "bcyx":
            reason_message = f"[{specific_workflow}] In a 2D problem the axes need to be 'bcyx', found {axes_order}\n"
            return _result(True, reason_message)
        elif "2d" not in tags and "3d" in tags:
            reason_message = f"[{specific_workflow}] Selected model seems to not be 2D\n"
            return _result(True, reason_message)
    elif specific_dims == "3D":
        if axes_order != "bczyx":
            reason_message = f"[{specific_workflow}] In a 3D problem the axes need to be 'bczyx', found {axes_order}\n"
            return _result(True, reason_message)
        elif "3d" not in tags and "2d" in tags:
            reason_message = f"[{specific_workflow}] Selected model seems to not be 3D\n"
            return _result(True, reason_message)
    else:  # "all"
        if axes_order not in ["bcyx", "bczyx"]:
            reason_message = (
                f"[{specific_workflow}] Accepting models only with ['bcyx', 'bczyx'] axis order, found {axes_order}\n"
            )
            return _result(True, reason_message)

    # --------- Preprocessing ---------
    if "preprocessing" in (inputs[0] or {}):
        preproc_info = inputs[0]["preprocessing"]
        key_to_find = "id" if model_version > Version("0.5.0") else "name"

        if isinstance(preproc_info, list):
            # remove ensure_dtype->float casts (BiaPy does it anyway)
            filtered_preproc_info = []
            for preproc in preproc_info:
                if key_to_find in preproc and not (
                    preproc[key_to_find] == "ensure_dtype"
                    and "kwargs" in preproc
                    and "dtype" in preproc["kwargs"]
                    and "float" in str(preproc["kwargs"]["dtype"])
                ):
                    filtered_preproc_info.append(preproc)

            # Clip before normalization -> PERC_CLIP. scale_range(p) -> SCALE_RANGE p (no clip), unless followed by
            # clip(0, 1): that pair is PERC_CLIP p + min-max scale_range.
            normalized = False
            scale_range_perc = (0.0, 100.0)
            for preproc_info in filtered_preproc_info:
                if key_to_find not in preproc_info:
                    reason_message = (
                        f"[{specific_workflow}] Not recognized preprocessing structure found: {preproc_info}\n"
                    )
                    return _result(True, reason_message)
                
                proc_id = preproc_info[key_to_find]
                proc_kwargs = preproc_info.get("kwargs") or {}
                if proc_id not in [
                    "zero_mean_unit_variance",
                    "fixed_zero_mean_unit_variance",
                    "scale_range",
                    "scale_linear",
                    "clip"
                ]:
                    reason_message = (
                        f"[{specific_workflow}] Not recognized preprocessing found: {proc_id}\n"
                    )
                    return _result(True, reason_message)

                # zero_mean_unit_variance / fixed_zero_mean_unit_variance -> zero_mean_unit_variance(mean,std)
                if proc_id in ["fixed_zero_mean_unit_variance", "zero_mean_unit_variance"]:
                    if "mean" in proc_kwargs:
                        mean = proc_kwargs["mean"]
                        std = proc_kwargs["std"]
                    elif "mean" in preproc_info:
                        mean = preproc_info["mean"]
                        std = preproc_info["std"]
                    else:
                        mean, std = -1.0, -1.0

                    if not isinstance(mean, list):
                        mean = [float(mean)]
                    if not isinstance(std, list):
                        std = [float(std)]

                    opts["DATA.NORMALIZATION.TYPE"] = "zero_mean_unit_variance"
                    opts["DATA.NORMALIZATION.ZERO_MEAN_UNIT_VAR.MEAN_VAL"] = mean
                    opts["DATA.NORMALIZATION.ZERO_MEAN_UNIT_VAR.STD_VAL"] = std
                    normalized = True

                # scale_linear ~ div (gain not handled, same as original)
                elif proc_id == "scale_linear":
                    opts["DATA.NORMALIZATION.TYPE"] = "div"
                    normalized = True

                # scale_range -> scale_range between percentiles (no clipping)
                elif proc_id == "scale_range":
                    opts["DATA.NORMALIZATION.TYPE"] = "scale_range"
                    scale_range_perc = (
                        float(proc_kwargs.get("min_percentile", 0) or 0),
                        float(proc_kwargs.get("max_percentile", 100) or 100),
                    )
                    if scale_range_perc != (0, 100):
                        opts["DATA.NORMALIZATION.SCALE_RANGE.LOWER_PERC"] = scale_range_perc[0]
                        opts["DATA.NORMALIZATION.SCALE_RANGE.UPPER_PERC"] = scale_range_perc[1]
                    normalized = True

                elif proc_id == "clip":
                    min_percentile = proc_kwargs.get("min_percentile")
                    max_percentile = proc_kwargs.get("max_percentile")
                    min_value = proc_kwargs.get("min", proc_kwargs.get("min_value"))
                    max_value = proc_kwargs.get("max", proc_kwargs.get("max_value"))
                    if not normalized:
                        opts["DATA.NORMALIZATION.PERC_CLIP.ENABLE"] = True
                        opts["DATA.NORMALIZATION.PERC_CLIP.LOWER_PERC"] = float(min_percentile or 0)
                        opts["DATA.NORMALIZATION.PERC_CLIP.UPPER_PERC"] = float(max_percentile or 100)
                        if min_value is not None:
                            opts["DATA.NORMALIZATION.PERC_CLIP.LOWER_VALUE"] = [float(min_value)]
                        if max_value is not None:
                            opts["DATA.NORMALIZATION.PERC_CLIP.UPPER_VALUE"] = [float(max_value)]
                    elif (
                        opts.get("DATA.NORMALIZATION.TYPE") == "scale_range"
                        and min_percentile is None
                        and max_percentile is None
                        and min_value is not None
                        and max_value is not None
                        and float(min_value) == 0
                        and float(max_value) == 1
                    ):
                        if scale_range_perc != (0, 100):
                            opts["DATA.NORMALIZATION.PERC_CLIP.ENABLE"] = True
                            opts["DATA.NORMALIZATION.PERC_CLIP.LOWER_PERC"] = scale_range_perc[0]
                            opts["DATA.NORMALIZATION.PERC_CLIP.UPPER_PERC"] = scale_range_perc[1]
                            opts["DATA.NORMALIZATION.SCALE_RANGE.LOWER_PERC"] = 0.0
                            opts["DATA.NORMALIZATION.SCALE_RANGE.UPPER_PERC"] = 100.0
                    else:
                        reason_message = (
                            f"[{specific_workflow}] A clip after the normalization is not supported (only a clip to "
                            f"[0, 1] after 'scale_range'). Found: {preproc_info}\n"
                        )
                        return _result(True, reason_message)

    # --------- Post-processing in kwargs (unsupported) ---------
    if "postprocessing" in model_kwargs and model_kwargs["postprocessing"] is not None:
        reason_message = (
            f"[{specific_workflow}] Currently no postprocessing is supported. Found: {model_kwargs['postprocessing']}\n"
        )
        return _result(True, reason_message)

    # --------- Cellpose's flow post-processing ---------
    # BiaPy runs the model without the post-processing of its description and decodes Cellpose's flows itself. A
    # model declaring 'cellpose_flow_dynamics' is only consumed if it is a BiaPy model whose raw output is BiaPy's
    # Cellpose channels in the order that post-processing reads them. Its environment can then list 'cellpose', which
    # bioimageio.core needs to run the post-processing, as long as its architecture does not import it (checked
    # below). Other Cellpose models in the zoo build the Cellpose network with the 'cellpose' package itself.
    cellpose_postprocessing = BMZ_CELLPOSE_POSTPROCESSING in _bmz_output_postprocessing_ids(m)
    if cellpose_postprocessing:
        if "biapy" not in tags:
            return _result(
                True,
                f"[{specific_workflow}] The '{BMZ_CELLPOSE_POSTPROCESSING}' post-processing is only supported in "
                "BiaPy models (tagged 'biapy')\n",
            )
        codes = _bmz_cellpose_channel_codes(m)
        if codes != BMZ_CELLPOSE_CHANNELS:
            return _result(
                True,
                f"[{specific_workflow}] A model with the '{BMZ_CELLPOSE_POSTPROCESSING}' post-processing needs its raw "
                f"output to be BiaPy's channels {'+'.join(BMZ_CELLPOSE_CHANNELS)}, in this order, named in the "
                f"'output_channel_info' of its architecture or, without it, in the 'representation:' line of its "
                f"description. Found: {codes}\n",
            )

    # --------- Dependency and architecture checks (from the description of the model) ---------
    if cellpose_postprocessing or ("dependencies" in weights and weights["dependencies"] is not None):
        try:
            # A raw RDF (e.g. the zoo CI passes the downloaded rdf.yaml) has no nickname/alias, only its id
            nickname = (
                model_rdf.get("nickname")
                or model_rdf.get("alias")
                or ((m.get("config") or {}).get("bioimageio") or {}).get("nickname")
                or str(m.get("id") or "").split("/")[-1]
            )
        except Exception:
            return _result(True, f"[{specific_workflow}] Couldn't extract model nickname from model description for dependency check.\n")
        try:
            # perform_io_checks=False: we only need the parsed RDF metadata to inspect the
            # dependencies field, not to download/hash weights, sample and test files, which
            # are otherwise fetched eagerly and can be hundreds of MBs per model.
            current_model = _load_description(nickname, perform_io_checks=False)
        except Exception:
            return _result(True, f"[{specific_workflow}] Couldn't load model for dependency check.\n")

        dependency_allowlist = set(BMZ_DEPENDENCY_ALLOWLIST)
        if cellpose_postprocessing:
            arch_imports_cellpose = bmz_architecture_imports_module(current_model, "cellpose")
            if arch_imports_cellpose is None:
                return _result(
                    True,
                    f"[{specific_workflow}] Couldn't read the architecture of the model to check that it does not "
                    "import 'cellpose'\n",
                )
            if arch_imports_cellpose:
                return _result(
                    True,
                    f"[{specific_workflow}] The architecture of the model imports 'cellpose', which BiaPy does not "
                    f"install. Only the '{BMZ_CELLPOSE_POSTPROCESSING}' post-processing, which BiaPy does not run, can "
                    "need it\n",
                )
            dependency_allowlist.add("cellpose")

        ok, msg = True, ""
        try:
            deps = current_model.weights.pytorch_state_dict.dependencies
            if deps is None:
                # nothing to check
                ok, msg = True, ""
            elif hasattr(deps, "get_reader"):
                # newer spec: dependencies is (or behaves like) a FileDescr
                yaml_reader = deps.get_reader()
                ok, msg = can_import_env_deps(yaml_reader, allowlist=dependency_allowlist)
            else:
                # v0.4 spec: deps is a Dependencies object with a .file FileSource_
                # (see DependenciesNode.file in v0_4.py)
                yaml_reader = download(deps.file)  # returns a file-like BytesReader
                ok, msg = can_import_env_deps(yaml_reader, allowlist=dependency_allowlist)
        except Exception:            
            return _result(True, f"[{specific_workflow}] Couldn't read dependencies file for dependency check.\n")
        if not ok:
            return _result(True, f"[{specific_workflow}] Model has incompatible dependencies: {msg}\n")

    # All checks passed
    return _result(False)


def build_torchvision_model(cfg: CN, device: torch.device) -> Tuple[nn.Module, Callable]:
    """
    Build and adapt a model from the `torchvision.models` library based on the configuration.

    This function dynamically loads a pre-trained model from `torchvision.models`
    (e.g., ResNet, DeepLabV3, MaskRCNN, etc.) as specified in the configuration.
    It then adapts the final output layer(s) of the model to match the number of
    classes or output channels required by the specific problem type (e.g.,
    classification, semantic segmentation, instance segmentation).

    Parameters
    ----------
    cfg : YACS CN object
        The configuration object. Key parameters used are:

        - `cfg.MODEL.TORCHVISION_MODEL_NAME`: Name of the torchvision model to load
          (e.g., "resnet50", "deeplabv3_resnet101", "maskrcnn_resnet50_fpn", "quantized_resnet50").
        - `cfg.PROBLEM.TYPE`: Type of problem (e.g., "CLASSIFICATION", "SEMANTIC_SEG",
          "INSTANCE_SEG", "DETECTION") to determine model adaptation logic.
        - `cfg.DATA.N_CLASSES`: Number of output classes required for the problem.
        - `cfg.DATA.PATCH_SIZE`: Input patch size, used for generating the model summary.
        - `cfg.PROBLEM.NDIM`: Number of input dimensions ("2D" or "3D").

    device : torch.device
        The PyTorch device (e.g., "cpu", "cuda", "mps") on which the model
        will be loaded and run.

    Returns
    -------
    model : nn.Module
        The instantiated and adapted PyTorch model from torchvision.
    transforms : Callable
        A callable representing the default preprocessing transforms associated
        with the loaded torchvision model's weights. This should be applied to
        input images before feeding them to the model.

    Notes
    -----
    - Models are loaded with their `DEFAULT` pre-trained weights from torchvision.
    - The final layer adaptation logic is specific to common torchvision model
      structures for classification, semantic segmentation, and instance segmentation.
    - For classification, the final linear layer is replaced. A warning is printed
      if the number of classes differs from ImageNet's default (1000).
    - For semantic segmentation, the final convolutional layer(s) of the classifier
      and auxiliary classifier (if present) are replaced. A warning is printed
      if the number of classes differs from Pascal VOC's default (21).
    - For instance segmentation (MaskRCNN), the box predictor's classification
      score head and the mask predictor's final convolutional layer are replaced.
      A warning is printed if the number of classes differs from COCO's default (91).
    - Special handling is included for `squeezenet` and `lraspp_mobilenet_v3_large`
      due to their unique head structures.
    - For `maxvit_t` in classification, a fixed sample input size of (1, 3, 224, 224)
      is used for the model summary.
    - This function assumes the necessary `torchvision` models and their default
      weights are installed and accessible.

    """
    # Find model in TorchVision
    if "quantized_" in cfg.MODEL.TORCHVISION_MODEL_NAME:
        mdl = import_module("torchvision.models.quantization", cfg.MODEL.TORCHVISION_MODEL_NAME)
        w_prefix = "_quantizedweights"
        tc_model_name = cfg.MODEL.TORCHVISION_MODEL_NAME.replace("quantized_", "")
        mdl_weigths = import_module("torchvision.models", cfg.MODEL.TORCHVISION_MODEL_NAME)
    else:
        w_prefix = "_weights"
        tc_model_name = cfg.MODEL.TORCHVISION_MODEL_NAME
        if cfg.PROBLEM.TYPE == "CLASSIFICATION":
            mdl = import_module("torchvision.models", cfg.MODEL.TORCHVISION_MODEL_NAME)
        elif cfg.PROBLEM.TYPE == "SEMANTIC_SEG":
            mdl = import_module("torchvision.models.segmentation", cfg.MODEL.TORCHVISION_MODEL_NAME)
        elif cfg.PROBLEM.TYPE in ["INSTANCE_SEG", "DETECTION"]:
            mdl = import_module("torchvision.models.detection", cfg.MODEL.TORCHVISION_MODEL_NAME)
        mdl_weigths = mdl

    # Import model and weights
    names = [x for x in mdl.__dict__ if not x.startswith("_")]
    for weight_name in names:
        if tc_model_name + w_prefix in weight_name.lower():
            break
    weight_name = weight_name.replace("Quantized", "")
    print(f"Pytorch model selected: {tc_model_name} (weights: {weight_name})")
    globals().update(
        {
            tc_model_name: getattr(mdl, tc_model_name),
            weight_name: getattr(mdl_weigths, weight_name),
        }
    )

    # Load model and weights
    model_torchvision_weights = eval(weight_name).DEFAULT
    model = eval(tc_model_name)(weights=model_torchvision_weights)

    # Create new head
    sample_size = None
    out_classes = cfg.DATA.N_CLASSES if cfg.DATA.N_CLASSES > 2 else 1
    if cfg.PROBLEM.TYPE == "CLASSIFICATION":
        if (
            cfg.DATA.N_CLASSES != 1000
        ):  # 1000 classes are the ones by default in ImageNet, which are the weights loaded by default
            print(
                f"WARNING: Model's head changed from 1000 to {out_classes} so a finetunning is required to have good results"
            )
            if cfg.MODEL.TORCHVISION_MODEL_NAME in ["squeezenet1_0", "squeezenet1_1"]:
                head = torch.nn.Conv2d(
                    model.classifier[1].in_channels,
                    out_classes,
                    kernel_size=1,
                    stride=1,
                )
                model.classifier[1] = head
            else:
                if hasattr(model, "fc"):
                    layer = "fc"
                elif hasattr(model, "classifier"):
                    layer = "classifier"
                else:
                    layer = "head"
                if isinstance(getattr(model, layer), list) or isinstance(
                    getattr(model, layer), torch.nn.modules.container.Sequential
                ):
                    head = torch.nn.Linear(getattr(model, layer)[-1].in_features, out_classes, bias=True)
                    getattr(model, layer)[-1] = head
                else:
                    head = torch.nn.Linear(getattr(model, layer).in_features, out_classes, bias=True)
                    setattr(model, layer, head)

            # Fix sample input shape as required by some models
            if cfg.MODEL.TORCHVISION_MODEL_NAME in ["maxvit_t"]:
                sample_size = (1, 3, 224, 224)
    elif cfg.PROBLEM.TYPE == "SEMANTIC_SEG":
        if cfg.DATA.N_CLASSES != 21:
            print(
                f"WARNING: Model's head changed from 21 to {out_classes} so a finetunning is required to have good results"
            )
        if tc_model_name == "lraspp_mobilenet_v3_large":
            head = torch.nn.Conv2d(model.classifier.low_classifier.in_channels, out_classes, kernel_size=1, stride=1)
            model.classifier.low_classifier = head
            head = torch.nn.Conv2d(model.classifier.high_classifier.in_channels, out_classes, kernel_size=1, stride=1)
            model.classifier.high_classifier = head
        else:
            head = torch.nn.Conv2d(model.classifier[-1].in_channels, out_classes, kernel_size=1, stride=1)
            model.classifier[-1] = head
            head = torch.nn.Conv2d(model.aux_classifier[-1].in_channels, out_classes, kernel_size=1, stride=1)
            model.aux_classifier[-1] = head

    elif cfg.PROBLEM.TYPE == "INSTANCE_SEG":
        # MaskRCNN
        if cfg.DATA.N_CLASSES != 91:  # 91 classes are the ones by default in MaskRCNN
            cls_score = torch.nn.Linear(in_features=1024, out_features=out_classes, bias=True)
            model.roi_heads.box_predictor.cls_score = cls_score
            mask_fcn_logits = torch.nn.Conv2d(
                model.roi_heads.mask_predictor.mask_fcn_logits.in_channels,
                out_classes,
                kernel_size=1,
                stride=1,
            )
            model.roi_heads.mask_predictor.mask_fcn_logits = mask_fcn_logits
            print(f"Model's head changed from 91 to {out_classes} so a finetunning is required")

    # Check the network created
    model.to(device)
    if sample_size is None:
        if cfg.PROBLEM.NDIM == "2D":
            sample_size = (
                1,
                cfg.DATA.PATCH_SIZE[2],
                cfg.DATA.PATCH_SIZE[0],
                cfg.DATA.PATCH_SIZE[1],
            )
        else:
            sample_size = (
                1,
                cfg.DATA.PATCH_SIZE[3],
                cfg.DATA.PATCH_SIZE[0],
                cfg.DATA.PATCH_SIZE[1],
                cfg.DATA.PATCH_SIZE[2],
            )

    summary(
        model,
        input_size=sample_size,
        col_names=("input_size", "output_size", "num_params"),
        depth=10,
        device=device.type,
    )

    return model, model_torchvision_weights.transforms()

def can_import_env_deps(
    yaml_reader,
    import_overrides={'pyyaml': 'yaml', 'scikit-learn': 'sklearn'},
    allowlist: Optional[Iterable[str]] = BMZ_DEPENDENCY_ALLOWLIST,
) -> Tuple[bool, str]:
    """
    Check if all dependencies listed in a conda-style environment yaml file can be imported.
    Dependencies whose *distribution name* is in `allowlist` are ignored.

    Parameters
    ----------
    yaml_reader : file-like object
      Provides the content of a conda-style environment yaml file.

    import_overrides : dict, optional
      Map dist name -> import name (e.g. {'pyyaml': 'yaml'}).

    allowlist : Iterable[str], optional
      Dist names to ignore if they fail import/version checks (case-insensitive).
      Example: {"pytorch", "torch", "pytorch-cuda"}

    Returns
    -------
    ok : bool
    msg : str
    """
    import_overrides = {k.lower(): v for k, v in (import_overrides or {}).items()}
    allow = {a.lower() for a in (allowlist or [])}

    raw = yaml_reader.read()
    if isinstance(raw, bytes):
        text = raw.decode("utf-8", errors="replace")
    else:
        text = str(raw)

    doc = yaml.safe_load(text) or {}
    deps = doc.get("dependencies", []) if isinstance(doc, dict) else []

    failures = []

    def normalize_dist(dist: str) -> str:
        # normalize to compare in allowlist
        return dist.strip().lower()

    def is_allowed(dist: str) -> bool:
        d = normalize_dist(dist)
        return d in allow

    def dist_to_import_name(dist: str) -> str:
        # Most common mapping: "foo-bar" -> "foo_bar"
        d = dist.lower()
        return import_overrides.get(d, dist.replace("-", "_"))

    def try_import(dist: str):
        if is_allowed(dist):
            return
        mod = dist_to_import_name(dist)
        try:
            importlib.import_module(mod)
        except Exception:
            failures.append(dist)

    # Check conda-style deps and pip deps
    for item in deps:
        if isinstance(item, str):
            s = item.strip()
            low = s.lower()

            if low == "python" or re.match(r"python\s*(==|=|>=|<=|!=|>|<)", low):
                m = re.match(r"python\s*(==|=|>=|<=|!=|>|<)?\s*(\d+)(?:\.(\d+))?", low)
                if m:
                    op = m.group(1) or "=="
                    if op == "=":
                        op = "=="
                    req_major = int(m.group(2))
                    req_minor = int(m.group(3)) if m.group(3) is not None else 0
                    cur = (sys.version_info.major, sys.version_info.minor)
                    req = (req_major, req_minor)
                    version_ok = {
                        "==": cur == req,
                        ">=": cur >= req,
                        "<=": cur <= req,
                        ">": cur > req,
                        "<": cur < req,
                        "!=": cur != req,
                    }[op]
                    if not version_ok:
                        failures.append(f"python{op}{req_major}.{req_minor}")

            elif low == "pip":
                continue

            else:
                # take dist name before any version/marker extras
                dist = re.split(r"[<>=!~\[]", s, maxsplit=1)[0].strip()
                if dist:
                    try_import(dist)

        elif isinstance(item, dict) and "pip" in item and isinstance(item["pip"], list):
            for req in item["pip"]:
                req = str(req).strip()
                dist = re.split(r"[<>=!~\[]", req, maxsplit=1)[0].strip()
                if dist:
                    try_import(dist)

    ok = len(failures) == 0
    return ok, ("" if ok else ", ".join(failures))

def get_last_layer_info(model: nn.Module) -> Dict[str, Any]:
    """
    Recursively finds the last layer of a model and checks if it's an activation.

    Parameters
    ----------
    model : nn.Module
        The PyTorch model to analyze.

    Returns
    -------
    dict
        A dictionary containing:
        - "layer_object": The last layer object found in the model.
        - "layer_type": The type name of the last layer.
        - "is_activation": A boolean indicating whether the last layer is a common activation function.
    """
    # 1. Recursively find the last child module
    last_layer = model
    while list(last_layer.children()):
        last_layer = list(last_layer.children())[-1]

    # 2. Define a tuple of common activation types
    activation_types = (
        nn.ReLU, nn.Sigmoid, nn.Softmax, nn.LogSoftmax, 
        nn.Tanh, nn.LeakyReLU, nn.ELU, nn.PReLU, nn.GELU,
        nn.Softplus, nn.Softsign, nn.Hardtanh
    )

    # 3. Check if the last layer is an instance of these types
    is_activation = isinstance(last_layer, activation_types)
    
    return {
        "layer_object": last_layer,
        "layer_type": type(last_layer).__name__,
        "is_activation": is_activation
    }
