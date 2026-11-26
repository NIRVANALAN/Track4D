# Copyright (C) 2024-present Naver Corporation. All rights reserved.
# Licensed under CC BY-NC-SA 4.0 (non-commercial use only).
#
# --------------------------------------------------------
# DUST3R default transforms
# --------------------------------------------------------
import torchvision.transforms as tvf
from diffsynth.data.stream3r.dust3r.utils.image import ImgNorm
from pdb import set_trace as st
import random
import numpy as np

# define the standard image transforms
ColorJitter = tvf.Compose([tvf.ColorJitter(0.5, 0.5, 0.5, 0.1), ImgNorm])


def _check_input(value, center=1, bound=(0, float("inf")), clip_first_on_zero=True):
    if isinstance(value, (int, float)):
        if value < 0:
            raise ValueError(f"If  is a single number, it must be non negative.")
        value = [center - float(value), center + float(value)]
        if clip_first_on_zero:
            value[0] = max(value[0], 0.0)
    elif isinstance(value, (tuple, list)) and len(value) == 2:
        value = [float(value[0]), float(value[1])]
    else:
        raise TypeError(f"should be a single number or a list/tuple with length 2.")

    if not bound[0] <= value[0] <= value[1] <= bound[1]:
        raise ValueError(f"values should be between {bound}, but got {value}.")

    # if value is 0 or (1., 1.) for brightness/contrast/saturation
    # or (0., 0.) for hue, do nothing
    if value[0] == value[1] == center:
        return None
    else:
        return tuple(value)


import torch
import torchvision.transforms.functional as F
from PIL import Image


def SeqColorJitter():
    """
    Return a color jitter transform with same random parameters
    """
    brightness = _check_input(0.5)
    contrast = _check_input(0.5)
    saturation = _check_input(0.5)
    hue = _check_input(0.1, center=0, bound=(-0.5, 0.5), clip_first_on_zero=False)

    fn_idx = torch.randperm(4)
    brightness_factor = (
        None
        if brightness is None
        else float(torch.empty(1).uniform_(brightness[0], brightness[1]))
    )
    contrast_factor = (
        None
        if contrast is None
        else float(torch.empty(1).uniform_(contrast[0], contrast[1]))
    )
    saturation_factor = (
        None
        if saturation is None
        else float(torch.empty(1).uniform_(saturation[0], saturation[1]))
    )
    hue_factor = None if hue is None else float(torch.empty(1).uniform_(hue[0], hue[1]))

    def _color_jitter(img):
        # st()
        for fn_id in fn_idx:
            if fn_id == 0 and brightness_factor is not None:
                img = F.adjust_brightness(img, brightness_factor)
            elif fn_id == 1 and contrast_factor is not None:
                img = F.adjust_contrast(img, contrast_factor)
            elif fn_id == 2 and saturation_factor is not None:
                img = F.adjust_saturation(img, saturation_factor)
            elif fn_id == 3 and hue_factor is not None:
                img = F.adjust_hue(img, hue_factor)
        return ImgNorm(img)

    return _color_jitter


def _apply_rgb_noise_uint8(img, sigma_range=(5.0, 20.0)):
    arr = np.asarray(img.convert("RGB"))
    sigma = random.uniform(float(sigma_range[0]), float(sigma_range[1]))
    noise = np.random.normal(0.0, sigma, arr.shape).astype(np.int16)
    arr = np.clip(arr.astype(np.int16) + noise, 0, 255).astype(np.uint8)
    return Image.fromarray(arr, mode="RGB")


def VggtSeqAug(
    color_aug_prob=0.25,
    blur_aug_prob=0.25,
    grayscale_prob=0.1,
    noise_prob=0.15,
    noise_sigma_min=5.0,
    noise_sigma_max=20.0,
):
    """
    VGGT/4RC-style RGB photometric augmentation for sequence datasets.

    Compared with the plain VGGT transform, this also includes blur and
    per-frame RGB Gaussian pixel noise; those extra terms are adopted by
    TrackCraft3R-style training as standard photometric augmentation.
    The color/blur/grayscale decisions are sampled once per sequence transform
    factory call, so all frames in a sample share those photometric decisions.
    Pixel-space Gaussian noise is sampled independently per frame.
    """
    jitter = tvf.ColorJitter(
        brightness=0.2,
        contrast=0.2,
        saturation=0.2,
        hue=0.25 / 3.14,
    )
    blur = tvf.GaussianBlur(11, sigma=(0.1, 2.0))

    do_gray = random.random() < float(grayscale_prob)
    do_color = random.random() < float(color_aug_prob)
    do_blur = random.random() < float(blur_aug_prob)
    jitter_params = None
    if do_color:
        jitter_params = jitter.get_params(
            jitter.brightness,
            jitter.contrast,
            jitter.saturation,
            jitter.hue,
        )

    def _augment(img):
        if not isinstance(img, Image.Image):
            img = Image.fromarray(np.asarray(img))
        img = img.convert("RGB")
        if do_gray:
            img = img.convert("L").convert("RGB")
        if do_color:
            (
                fn_idx,
                brightness_factor,
                contrast_factor,
                saturation_factor,
                hue_factor,
            ) = jitter_params
            for fn_id in fn_idx:
                if fn_id == 0 and brightness_factor is not None:
                    img = F.adjust_brightness(img, brightness_factor)
                elif fn_id == 1 and contrast_factor is not None:
                    img = F.adjust_contrast(img, contrast_factor)
                elif fn_id == 2 and saturation_factor is not None:
                    img = F.adjust_saturation(img, saturation_factor)
                elif fn_id == 3 and hue_factor is not None:
                    img = F.adjust_hue(img, hue_factor)
        if do_blur:
            img = blur(img)
        if random.random() < float(noise_prob):
            img = _apply_rgb_noise_uint8(img, sigma_range=(noise_sigma_min, noise_sigma_max))
        return ImgNorm(img)

    return _augment
