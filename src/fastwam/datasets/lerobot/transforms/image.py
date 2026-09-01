import io
import math
from typing import Optional, Sequence

import torch
import torch.nn as nn
import torch.nn.functional as F
import torchvision.transforms as TF
import torchvision.transforms.functional as TF_F
from PIL import Image


class ToTensor(nn.Module):
    def __init__(self):
        super().__init__()
    
    def forward(self, x: torch.Tensor):
        assert x.dtype == torch.uint8
        x = x.to(torch.float32) / 255.0
        return x

class Pad(nn.Module):
    def __init__(self, padding, fill=0, padding_mode='constant'):
        super().__init__()
        self.padding = padding
        self.fill = fill
        self.padding_mode = padding_mode
        self.pad = TF.Pad(padding=tuple(padding), fill=fill, padding_mode=padding_mode)
    
    def forward(self, x: torch.Tensor):
        assert x.ndim == 4, "Can only pad tensor of 4 dims."
        return self.pad(x)


class ImageAugmentation(nn.Module):
    """Camera-local augmentation for a complete video sequence.

    Geometric parameters are sampled once per call and therefore shared by all
    frames. The processor calls this module separately for every camera, so
    cameras do not share crop parameters. Pixel augmentations are sampled per
    frame.
    """

    def __init__(
        self,
        enabled: bool = False,
        random_crop_enabled: bool = True,
        crop_scale: Sequence[float] = (0.90, 0.95),
        crop_output_size: Optional[Sequence[int]] = None,
        jpeg_enabled: bool = True,
        jpeg_quality: Sequence[int] = (60, 95),
        gaussian_noise_enabled: bool = True,
        gaussian_noise_std: Sequence[float] = (2.0 / 255.0, 5.0 / 255.0),
        exposure_white_balance_enabled: bool = True,
        gamma_delta: float = 0.2,
        channel_gain_delta: float = 0.05,
        defocus_blur_enabled: bool = True,
        defocus_sigma: Sequence[float] = (0.0, 1.5),
        color_jitter_enabled: bool = True,
        brightness: float = 0.2,
        contrast: float = 0.2,
        saturation: float = 0.2,
        hue: float = 0.025,
        motion_blur_enabled: bool = False,
        motion_blur_probability: float = 0.25,
        motion_blur_kernel_size: Sequence[int] = (3, 9),
    ):
        super().__init__()
        self.enabled = enabled
        self.random_crop_enabled = random_crop_enabled
        self.crop_scale = self._validate_range("crop_scale", crop_scale, minimum=0.0)
        if self.crop_scale[1] > 1.0:
            raise ValueError(f"crop_scale must not exceed 1, got {self.crop_scale}")
        self.crop_output_size = (
            tuple(int(v) for v in crop_output_size) if crop_output_size is not None else None
        )

        self.jpeg_enabled = jpeg_enabled
        self.jpeg_quality = tuple(int(v) for v in jpeg_quality)
        if len(self.jpeg_quality) != 2 or not (1 <= self.jpeg_quality[0] <= self.jpeg_quality[1] <= 100):
            raise ValueError(f"jpeg_quality must be within [1, 100], got {self.jpeg_quality}")

        self.gaussian_noise_enabled = gaussian_noise_enabled
        self.gaussian_noise_std = self._validate_range(
            "gaussian_noise_std", gaussian_noise_std, minimum=0.0
        )
        self.exposure_white_balance_enabled = exposure_white_balance_enabled
        self.gamma_delta = float(gamma_delta)
        self.channel_gain_delta = float(channel_gain_delta)
        self.defocus_blur_enabled = defocus_blur_enabled
        self.defocus_sigma = self._validate_range("defocus_sigma", defocus_sigma, minimum=0.0)
        self.color_jitter_enabled = color_jitter_enabled
        self.brightness = float(brightness)
        self.contrast = float(contrast)
        self.saturation = float(saturation)
        self.hue = float(hue)
        if not 0.0 <= self.hue <= 0.5:
            raise ValueError(f"hue must be within [0, 0.5], got {self.hue}")

        self.motion_blur_enabled = motion_blur_enabled
        self.motion_blur_probability = float(motion_blur_probability)
        self.motion_blur_kernel_size = tuple(int(v) for v in motion_blur_kernel_size)
        if len(self.motion_blur_kernel_size) != 2:
            raise ValueError("motion_blur_kernel_size must contain [min, max]")
        if not 0.0 <= self.motion_blur_probability <= 1.0:
            raise ValueError("motion_blur_probability must be within [0, 1]")

    @staticmethod
    def _validate_range(name, values, minimum=None):
        values = tuple(float(v) for v in values)
        if len(values) != 2 or values[0] > values[1]:
            raise ValueError(f"{name} must contain an ordered [min, max], got {values}")
        if minimum is not None and values[0] < minimum:
            raise ValueError(f"{name} must be >= {minimum}, got {values}")
        return values

    @staticmethod
    def _uniform(bounds):
        low, high = bounds
        return low + (high - low) * torch.rand(()).item()

    def _random_crop(self, images):
        height, width = images.shape[-2:]
        scale = self._uniform(self.crop_scale)
        crop_h = min(height, max(1, int(round(height * scale))))
        crop_w = min(width, max(1, int(round(width * scale))))
        top = int(torch.randint(height - crop_h + 1, ()).item())
        left = int(torch.randint(width - crop_w + 1, ()).item())
        output_size = self.crop_output_size or (height, width)
        crop = images[..., top : top + crop_h, left : left + crop_w]
        return F.interpolate(
            crop,
            size=output_size,
            mode="bilinear",
            align_corners=False,
            antialias=True,
        )

    def _jpeg(self, image):
        device, dtype = image.device, image.dtype
        quality = int(torch.randint(self.jpeg_quality[0], self.jpeg_quality[1] + 1, ()).item())
        array = (
            image.detach()
            .clamp(0, 1)
            .mul(255)
            .round()
            .to(torch.uint8)
            .permute(1, 2, 0)
            .cpu()
            .numpy()
        )
        buffer = io.BytesIO()
        Image.fromarray(array).save(buffer, format="JPEG", quality=quality)
        buffer.seek(0)
        with Image.open(buffer) as decoded:
            decoded = decoded.convert("RGB")
            output = TF_F.pil_to_tensor(decoded).to(device=device, dtype=dtype) / 255.0
        return output

    def _exposure_white_balance(self, image):
        gamma = 1.0 + self._uniform((-self.gamma_delta, self.gamma_delta))
        image = TF_F.adjust_gamma(image.clamp(0, 1), gamma)
        gains = 1.0 + (
            torch.rand((image.shape[-3], 1, 1), device=image.device, dtype=image.dtype) * 2.0 - 1.0
        ) * self.channel_gain_delta
        return image * gains

    def _defocus_blur(self, image):
        sigma = self._uniform(self.defocus_sigma)
        if sigma < 1e-6:
            return image
        kernel_size = max(3, 2 * math.ceil(2.0 * sigma) + 1)
        return TF_F.gaussian_blur(image, [kernel_size, kernel_size], [sigma, sigma])

    def _color_jitter(self, image):
        operations = [
            lambda x: TF_F.adjust_brightness(x, self._uniform((1 - self.brightness, 1 + self.brightness))),
            lambda x: TF_F.adjust_contrast(x, self._uniform((1 - self.contrast, 1 + self.contrast))),
            lambda x: TF_F.adjust_saturation(x, self._uniform((1 - self.saturation, 1 + self.saturation))),
            lambda x: TF_F.adjust_hue(x, self._uniform((-self.hue, self.hue))),
        ]
        for index in torch.randperm(len(operations)).tolist():
            image = operations[index](image)
        return image

    def _motion_blur(self, image):
        min_size, max_size = self.motion_blur_kernel_size
        valid_sizes = [size for size in range(min_size, max_size + 1) if size >= 3 and size % 2 == 1]
        if not valid_sizes:
            raise ValueError(
                f"motion_blur_kernel_size must include an odd size >= 3, got "
                f"{self.motion_blur_kernel_size}"
            )
        size = valid_sizes[int(torch.randint(len(valid_sizes), ()).item())]
        angle = self._uniform((0.0, math.pi))
        coords = torch.arange(size, device=image.device, dtype=image.dtype) - size // 2
        yy, xx = torch.meshgrid(coords, coords, indexing="ij")
        distance = torch.abs(-math.sin(angle) * xx + math.cos(angle) * yy)
        along = torch.abs(math.cos(angle) * xx + math.sin(angle) * yy)
        kernel = ((distance <= 0.5) & (along <= size // 2)).to(image.dtype)
        kernel = kernel / kernel.sum().clamp_min(1.0)
        channels = image.shape[-3]
        weight = kernel.expand(channels, 1, size, size)
        return F.conv2d(
            image.unsqueeze(0), weight, padding=size // 2, groups=channels
        ).squeeze(0)

    def _augment_frame(self, image):
        if self.jpeg_enabled:
            image = self._jpeg(image)
        if self.gaussian_noise_enabled:
            std = self._uniform(self.gaussian_noise_std)
            image = image + torch.randn_like(image) * std
        if self.exposure_white_balance_enabled:
            image = self._exposure_white_balance(image)
        if self.defocus_blur_enabled:
            image = self._defocus_blur(image)
        if self.color_jitter_enabled:
            image = self._color_jitter(image.clamp(0, 1))
        if self.motion_blur_enabled and torch.rand(()).item() < self.motion_blur_probability:
            image = self._motion_blur(image)
        return image.clamp(0, 1)

    def forward(self, images: torch.Tensor):
        if not self.enabled:
            return images
        if images.ndim != 4:
            raise ValueError(f"Expected images shaped [T, C, H, W], got {tuple(images.shape)}")
        if not images.is_floating_point():
            raise TypeError("ImageAugmentation must run after ToTensor")
        if self.random_crop_enabled:
            images = self._random_crop(images)
        return torch.stack([self._augment_frame(image) for image in images], dim=0)
