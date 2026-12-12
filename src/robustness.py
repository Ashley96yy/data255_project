"""Validation-only Gaussian-blur robustness helpers.

The training dataset returns RGB tensors normalized with mean/std 0.5.  Blur
must operate in the resized, unnormalized [0, 1] RGB space, so this module
explicitly reverses normalization, blurs only the image, and normalizes again.
Segmentation masks pass through unchanged.
"""

import math

import torch
from torch.utils.data import Dataset
from torchvision.transforms import functional as TF

from src.metrics import confusion_matrix, iou_from_confusion


NORMALIZATION_MEAN = (0.5, 0.5, 0.5)
NORMALIZATION_STD = (0.5, 0.5, 0.5)


def gaussian_kernel_size(sigma):
    """Return an odd kernel spanning approximately +/- 3 sigma."""
    if isinstance(sigma, bool) or not isinstance(sigma, (int, float)):
        raise TypeError("sigma must be a finite non-negative number.")
    sigma = float(sigma)
    if not math.isfinite(sigma) or sigma < 0:
        raise ValueError("sigma must be a finite non-negative number.")
    return 1 if sigma == 0 else 2 * math.ceil(3 * sigma) + 1


def _channel_values(values, image, name):
    if len(values) != image.shape[-3]:
        raise ValueError(f"{name} must contain one value per image channel.")
    shape = [1] * image.ndim
    shape[-3] = len(values)
    return torch.as_tensor(values, dtype=image.dtype, device=image.device).reshape(shape)


def apply_gaussian_blur_normalized(
    image,
    sigma,
    mean=NORMALIZATION_MEAN,
    std=NORMALIZATION_STD,
):
    """Blur normalized RGB tensors in resized-image pixel units.

    ``image`` may have shape ``[C, H, W]`` or ``[N, C, H, W]``.  Sigma is the
    standard deviation in pixels after resize (256 x 256 for E1-E4).  Sigma 0
    is an exact clean-input identity.
    """
    if not torch.is_tensor(image) or image.ndim not in (3, 4):
        raise ValueError("image must be a tensor with shape [C,H,W] or [N,C,H,W].")
    if not image.is_floating_point():
        raise ValueError("image must be a floating-point tensor.")
    kernel_size = gaussian_kernel_size(sigma)
    if kernel_size == 1:
        return image.clone()

    mean_tensor = _channel_values(mean, image, "mean")
    std_tensor = _channel_values(std, image, "std")
    if (std_tensor <= 0).any().item():
        raise ValueError("std values must be positive.")

    raw_rgb = (image * std_tensor + mean_tensor).clamp(0.0, 1.0)
    blurred_rgb = TF.gaussian_blur(
        raw_rgb,
        kernel_size=[kernel_size, kernel_size],
        sigma=[float(sigma), float(sigma)],
    )
    return (blurred_rgb - mean_tensor) / std_tensor


class GaussianBlurDataset(Dataset):
    """Apply a fixed RGB blur to a base validation dataset; keep masks intact."""

    def __init__(self, dataset, sigma):
        self.dataset = dataset
        self.sigma = float(sigma)
        self.kernel_size = gaussian_kernel_size(sigma)

    def __len__(self):
        return len(self.dataset)

    def __getitem__(self, index):
        image, mask = self.dataset[index]
        return apply_gaussian_blur_normalized(image, self.sigma), mask


def evaluate_segmentation(model, loader, device, num_classes=3):
    """Evaluate one model with a dataset-level confusion matrix."""
    model.eval()
    matrix = torch.zeros(num_classes, num_classes, dtype=torch.int64)
    samples = pixels = batches = 0

    with torch.inference_mode():
        for images, masks in loader:
            logits = model(images.to(device))
            predictions = logits.argmax(dim=1).cpu()
            masks = masks.cpu()
            matrix += confusion_matrix(predictions, masks, num_classes=num_classes)
            samples += images.shape[0]
            pixels += masks.numel()
            batches += 1

    if not pixels:
        raise ValueError("The validation DataLoader produced no pixels.")
    return {
        **iou_from_confusion(matrix),
        "confusion_matrix": matrix.tolist(),
        "samples": samples,
        "pixels": pixels,
        "batches": batches,
    }
