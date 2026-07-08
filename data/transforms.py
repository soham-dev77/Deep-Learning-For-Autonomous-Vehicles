from __future__ import annotations

from dataclasses import dataclass
from typing import Callable

import cv2
import numpy as np
import torch
from PIL import Image
from torchvision import transforms


IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)


def image_classifier_transforms(
    image_size: tuple[int, int] = (64, 64),
    train: bool = True,
) -> Callable[[Image.Image], torch.Tensor]:
    steps: list[Callable] = [transforms.Resize(image_size)]
    if train:
        steps.extend(
            [
                transforms.RandomApply(
                    [
                        transforms.ColorJitter(
                            brightness=0.25,
                            contrast=0.25,
                            saturation=0.2,
                            hue=0.05,
                        )
                    ],
                    p=0.5,
                ),
                transforms.RandomRotation(8),
            ]
        )
    steps.extend([transforms.ToTensor(), transforms.Normalize(IMAGENET_MEAN, IMAGENET_STD)])
    return transforms.Compose(steps)


def detection_image_to_tensor(image: Image.Image | np.ndarray) -> torch.Tensor:
    if isinstance(image, np.ndarray):
        image = Image.fromarray(image)
    return transforms.functional.to_tensor(image)


@dataclass(slots=True)
class SegmentationResizeNormalize:
    image_size: tuple[int, int]

    def __call__(self, image_rgb: np.ndarray, mask: np.ndarray) -> tuple[torch.Tensor, torch.Tensor]:
        height, width = self.image_size
        image = cv2.resize(image_rgb, (width, height), interpolation=cv2.INTER_LINEAR)
        resized_mask = cv2.resize(mask, (width, height), interpolation=cv2.INTER_NEAREST)
        image = image.astype(np.float32) / 255.0
        image = (image - np.array(IMAGENET_MEAN, dtype=np.float32)) / np.array(
            IMAGENET_STD, dtype=np.float32
        )
        image_tensor = torch.from_numpy(image.transpose(2, 0, 1)).float()
        mask_tensor = torch.from_numpy((resized_mask > 0).astype(np.float32)).unsqueeze(0)
        return image_tensor, mask_tensor

