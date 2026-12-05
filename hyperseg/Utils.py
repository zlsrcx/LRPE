import math
import random

import numpy as np
import torch
from sklearn.metrics import confusion_matrix

from utils.segov.segov_utils import build_segov, segov_process


def perform_segearth(segov, image, slide=True, **kwargs):
    pre_seg, logits_seg = segov_process(image, segov, slide, **kwargs)
    pre_seg = pre_seg.astype(np.uint8) + 1
    pre_seg, logits_seg = pre_seg, logits_seg.transpose((1, 2, 0))
    return pre_seg, logits_seg


class RandomTransformWithRestoreTensor:
    def __init__(self, add_noise_ratio=0.0, mask_pixel_ratio=0.0):
        self.angle = None
        self.horizontal_flip = False
        self.add_noise_ratio = add_noise_ratio
        self.mask_pixel_ratio = mask_pixel_ratio
    def _rotate_tensor(self, img, angle, mode='bilinear'):
        B, C, H, W = img.shape
        angle_rad = math.radians(angle)
        theta = torch.tensor([
            [math.cos(angle_rad), -math.sin(angle_rad), 0],
            [math.sin(angle_rad), math.cos(angle_rad), 0]
        ], dtype=img.dtype, device=img.device).unsqueeze(0).repeat(B, 1, 1)
        grid = torch.nn.functional.affine_grid(theta, img.size(), align_corners=False)
        rotated_img = torch.nn.functional.grid_sample(img, grid, mode=mode, align_corners=False)
        return rotated_img
    def __call__(self, img):
        self.angle = random.choice([0, 90, 180, 270])
        img = self._rotate_tensor(img, self.angle)
        self.horizontal_flip = random.random() > 0.5
        if self.horizontal_flip:
            img = img.flip(dims=[3])
        if self.mask_pixel_ratio > 0:
            mask = torch.rand_like(img) > self.mask_pixel_ratio
            img[mask == 1] = 0
        if self.add_noise_ratio > 0:
            img = img + torch.randn_like(img) * self.add_noise_ratio
        return img
    def restore(self, img):
        if self.horizontal_flip:
            img = img.flip(dims=[3])
        if self.angle is not None:
            img = self._rotate_tensor(img, -self.angle)
        return img


def output_metric(tar, pre):
    matrix = confusion_matrix(tar, pre)
    OA, AA_mean, Kappa, AA = cal_results(matrix)
    return OA, AA_mean, Kappa, AA


def cal_results(matrix):
    shape = np.shape(matrix)
    number = 0
    total_sum = 0
    AA = np.zeros([shape[0]], dtype=float)
    for i in range(shape[0]):
        number += matrix[i, i]
        AA[i] = matrix[i, i] / np.sum(matrix[i, :])
        total_sum += np.sum(matrix[i, :]) * np.sum(matrix[:, i])
    OA = number / np.sum(matrix)
    AA_mean = np.mean(AA[matrix.sum(1) > 0])
    pe = total_sum / (np.sum(matrix) ** 2)
    Kappa = (OA - pe) / (1 - pe)
    return OA, AA_mean, Kappa, AA
