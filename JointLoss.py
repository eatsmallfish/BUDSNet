import numpy as np
import torch
import torch.nn.functional as F
import torch.nn as nn
from torch import Tensor
from .soft_ce import SoftCrossEntropyLoss
from .joint_loss import JointLoss
from .dice import DiceLoss
import math


class BUDSLossLoss(nn.Module):
    def __init__(self, ignore_index=255, lambda_b=0.2, lambda_u=0.1, lambda_aux=0.05):
        super().__init__()
        self.main_loss = JointLoss(SoftCrossEntropyLoss(smooth_factor=0.05, ignore_index=ignore_index),
                                   DiceLoss(smooth=0.05, ignore_index=ignore_index), 1.0, 1.0)
        self.lambda_b = lambda_b
        self.lambda_u = lambda_u
        self.lambda_aux = lambda_aux
        self.bce_loss = nn.BCEWithLogitsLoss()

    def get_gt_boundary(self, x):
        laplacian_kernel = torch.tensor(
            [-1, -1, -1, -1, 8, -1, -1, -1, -1],
            dtype=torch.float32).reshape(1, 1, 3, 3).requires_grad_(False).to(x.device)
        x = x.unsqueeze(1).float()
        x = F.conv2d(x, laplacian_kernel, padding=1)
        x = x.clamp(min=0)
        x[x >= 0.1] = 1.0
        x[x < 0.1] = 0.0
        return x

    def kl_divergence_binary(self, p, q):
        p = torch.clamp(p, 1e-6, 1.0 - 1e-6)
        q = torch.clamp(q, 1e-6, 1.0 - 1e-6)
        kl = p * torch.log(p / q) + (1 - p) * torch.log((1 - p) / (1 - q))
        return kl.mean()

    def forward(self, logits, labels, b_pred=None, u_map=None, u_list=None):

        loss_seg = self.main_loss(logits, labels)

        if b_pred is None or u_map is None:
            return loss_seg

        b_gt = self.get_gt_boundary(labels)

        loss_b = self.bce_loss(b_pred, b_gt)

        B_prob = torch.clamp(torch.sigmoid(b_pred), 1e-6, 1.0 - 1e-6).detach()
        U_top = torch.clamp(u_map, 1e-6, 1.0 - 1e-6)
        loss_u = self.kl_divergence_binary(B_prob, U_top)

        loss_aux = 0.0
        if u_list is not None and len(u_list) > 0:
            for u in u_list:
                b_gt_down = F.adaptive_avg_pool2d(b_gt, output_size=u.shape[2:])
                u_safe = torch.clamp(u, 1e-6, 1.0 - 1e-6)
                loss_aux += F.binary_cross_entropy(u_safe, b_gt_down)

            loss_aux = loss_aux / len(u_list)

        return loss_seg + self.lambda_b * loss_b + self.lambda_u * loss_u + self.lambda_aux * loss_aux
