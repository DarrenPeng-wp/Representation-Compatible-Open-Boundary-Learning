#!/usr/bin/env python
from __future__ import print_function

import argparse
import os
import pickle
import random
import shutil
import sys
import time
from collections import OrderedDict
import traceback

import csv
import numpy as np
import glob

# torch
import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim
import yaml
from tensorboardX import SummaryWriter
from tqdm import tqdm

from torchlight import DictAction
from model.ActionOOD import Model as HDGCN

import resource


rlimit = resource.getrlimit(resource.RLIMIT_NOFILE)
resource.setrlimit(
    resource.RLIMIT_NOFILE,
    (min(2048, rlimit[1]), rlimit[1])
)

def init_seed(seed):
    torch.cuda.manual_seed_all(seed)
    torch.manual_seed(seed)
    np.random.seed(seed)
    random.seed(seed)
    # torch.backends.cudnn.enabled = False
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False

def import_class(import_str):
    mod_str, _sep, class_str = import_str.rpartition('.')
    print(mod_str)
    __import__(mod_str)
    try:
        return getattr(sys.modules[mod_str], class_str)
    except AttributeError:
        raise ImportError('Class %s cannot be found (%s)' % (class_str, traceback.format_exception(*sys.exc_info())))

def str2bool(v):
    if v.lower() in ('yes', 'true', 't', 'y', '1'):
        return True
    elif v.lower() in ('no', 'false', 'f', 'n', '0'):
        return False
    else:
        raise argparse.ArgumentTypeError('Unsupported value encountered.')




class EnergySynOODLoss(nn.Module):
    """
    CE + ID energy hinge + synthetic OOD energy hinge.

    The implementation also records training statistics for analysis
    without changing the loss formulation, synthetic OOD generation,
    or feature-bank update order.
    """
    def __init__(self,
                 num_class,
                 feat_dim,
                 classifier,
                 m_in=-25.0,
                 m_out=-7.0,
                 alpha=0.1,
                 beta=0.5,
                 bank_size=128,
                 knn_k=10,
                 boundary_topk=16,
                 syn_per_sample=1,
                 sigma=0.10,
                 mix_alpha=1.0,
                 keep_ratio=0.50,
                 warmup_steps=200,
                 normalize_feat=False,
                 eps=1e-12):
        super().__init__()
        self.num_class = num_class
        self.feat_dim = feat_dim
        self.classifier = classifier

        self.m_in = m_in
        self.m_out = m_out
        self.alpha = alpha
        self.beta = beta

        self.bank_size = bank_size
        self.knn_k = knn_k
        self.boundary_topk = boundary_topk
        self.syn_per_sample = syn_per_sample
        self.sigma = sigma
        self.mix_alpha = mix_alpha
        self.keep_ratio = keep_ratio
        self.warmup_steps = warmup_steps
        self.normalize_feat = normalize_feat
        self.eps = eps

        self.register_buffer("bank", torch.zeros(num_class, bank_size, feat_dim))
        self.register_buffer("bank_count", torch.zeros(num_class, dtype=torch.long))
        self.register_buffer("bank_ptr", torch.zeros(num_class, dtype=torch.long))
        self.register_buffer("iters", torch.zeros(1, dtype=torch.long))

        self._reset_last_stats()

    def _reset_last_stats(self):
        # ---- loss components ----
        self.last_ce_loss = 0.0
        self.last_total_loss = 0.0
        self.last_id_energy_pen = 0.0
        self.last_syn_energy_pen = 0.0

        # ---- old scalar states, kept for compatibility ----
        self.last_syn_count = 0
        self.last_id_energy = 0.0
        self.last_syn_energy = 0.0
        self.last_pen_active = 0
        self.last_syn_generated = 0
        self.last_margin_gap = 0.0

        # ---- ID-side energy distribution ----
        self.last_id_hinge_positive_ratio = 0.0
        self.last_id_energy_q10 = 0.0
        self.last_id_energy_q25 = 0.0
        self.last_id_energy_q50 = 0.0
        self.last_id_energy_q75 = 0.0
        self.last_id_energy_q90 = 0.0
        self.last_id_energy_pen_q50 = 0.0
        self.last_id_energy_pen_q90 = 0.0
        self.last_id_energy_pen_max = 0.0

        # ---- synthetic energy distribution ----
        self.last_syn_energy_q10 = 0.0
        self.last_syn_energy_q25 = 0.0
        self.last_syn_energy_q50 = 0.0
        self.last_syn_energy_q75 = 0.0
        self.last_syn_energy_q90 = 0.0

        # ---- margin gap distribution, margin_gap = m_out - E_syn ----
        self.last_margin_gap_q10 = 0.0
        self.last_margin_gap_q25 = 0.0
        self.last_margin_gap_q50 = 0.0
        self.last_margin_gap_q75 = 0.0
        self.last_margin_gap_q90 = 0.0
        self.last_margin_gap_positive_ratio = 0.0
        self.last_margin_gap_negative_ratio = 0.0

        # ---- synthetic penalty distribution ----
        self.last_penalty_positive_ratio = 0.0
        self.last_penalty_mean = 0.0
        self.last_penalty_q50 = 0.0
        self.last_penalty_q90 = 0.0
        self.last_penalty_max = 0.0

        # energy-side definition:
        # inside / violation  = margin_gap > 0, i.e. E_syn < m_out, penalty positive
        # outside / satisfied = margin_gap <= 0, i.e. E_syn >= m_out, no synthetic hinge violation
        self.last_syn_outside_energy_ratio = 0.0
        self.last_syn_inside_energy_ratio = 0.0
        self.last_syn_boundary_violation_ratio = 0.0

        # ---- geometry ----
        self.last_syn_nearest_center_dist_mean = 0.0
        self.last_syn_nearest_center_dist_q10 = 0.0
        self.last_syn_nearest_center_dist_q50 = 0.0
        self.last_syn_nearest_center_dist_q90 = 0.0
        self.last_id_target_center_dist_mean = 0.0
        self.last_id_target_center_dist_q10 = 0.0
        self.last_id_target_center_dist_q50 = 0.0
        self.last_id_target_center_dist_q90 = 0.0
        self.last_syn_farther_than_id_q50_ratio = 0.0
        self.last_syn_farther_than_id_q75_ratio = 0.0

        # ---- bank / generation readiness ----
        self.last_bank_nonempty_class_ratio = 0.0
        self.last_bank_full_class_ratio = 0.0
        self.last_bank_count_min = 0.0
        self.last_bank_count_median = 0.0
        self.last_bank_count_max = 0.0

        self.last_warmup_blocked = 0
        self.last_unique_class_count = 0
        self.last_boundary_pool_available_class_count = 0
        self.last_boundary_pool_available_class_ratio = 0.0
        self.last_boundary_ready_sample_count = 0
        self.last_boundary_ready_sample_ratio = 0.0

        self.last_synthesis_attempt_count = 0
        self.last_synthesis_raw_count = 0
        self.last_synthesis_kept_count = 0
        self.last_synthesis_success_ratio = 0.0
        self.last_filter_keep_ratio = 0.0
        self.last_aux_success_count = 0
        self.last_aux_success_ratio = 0.0

        # ---- raw arrays for per-epoch NPZ ----
        self.last_id_energy_samples = None
        self.last_id_energy_pen_samples = None
        self.last_id_target_center_dist_samples = None

        self.last_syn_energy_samples = None
        self.last_syn_margin_samples = None
        self.last_syn_penalty_samples = None
        self.last_syn_nearest_center_dist_samples = None

    @torch.no_grad()
    def _safe_quantile(self, x, q):
        if x is None or x.numel() == 0:
            return 0.0
        return float(torch.quantile(x.detach().float(), q).detach().cpu())

    @torch.no_grad()
    def _l2_normalize(self, x):
        return x / (x.norm(p=2, dim=-1, keepdim=True) + self.eps)

    @torch.no_grad()
    def _prepare_feat(self, feat):
        if feat is None:
            return None
        if feat.dim() != 2:
            feat = feat.mean(dim=1)
        if self.normalize_feat:
            feat = self._l2_normalize(feat)
        return feat.detach()

    @torch.no_grad()
    def _bank_state_stats(self):
        bc = self.bank_count.detach().float()
        self.last_bank_nonempty_class_ratio = float((bc > 0).float().mean().cpu())
        self.last_bank_full_class_ratio = float((bc >= self.bank_size).float().mean().cpu())
        self.last_bank_count_min = float(bc.min().cpu())
        self.last_bank_count_median = float(torch.quantile(bc, 0.50).cpu())
        self.last_bank_count_max = float(bc.max().cpu())

    @torch.no_grad()
    def _valid_class_centers(self):
        centers = []
        labels = []
        for c in range(self.num_class):
            Xc = self._get_class_bank(c)
            if Xc is not None and Xc.size(0) > 0:
                centers.append(Xc.mean(dim=0))
                labels.append(c)
        if len(centers) == 0:
            return None, None
        return torch.stack(centers, dim=0), labels

    @torch.no_grad()
    def _target_center_distance(self, feat, target):
        centers, labels = self._valid_class_centers()
        if centers is None:
            return None
        label_to_pos = {int(c): i for i, c in enumerate(labels)}
        dists = []
        for i in range(feat.size(0)):
            c = int(target[i].item())
            if c not in label_to_pos:
                continue
            center = centers[label_to_pos[c]]
            dists.append(torch.norm(feat[i] - center, p=2))
        if len(dists) == 0:
            return None
        return torch.stack(dists, dim=0)

    @torch.no_grad()
    def _nearest_center_distance(self, x):
        centers, labels = self._valid_class_centers()
        if centers is None or centers.size(0) < 2:
            return None
        return torch.cdist(x, centers, p=2).min(dim=1).values

    @torch.no_grad()
    def _update_bank(self, feat, target):
        """
        Circular queue per class.
        原始逻辑保持不变。
        """
        for i in range(feat.size(0)):
            c = int(target[i].item())
            ptr = int(self.bank_ptr[c].item())

            self.bank[c, ptr].copy_(feat[i])

            ptr = (ptr + 1) % self.bank_size
            self.bank_ptr[c] = ptr
            self.bank_count[c] = min(
                self.bank_count[c] + 1,
                torch.tensor(self.bank_size, device=self.bank_count.device)
            )

    @torch.no_grad()
    def _get_class_bank(self, c):
        n = int(self.bank_count[c].item())
        if n <= 0:
            return None
        return self.bank[c, :n]

    @torch.no_grad()
    def _select_boundary_pool(self, c):
        """
        用同类 bank 的 kNN 距离挑边界样本。
        原始逻辑保持不变。
        """
        X = self._get_class_bank(c)
        if X is None:
            return None

        n = X.size(0)
        if n < max(self.knn_k + 1, 2):
            return None

        dist = torch.cdist(X, X, p=2)
        k_eff = min(self.knn_k + 1, n)
        knn_vals = dist.topk(k=k_eff, largest=False).values
        kth_dist = knn_vals[:, -1]

        topk = min(self.boundary_topk, n)
        idx = torch.topk(kth_dist, k=topk, largest=True).indices
        return X[idx]

    @torch.no_grad()
    def _sample_aux_feature(self, exclude_class):
        valid_classes = []
        for c in range(self.num_class):
            if c == exclude_class:
                continue
            if int(self.bank_count[c].item()) > 0:
                valid_classes.append(c)

        if len(valid_classes) == 0:
            return None

        ridx = torch.randint(0, len(valid_classes), (1,), device=self.bank.device).item()
        c2 = valid_classes[ridx]
        X2 = self._get_class_bank(c2)
        j = torch.randint(0, X2.size(0), (1,), device=X2.device).item()
        return X2[j]

    @torch.no_grad()
    def _filter_syn(self, syn_feat):
        """
        保留离已知类中心更远的一部分 synthetic 点。
        原始逻辑保持不变。
        """
        centers = []
        for c in range(self.num_class):
            Xc = self._get_class_bank(c)
            if Xc is not None and Xc.size(0) > 0:
                centers.append(Xc.mean(dim=0))

        if len(centers) < 2:
            return syn_feat

        centers = torch.stack(centers, dim=0)
        min_dist = torch.cdist(syn_feat, centers).min(dim=1).values
        keep = max(1, int(round(self.keep_ratio * syn_feat.size(0))))
        keep = min(keep, syn_feat.size(0))
        idx = torch.topk(min_dist, k=keep, largest=True).indices
        return syn_feat[idx]

    @torch.no_grad()
    def _synthesize_outliers(self, feat, target):
        """
        原始 synthetic OOD 生成逻辑保持不变；
        只增加 readiness / attempt / success / filter 统计。
        """
        if int(self.iters.item()) < self.warmup_steps:
            self.last_warmup_blocked = 1
            return None

        unique_classes = torch.unique(target).tolist()
        self.last_unique_class_count = int(len(unique_classes))

        boundary_cache = {}
        boundary_available = 0
        for c in unique_classes:
            pool = self._select_boundary_pool(int(c))
            boundary_cache[int(c)] = pool
            if pool is not None and pool.size(0) > 0:
                boundary_available += 1

        self.last_boundary_pool_available_class_count = int(boundary_available)
        self.last_boundary_pool_available_class_ratio = float(
            boundary_available / max(1, len(unique_classes))
        )

        syn_list = []
        beta_dist = torch.distributions.Beta(self.mix_alpha, self.mix_alpha)

        total_attempt = int(feat.size(0) * self.syn_per_sample)
        boundary_ready_sample_count = 0
        aux_success_count = 0

        self.last_synthesis_attempt_count = total_attempt

        for i in range(feat.size(0)):
            c = int(target[i].item())
            boundary_pool = boundary_cache.get(c, None)
            if boundary_pool is None or boundary_pool.size(0) == 0:
                continue

            boundary_ready_sample_count += 1

            for _ in range(self.syn_per_sample):
                # 1) 选边界样本
                b_idx = torch.randint(0, boundary_pool.size(0), (1,), device=feat.device).item()
                e_b = boundary_pool[b_idx]

                # 2) 选异类辅助样本
                e_aux = self._sample_aux_feature(exclude_class=c)
                if e_aux is None:
                    continue
                aux_success_count += 1

                # 3) modified mixup
                lam = beta_dist.sample((1,)).to(feat.device)[0]
                lam_p = torch.maximum(lam, 1.0 - lam)
                base = lam_p * e_b + (1.0 - lam_p) * e_aux

                # 4) Gaussian perturbation
                v = base + self.sigma * torch.randn_like(base)

                syn_list.append(v)

        self.last_boundary_ready_sample_count = int(boundary_ready_sample_count)
        self.last_boundary_ready_sample_ratio = float(
            boundary_ready_sample_count / max(1, feat.size(0))
        )
        self.last_aux_success_count = int(aux_success_count)
        self.last_aux_success_ratio = float(aux_success_count / max(1, total_attempt))

        if len(syn_list) == 0:
            self.last_synthesis_raw_count = 0
            self.last_synthesis_kept_count = 0
            self.last_synthesis_success_ratio = 0.0
            self.last_filter_keep_ratio = 0.0
            return None

        self.last_synthesis_raw_count = int(len(syn_list))
        self.last_synthesis_success_ratio = float(len(syn_list) / max(1, total_attempt))

        syn_feat = torch.stack(syn_list, dim=0)

        if self.normalize_feat:
            syn_feat = self._l2_normalize(syn_feat)

        raw_count = syn_feat.size(0)
        syn_feat = self._filter_syn(syn_feat)
        kept_count = syn_feat.size(0)

        self.last_synthesis_kept_count = int(kept_count)
        self.last_filter_keep_ratio = float(kept_count / max(1, raw_count))

        return syn_feat

    def forward(self, logits, target, feat=None):
        # 重置 batch 统计
        self._reset_last_stats()

        # ---------- 1. CE ----------
        ce_loss = F.cross_entropy(logits, target)
        self.last_ce_loss = float(ce_loss.detach().cpu())

        # ---------- 2. ID energy ----------
        E_id = -torch.logsumexp(logits, dim=1)
        id_energy_pen_vec = torch.pow(F.relu(E_id - self.m_in), 2)
        id_energy_pen = id_energy_pen_vec.mean()

        self.last_id_energy = float(E_id.mean().detach().cpu())
        self.last_id_energy_pen = float(id_energy_pen.detach().cpu())
        self.last_id_hinge_positive_ratio = float(
            (id_energy_pen_vec > 1e-12).float().mean().detach().cpu()
        )

        self.last_id_energy_q10 = self._safe_quantile(E_id, 0.10)
        self.last_id_energy_q25 = self._safe_quantile(E_id, 0.25)
        self.last_id_energy_q50 = self._safe_quantile(E_id, 0.50)
        self.last_id_energy_q75 = self._safe_quantile(E_id, 0.75)
        self.last_id_energy_q90 = self._safe_quantile(E_id, 0.90)

        self.last_id_energy_pen_q50 = self._safe_quantile(id_energy_pen_vec, 0.50)
        self.last_id_energy_pen_q90 = self._safe_quantile(id_energy_pen_vec, 0.90)
        self.last_id_energy_pen_max = float(id_energy_pen_vec.max().detach().cpu())

        self.last_id_energy_samples = E_id.detach().float().cpu().numpy()
        self.last_id_energy_pen_samples = id_energy_pen_vec.detach().float().cpu().numpy()

        syn_energy_pen = logits.new_tensor(0.0)

        if feat is not None:
            feat = self._prepare_feat(feat)

            # bank 状态基于旧 bank，和 synthetic 生成使用的 bank 一致
            self._bank_state_stats()

            id_target_dist = self._target_center_distance(feat, target)
            if id_target_dist is not None and id_target_dist.numel() > 0:
                self.last_id_target_center_dist_mean = float(id_target_dist.mean().detach().cpu())
                self.last_id_target_center_dist_q10 = self._safe_quantile(id_target_dist, 0.10)
                self.last_id_target_center_dist_q50 = self._safe_quantile(id_target_dist, 0.50)
                self.last_id_target_center_dist_q90 = self._safe_quantile(id_target_dist, 0.90)
                self.last_id_target_center_dist_samples = id_target_dist.detach().float().cpu().numpy()

            # 先基于旧 bank 合成 synthetic OOD
            with torch.no_grad():
                syn_feat = self._synthesize_outliers(feat, target)

            if syn_feat is not None and syn_feat.numel() > 0:
                syn_logits = F.linear(syn_feat, self.classifier.weight, self.classifier.bias)
                E_syn = -torch.logsumexp(syn_logits, dim=1)

                margin_gap = self.m_out - E_syn
                syn_penalty_vec = torch.pow(F.relu(margin_gap), 2)
                syn_energy_pen = syn_penalty_vec.mean()

                self.last_syn_generated = 1
                self.last_syn_count = int(syn_feat.size(0))
                self.last_syn_energy = float(E_syn.mean().detach().cpu())
                self.last_syn_energy_pen = float(syn_energy_pen.detach().cpu())
                self.last_pen_active = int(self.last_syn_energy_pen > 1e-8)
                self.last_margin_gap = float(margin_gap.mean().detach().cpu())

                self.last_syn_energy_q10 = self._safe_quantile(E_syn, 0.10)
                self.last_syn_energy_q25 = self._safe_quantile(E_syn, 0.25)
                self.last_syn_energy_q50 = self._safe_quantile(E_syn, 0.50)
                self.last_syn_energy_q75 = self._safe_quantile(E_syn, 0.75)
                self.last_syn_energy_q90 = self._safe_quantile(E_syn, 0.90)

                self.last_margin_gap_q10 = self._safe_quantile(margin_gap, 0.10)
                self.last_margin_gap_q25 = self._safe_quantile(margin_gap, 0.25)
                self.last_margin_gap_q50 = self._safe_quantile(margin_gap, 0.50)
                self.last_margin_gap_q75 = self._safe_quantile(margin_gap, 0.75)
                self.last_margin_gap_q90 = self._safe_quantile(margin_gap, 0.90)
                self.last_margin_gap_positive_ratio = float((margin_gap > 0).float().mean().detach().cpu())
                self.last_margin_gap_negative_ratio = float((margin_gap <= 0).float().mean().detach().cpu())

                self.last_penalty_positive_ratio = float((syn_penalty_vec > 1e-12).float().mean().detach().cpu())
                self.last_penalty_mean = float(syn_penalty_vec.mean().detach().cpu())
                self.last_penalty_q50 = self._safe_quantile(syn_penalty_vec, 0.50)
                self.last_penalty_q90 = self._safe_quantile(syn_penalty_vec, 0.90)
                self.last_penalty_max = float(syn_penalty_vec.max().detach().cpu())

                self.last_syn_outside_energy_ratio = float((margin_gap <= 0).float().mean().detach().cpu())
                self.last_syn_inside_energy_ratio = float((margin_gap > 0).float().mean().detach().cpu())
                self.last_syn_boundary_violation_ratio = self.last_syn_inside_energy_ratio

                syn_nearest_dist = self._nearest_center_distance(syn_feat)
                if syn_nearest_dist is not None and syn_nearest_dist.numel() > 0:
                    self.last_syn_nearest_center_dist_mean = float(syn_nearest_dist.mean().detach().cpu())
                    self.last_syn_nearest_center_dist_q10 = self._safe_quantile(syn_nearest_dist, 0.10)
                    self.last_syn_nearest_center_dist_q50 = self._safe_quantile(syn_nearest_dist, 0.50)
                    self.last_syn_nearest_center_dist_q90 = self._safe_quantile(syn_nearest_dist, 0.90)
                    self.last_syn_nearest_center_dist_samples = syn_nearest_dist.detach().float().cpu().numpy()

                    if id_target_dist is not None and id_target_dist.numel() > 0:
                        id_q50 = torch.quantile(id_target_dist.detach().float(), 0.50)
                        id_q75 = torch.quantile(id_target_dist.detach().float(), 0.75)
                        self.last_syn_farther_than_id_q50_ratio = float(
                            (syn_nearest_dist > id_q50).float().mean().detach().cpu()
                        )
                        self.last_syn_farther_than_id_q75_ratio = float(
                            (syn_nearest_dist > id_q75).float().mean().detach().cpu()
                        )

                self.last_syn_energy_samples = E_syn.detach().float().cpu().numpy()
                self.last_syn_margin_samples = margin_gap.detach().float().cpu().numpy()
                self.last_syn_penalty_samples = syn_penalty_vec.detach().float().cpu().numpy()

            # 最后再更新 bank，保持原始顺序
            with torch.no_grad():
                self._update_bank(feat, target)

        loss = ce_loss + self.alpha * id_energy_pen + self.beta * syn_energy_pen
        self.last_total_loss = float(loss.detach().cpu())

        with torch.no_grad():
            self.iters += 1

        return loss


class EnergyScoreLoss(nn.Module):
    def __init__(self):
        super(EnergyScoreLoss, self).__init__()

    def forward(self, x, target):
        m_in = -25.  # margin for sin-distribution; above this value will be penalized
        Ec_in = -torch.logsumexp(x, dim=1)
        ce_loss = F.cross_entropy(x, target)  
        loss = ce_loss + 0.1 * torch.pow(F.relu(Ec_in - m_in), 2).mean()
        return loss.mean()






def get_parser():
    # parameter priority: command line > config > default
    parser = argparse.ArgumentParser(
        description='Spatial Temporal Graph Convolution Network')
    parser.add_argument(
        '--work-dir',
        default='./work_dir',
        help='the work folder for storing results')

    parser.add_argument('-model_saved_name', default='')
    parser.add_argument(
        '--config',
        default=None,
        help='path to the configuration file')

    # processor
    parser.add_argument(
        '--phase', default='test', help='must be train or test')  # 训练/测试阶段
    parser.add_argument(
        '--save-score',
        type=str2bool,
        default=True,
        help='if ture, the classification score will be stored')  # 分类分数保存

    # visulize and debug
    parser.add_argument(
        '--seed', type=int, default=1, help='random seed for pytorch')
    parser.add_argument(
        '--log-interval',
        type=int,
        default=100,
        help='the interval for printing messages (#iteration)')
    parser.add_argument(
        '--save-interval',
        type=int,
        default=1,
        help='the interval for storing models (#iteration)')
    parser.add_argument(
        '--save-epoch',
        type=int,
        default=30,
        help='the start epoch to save model (#iteration)')
    parser.add_argument(
        '--eval-interval',
        type=int,
        default=5,
        help='the interval for evaluating models (#iteration)')
    parser.add_argument(
        '--print-log',
        type=str2bool,
        default=True,
        help='print logging or not')
    parser.add_argument(
        '--show-topk',
        type=int,
        default=[1, 5],
        nargs='+',
        help='which Top K accuracy will be shown')

    # feeder
    parser.add_argument(
        '--feeder', default='feeder.feeder', help='data loader will be used')
    parser.add_argument(
        '--num-worker',
        type=int,
        default=32,
        help='the number of worker for data loader')
    parser.add_argument(
        '--train-feeder-args',
        action=DictAction,
        default=dict(),
        help='the arguments of data loader for training')
    parser.add_argument(
        '--test-feeder-args',
        action=DictAction,
        default=dict(),
        help='the arguments of data loader for test')

    # model
    parser.add_argument('--model', default=None, help='the model will be used')
    parser.add_argument(
        '--model-args',
        action=DictAction,
        default=dict(),
        help='the arguments of model')
    parser.add_argument(
        '--weights',
        default= None,
        help='the weights for network initialization')  # 读取训练好的模型weights  在config里面也要写上
    parser.add_argument(
        '--ignore-weights',
        type=str,
        default=[],
        nargs='+',
        help='the name of weights which will be ignored in the initialization')

    # optim
    parser.add_argument(
        '--base-lr', type=float, default=0.01, help='initial learning rate')
    parser.add_argument(
        '--step',
        type=int,
        default=[20, 40, 60],
        nargs='+',
        help='the epoch where optimizer reduce the learning rate')
    parser.add_argument(
        '--device',
        type=int,
        default=1,
        nargs='+',
        help='the indexes of GPUs for training or testing')  # gpu
    parser.add_argument('--optimizer', default='SGD', help='type of optimizer')
    parser.add_argument(
        '--nesterov', type=str2bool, default=False, help='use nesterov or not')
    parser.add_argument(
        '--batch-size', type=int, default=256, help='training batch size')
    parser.add_argument(
        '--test-batch-size', type=int, default=256, help='test batch size')
    parser.add_argument(
        '--start-epoch',
        type=int,
        default=0,
        help='start training from which epoch')
    parser.add_argument(
        '--num-epoch',
        type=int,
        default=80,
        help='stop training in which epoch')
    parser.add_argument(
        '--weight-decay',
        type=float,
        default=0.0005,
        help='weight decay for optimizer')
    parser.add_argument(
        '--lr-ratio',
        type=float,
        default=0.001,
        help='decay rate for learning rate')
    parser.add_argument(
        '--lr-decay-rate',
        type=float,
        default=0.1,
        help='decay rate for learning rate')
    parser.add_argument('--warm_up_epoch', type=int, default=0)
    parser.add_argument(
        '--loss_type',
        type=str,
        default='CE',
        choices=['CE', 'Energy', 'EnergySynOOD']
    )
    parser.add_argument('--dist_type', type=str, default='Energy')

    parser.add_argument('--energy_m_in', type=float, default=-25.0)
    parser.add_argument('--energy_alpha', type=float, default=0.1)

    
    
    
    # ===== synthetic OOD params =====
    parser.add_argument('--synood_m_out', type=float, default=-7.0)
    parser.add_argument('--synood_beta', type=float, default=0.5)

    parser.add_argument('--synood_bank_size', type=int, default=128)
    parser.add_argument('--synood_knn_k', type=int, default=10)
    parser.add_argument('--synood_boundary_topk', type=int, default=16)

    parser.add_argument('--synood_per_sample', type=int, default=1)
    parser.add_argument('--synood_sigma', type=float, default=0.10)
    parser.add_argument('--synood_mix_alpha', type=float, default=1.0)
    parser.add_argument('--synood_keep_ratio', type=float, default=0.5)

    parser.add_argument('--synood_warmup', type=int, default=200)
    parser.add_argument('--synood_norm_feat', type=str2bool, default=False)
    
    
    return parser


class Processor():
    """ 
        Processor for Skeleton-based Action Recgnition
    """

    def __init__(self, arg):
        self.arg = arg
        self.save_arg()
        if arg.phase == 'train':
            if not arg.train_feeder_args['debug']:
                arg.model_saved_name = os.path.join(arg.work_dir, 'runs')
                if os.path.isdir(arg.model_saved_name):
                    print('log_dir: ', arg.model_saved_name, 'already exist')
                    answer = input('delete it? y/n:')
                    if answer == 'y':
                        shutil.rmtree(arg.model_saved_name)
                        print('Dir removed: ', arg.model_saved_name)
                        input('Refresh the website of tensorboard by pressing any keys')
                    else:
                        print('Dir not removed: ', arg.model_saved_name)
                self.train_writer = SummaryWriter(os.path.join(arg.model_saved_name, 'train'), 'train')
                self.val_writer = SummaryWriter(os.path.join(arg.model_saved_name, 'val'), 'val')
            else:
                self.train_writer = self.val_writer = SummaryWriter(os.path.join(arg.model_saved_name, 'test'), 'test')
        self.global_step = 0
        # pdb.set_trace()
        self.load_model()

        if self.arg.phase == 'model_size':
            pass
        else:
            self.load_optimizer()
            self.load_data()
        self.lr = self.arg.base_lr
        self.best_acc = 0
        self.best_acc_epoch = 0

        self.model = self.model.cuda(self.output_device)

        if type(self.arg.device) is list:
            if len(self.arg.device) > 1:
                self.model = nn.DataParallel(
                    self.model,
                    device_ids=self.arg.device,
                    output_device=self.output_device)

    def load_data(self):
        Feeder = import_class(self.arg.feeder)
        self.data_loader = dict()
        if self.arg.phase == 'train':
            self.data_loader['train'] = torch.utils.data.DataLoader(
                dataset=Feeder(**self.arg.train_feeder_args),
                batch_size=self.arg.batch_size,
                shuffle=True,
                num_workers=self.arg.num_worker,
                drop_last=True,
                worker_init_fn=init_seed)
        self.data_loader['test'] = torch.utils.data.DataLoader(
            dataset=Feeder(**self.arg.test_feeder_args),
            batch_size=self.arg.test_batch_size,
            shuffle=False,
            num_workers=self.arg.num_worker,
            drop_last=False,
            worker_init_fn=init_seed)

    def load_model(self):
        output_device = self.arg.device[0] if type(self.arg.device) is list else self.arg.device
        self.output_device = output_device
        self.arg.model_args['method'] = 'ours'
        print(self.arg.model)
      
        
            
        self.model = HDGCN(**self.arg.model_args)

        if self.arg.loss_type == 'CE':
             self.loss = nn.CrossEntropyLoss().cuda(output_device)
        elif self.arg.loss_type == 'Energy':
            self.loss = EnergyScoreLoss().cuda(output_device)
        elif self.arg.loss_type == 'EnergySynOOD':
            model_ = self.model.module if isinstance(self.model, nn.DataParallel) else self.model
            feat_dim = model_.fc.in_features
            num_class = model_.num_class

            self.loss = EnergySynOODLoss(
                num_class=num_class,
                feat_dim=feat_dim,
                classifier=model_.fc,
                m_in=self.arg.energy_m_in,
                m_out=self.arg.synood_m_out,
                alpha=self.arg.energy_alpha,
                beta=self.arg.synood_beta,
                bank_size=self.arg.synood_bank_size,
                knn_k=self.arg.synood_knn_k,
                boundary_topk=self.arg.synood_boundary_topk,
                syn_per_sample=self.arg.synood_per_sample,
                sigma=self.arg.synood_sigma,
                mix_alpha=self.arg.synood_mix_alpha,
                keep_ratio=self.arg.synood_keep_ratio,
                warmup_steps=self.arg.synood_warmup,
                normalize_feat=self.arg.synood_norm_feat
            ).cuda(output_device)
        else:
            raise ValueError(
                f"Unsupported loss_type: {self.arg.loss_type}. "
                "Expected one of: CE, Energy, EnergySynOOD."
            )


        if self.arg.weights:
            self.global_step = int(self.arg.weights[:-3].split('-')[-1])
            self.print_log('Load weights from {}.'.format(self.arg.weights))
            if '.pkl' in self.arg.weights:
                with open(self.arg.weights, 'r') as f:
                    weights = pickle.load(f)
            else:
                weights = torch.load(self.arg.weights)

            weights = OrderedDict([[k.split('module.')[-1], v.cuda(output_device)] for k, v in weights.items()])

            keys = list(weights.keys())
            for w in self.arg.ignore_weights:
                for key in keys:
                    if w in key:
                        if weights.pop(key, None) is not None:
                            self.print_log('Sucessfully Remove Weights: {}.'.format(key))
                        else:
                            self.print_log('Can Not Remove Weights: {}.'.format(key))

            try:
                self.model.load_state_dict(weights)
            except:
                state = self.model.state_dict()
                diff = list(set(state.keys()).difference(set(weights.keys())))
                print('Can not find these weights:')
                for d in diff:
                    print('  ' + d)
                state.update(weights)
                self.model.load_state_dict(state)

    def load_optimizer(self):
        if self.arg.optimizer == 'SGD':
            self.optimizer = optim.SGD(
                self.model.parameters(),
                lr=self.arg.base_lr,
                momentum=0.9,
                nesterov=self.arg.nesterov,
                weight_decay=self.arg.weight_decay)
        elif self.arg.optimizer == 'Adam':
            self.optimizer = optim.Adam(
                self.model.parameters(),
                lr=self.arg.base_lr,
                weight_decay=self.arg.weight_decay)
        else:
            raise ValueError()

        self.print_log('using warm up, epoch: {}'.format(self.arg.warm_up_epoch))

    def save_arg(self):
        # save arg
        arg_dict = vars(self.arg)
        if not os.path.exists(self.arg.work_dir):
            os.makedirs(self.arg.work_dir)
        with open('{}/config.yaml'.format(self.arg.work_dir), 'w') as f:
            f.write(f"# command line: {' '.join(sys.argv)}\n\n")
            yaml.dump(arg_dict, f)

    def adjust_learning_rate(self, epoch, idx):
        if self.arg.optimizer == 'SGD' or self.arg.optimizer == 'Adam':
            if epoch < self.arg.warm_up_epoch:
                lr = self.arg.base_lr * (epoch + 1) / self.arg.warm_up_epoch
            else:
                T_max = len(self.data_loader['train']) * (self.arg.num_epoch - self.arg.warm_up_epoch)
                T_cur = len(self.data_loader['train']) * (epoch - self.arg.warm_up_epoch) + idx

                eta_min = self.arg.base_lr * self.arg.lr_ratio
                lr = eta_min + 0.5 * (self.arg.base_lr - eta_min) * (1 + np.cos((T_cur / T_max) * np.pi))
            for param_group in self.optimizer.param_groups:
                param_group['lr'] = lr
            return lr
        else:
            raise ValueError()

    def print_log(self, str, print_time=True):
        if print_time:
            localtime = time.asctime(time.localtime(time.time()))
            str = "[ " + localtime + ' ] ' + str
        print(str)
        if self.arg.print_log:
            with open('{}/log.txt'.format(self.arg.work_dir), 'a') as f:
                print(str, file=f)

    def record_time(self):
        self.cur_time = time.time()
        return self.cur_time

    def split_time(self):
        split_time = time.time() - self.cur_time
        self.record_time()
        return split_time

    

    def train(self, epoch, save_model=False):
        self.model.train()
        self.print_log('Training epoch: {}'.format(epoch + 1))
        loader = self.data_loader['train']

        loss_value = []
        acc_value = []
        self.train_writer.add_scalar('epoch', epoch, self.global_step)

        # ===== 新增：epoch级状态摘要累加器 =====
        
        synood_batch_total = 0
        synood_active_batches = 0
        synood_generated_batches = 0

        synood_pen_sum = 0.0
        synood_syn_count_sum = 0.0
        synood_margin_gap_sum = 0.0

        # ===== EnergySynOOD detailed epoch accumulators =====
        synood_ce_loss_sum = 0.0
        synood_total_loss_sum = 0.0
        synood_id_energy_pen_sum = 0.0
        synood_id_hinge_ratio_sum = 0.0

        synood_bank_nonempty_ratio_sum = 0.0
        synood_bank_full_ratio_sum = 0.0
        synood_bank_count_min_sum = 0.0
        synood_bank_count_median_sum = 0.0
        synood_bank_count_max_sum = 0.0

        synood_warmup_blocked_sum = 0.0
        synood_unique_class_count_sum = 0.0
        synood_boundary_pool_available_class_ratio_sum = 0.0
        synood_boundary_ready_sample_ratio_sum = 0.0

        synood_attempt_count_sum = 0.0
        synood_raw_count_sum = 0.0
        synood_kept_count_sum = 0.0
        synood_success_ratio_sum = 0.0
        synood_filter_keep_ratio_sum = 0.0
        synood_aux_success_ratio_sum = 0.0

        synood_outside_ratio_sum = 0.0
        synood_inside_ratio_sum = 0.0
        synood_boundary_violation_ratio_sum = 0.0
        synood_farther_than_id_q50_ratio_sum = 0.0
        synood_farther_than_id_q75_ratio_sum = 0.0

        synood_id_energy_all = []
        synood_id_energy_pen_all = []
        synood_id_target_center_dist_all = []

        synood_energy_all = []
        synood_margin_all = []
        synood_penalty_all = []
        synood_nearest_center_dist_all = []

        synood_count_per_batch = []
        self.record_time()
        timer = dict(dataloader=0.001, model=0.001, statistics=0.001)
        process = tqdm(loader)

        for batch_idx, (data, label, index) in enumerate(process):

            self.adjust_learning_rate(epoch, batch_idx)

            self.global_step += 1
            with torch.no_grad():
                data = data.float().cuda(self.output_device)
                label = label.long().cuda(self.output_device)
            timer['dataloader'] += self.split_time()

          

            output, feat = self.model(data)

            if self.arg.loss_type in ['Energy', 'CE']:
                loss = self.loss(output, label)
            else:
                loss = self.loss(output, label, feat)

                if self.arg.loss_type == 'EnergySynOOD' and self.global_step % 50 == 0:
                    self.train_writer.add_scalar(
                        'synood/syn_count',
                        self.loss.last_syn_count,
                        self.global_step
                    )
                    self.train_writer.add_scalar(
                        'synood/id_energy_mean',
                        self.loss.last_id_energy,
                        self.global_step
                    )
                    self.train_writer.add_scalar(
                        'synood/syn_energy_mean',
                        self.loss.last_syn_energy,
                        self.global_step
                    )


                if self.arg.loss_type == 'EnergySynOOD':
                    synood_batch_total += 1
                    synood_active_batches += int(self.loss.last_pen_active)
                    synood_generated_batches += int(self.loss.last_syn_generated)

                    synood_pen_sum += float(self.loss.last_syn_energy_pen)
                    synood_syn_count_sum += float(self.loss.last_syn_count)
                    synood_margin_gap_sum += float(self.loss.last_margin_gap)

                    synood_ce_loss_sum += float(self.loss.last_ce_loss)
                    synood_total_loss_sum += float(self.loss.last_total_loss)
                    synood_id_energy_pen_sum += float(self.loss.last_id_energy_pen)
                    synood_id_hinge_ratio_sum += float(self.loss.last_id_hinge_positive_ratio)

                    synood_bank_nonempty_ratio_sum += float(self.loss.last_bank_nonempty_class_ratio)
                    synood_bank_full_ratio_sum += float(self.loss.last_bank_full_class_ratio)
                    synood_bank_count_min_sum += float(self.loss.last_bank_count_min)
                    synood_bank_count_median_sum += float(self.loss.last_bank_count_median)
                    synood_bank_count_max_sum += float(self.loss.last_bank_count_max)

                    synood_warmup_blocked_sum += float(self.loss.last_warmup_blocked)
                    synood_unique_class_count_sum += float(self.loss.last_unique_class_count)
                    synood_boundary_pool_available_class_ratio_sum += float(self.loss.last_boundary_pool_available_class_ratio)
                    synood_boundary_ready_sample_ratio_sum += float(self.loss.last_boundary_ready_sample_ratio)

                    synood_attempt_count_sum += float(self.loss.last_synthesis_attempt_count)
                    synood_raw_count_sum += float(self.loss.last_synthesis_raw_count)
                    synood_kept_count_sum += float(self.loss.last_synthesis_kept_count)
                    synood_success_ratio_sum += float(self.loss.last_synthesis_success_ratio)
                    synood_filter_keep_ratio_sum += float(self.loss.last_filter_keep_ratio)
                    synood_aux_success_ratio_sum += float(self.loss.last_aux_success_ratio)

                    synood_outside_ratio_sum += float(self.loss.last_syn_outside_energy_ratio)
                    synood_inside_ratio_sum += float(self.loss.last_syn_inside_energy_ratio)
                    synood_boundary_violation_ratio_sum += float(self.loss.last_syn_boundary_violation_ratio)
                    synood_farther_than_id_q50_ratio_sum += float(self.loss.last_syn_farther_than_id_q50_ratio)
                    synood_farther_than_id_q75_ratio_sum += float(self.loss.last_syn_farther_than_id_q75_ratio)

                    synood_count_per_batch.append(float(self.loss.last_syn_count))

                    if self.loss.last_id_energy_samples is not None:
                        synood_id_energy_all.append(self.loss.last_id_energy_samples)
                    if self.loss.last_id_energy_pen_samples is not None:
                        synood_id_energy_pen_all.append(self.loss.last_id_energy_pen_samples)
                    if self.loss.last_id_target_center_dist_samples is not None:
                        synood_id_target_center_dist_all.append(self.loss.last_id_target_center_dist_samples)

                    if self.loss.last_syn_energy_samples is not None:
                        synood_energy_all.append(self.loss.last_syn_energy_samples)
                    if self.loss.last_syn_margin_samples is not None:
                        synood_margin_all.append(self.loss.last_syn_margin_samples)
                    if self.loss.last_syn_penalty_samples is not None:
                        synood_penalty_all.append(self.loss.last_syn_penalty_samples)
                    if self.loss.last_syn_nearest_center_dist_samples is not None:
                        synood_nearest_center_dist_all.append(self.loss.last_syn_nearest_center_dist_samples)


            # backward
            self.optimizer.zero_grad()
            loss.backward()
            self.optimizer.step()

            loss_value.append(loss.data.item())
            timer['model'] += self.split_time()

            value, predict_label = torch.max(output.data, 1)
            acc = torch.mean((predict_label == label.data).float())
            acc_value.append(acc.data.item())
            self.train_writer.add_scalar('acc', acc, self.global_step)
            self.train_writer.add_scalar('loss', loss.data.item(), self.global_step)

            # statistics
            self.lr = self.optimizer.param_groups[0]['lr']
            self.train_writer.add_scalar('lr', self.lr, self.global_step)
            timer['statistics'] += self.split_time()
            
            if self.global_step % 200 == 0:
                self.print_log(f"feat var mean = {feat.var(dim=0).mean().item():.6f}")

        def _cat_np(xs):
            if xs is None or len(xs) == 0:
                return np.asarray([], dtype=np.float32)
            return np.concatenate(xs, axis=0).astype(np.float32)

        def _mean_np(x):
            return float(np.mean(x)) if x.size > 0 else 0.0

        def _max_np(x):
            return float(np.max(x)) if x.size > 0 else 0.0

        def _q_np(x, q):
            return float(np.quantile(x, q)) if x.size > 0 else 0.0

        if self.arg.loss_type == 'EnergySynOOD' and synood_batch_total > 0:
            id_energy_all = _cat_np(synood_id_energy_all)
            id_energy_pen_all = _cat_np(synood_id_energy_pen_all)
            id_target_center_dist_all = _cat_np(synood_id_target_center_dist_all)

            syn_energy_all_np = _cat_np(synood_energy_all)
            margin_all = _cat_np(synood_margin_all)
            penalty_all = _cat_np(synood_penalty_all)
            syn_nearest_center_dist_all = _cat_np(synood_nearest_center_dist_all)
            syn_count_per_batch_np = np.asarray(synood_count_per_batch, dtype=np.float32)

            epoch_active_batch_ratio = synood_active_batches / synood_batch_total
            epoch_generated_batch_ratio = synood_generated_batches / synood_batch_total
            epoch_nonzero_penalty_batch_ratio = epoch_active_batch_ratio

            epoch_mean_syn_energy_pen = synood_pen_sum / synood_batch_total
            epoch_mean_num_syn_generated = synood_syn_count_sum / synood_batch_total
            epoch_mean_margin_gap = synood_margin_gap_sum / synood_batch_total

            epoch_mean_ce_loss = synood_ce_loss_sum / synood_batch_total
            epoch_mean_total_loss = synood_total_loss_sum / synood_batch_total
            epoch_mean_id_energy_pen = synood_id_energy_pen_sum / synood_batch_total
            epoch_id_hinge_positive_ratio = synood_id_hinge_ratio_sum / synood_batch_total

            epoch_id_energy_mean = _mean_np(id_energy_all)
            epoch_id_energy_q10 = _q_np(id_energy_all, 0.10)
            epoch_id_energy_q25 = _q_np(id_energy_all, 0.25)
            epoch_id_energy_q50 = _q_np(id_energy_all, 0.50)
            epoch_id_energy_q75 = _q_np(id_energy_all, 0.75)
            epoch_id_energy_q90 = _q_np(id_energy_all, 0.90)

            epoch_id_energy_pen_q50 = _q_np(id_energy_pen_all, 0.50)
            epoch_id_energy_pen_q90 = _q_np(id_energy_pen_all, 0.90)
            epoch_id_energy_pen_max = _max_np(id_energy_pen_all)

            epoch_bank_nonempty_class_ratio = synood_bank_nonempty_ratio_sum / synood_batch_total
            epoch_bank_full_class_ratio = synood_bank_full_ratio_sum / synood_batch_total
            epoch_bank_count_min = synood_bank_count_min_sum / synood_batch_total
            epoch_bank_count_median = synood_bank_count_median_sum / synood_batch_total
            epoch_bank_count_max = synood_bank_count_max_sum / synood_batch_total

            epoch_warmup_blocked_ratio = synood_warmup_blocked_sum / synood_batch_total
            epoch_unique_class_count_mean = synood_unique_class_count_sum / synood_batch_total
            epoch_boundary_pool_available_class_ratio = synood_boundary_pool_available_class_ratio_sum / synood_batch_total
            epoch_boundary_ready_sample_ratio = synood_boundary_ready_sample_ratio_sum / synood_batch_total

            epoch_synthesis_attempt_count_mean = synood_attempt_count_sum / synood_batch_total
            epoch_synthesis_raw_count_mean = synood_raw_count_sum / synood_batch_total
            epoch_synthesis_kept_count_mean = synood_kept_count_sum / synood_batch_total
            epoch_synthesis_success_ratio = synood_success_ratio_sum / synood_batch_total
            epoch_filter_keep_ratio = synood_filter_keep_ratio_sum / synood_batch_total
            epoch_aux_success_ratio = synood_aux_success_ratio_sum / synood_batch_total

            epoch_syn_sample_count = int(margin_all.size)
            epoch_syn_count_q10 = _q_np(syn_count_per_batch_np, 0.10)
            epoch_syn_count_q50 = _q_np(syn_count_per_batch_np, 0.50)
            epoch_syn_count_q90 = _q_np(syn_count_per_batch_np, 0.90)
            epoch_syn_count_max = _max_np(syn_count_per_batch_np)

            epoch_margin_gap_mean = _mean_np(margin_all)
            epoch_margin_gap_q10 = _q_np(margin_all, 0.10)
            epoch_margin_gap_q25 = _q_np(margin_all, 0.25)
            epoch_margin_gap_q50 = _q_np(margin_all, 0.50)
            epoch_margin_gap_q75 = _q_np(margin_all, 0.75)
            epoch_margin_gap_q90 = _q_np(margin_all, 0.90)
            epoch_margin_gap_positive_ratio = float(np.mean(margin_all > 0)) if margin_all.size > 0 else 0.0
            epoch_margin_gap_negative_ratio = float(np.mean(margin_all <= 0)) if margin_all.size > 0 else 0.0

            epoch_penalty_positive_ratio = float(np.mean(penalty_all > 1e-12)) if penalty_all.size > 0 else 0.0
            epoch_penalty_mean = _mean_np(penalty_all)
            epoch_penalty_q50 = _q_np(penalty_all, 0.50)
            epoch_penalty_q90 = _q_np(penalty_all, 0.90)
            epoch_penalty_max = _max_np(penalty_all)

            epoch_syn_energy_mean = _mean_np(syn_energy_all_np)
            epoch_syn_energy_q10 = _q_np(syn_energy_all_np, 0.10)
            epoch_syn_energy_q25 = _q_np(syn_energy_all_np, 0.25)
            epoch_syn_energy_q50 = _q_np(syn_energy_all_np, 0.50)
            epoch_syn_energy_q75 = _q_np(syn_energy_all_np, 0.75)
            epoch_syn_energy_q90 = _q_np(syn_energy_all_np, 0.90)

            epoch_syn_outside_energy_ratio = synood_outside_ratio_sum / synood_batch_total
            epoch_syn_inside_energy_ratio = synood_inside_ratio_sum / synood_batch_total
            epoch_syn_boundary_violation_ratio = synood_boundary_violation_ratio_sum / synood_batch_total

            epoch_syn_nearest_center_dist_mean = _mean_np(syn_nearest_center_dist_all)
            epoch_syn_nearest_center_dist_q10 = _q_np(syn_nearest_center_dist_all, 0.10)
            epoch_syn_nearest_center_dist_q50 = _q_np(syn_nearest_center_dist_all, 0.50)
            epoch_syn_nearest_center_dist_q90 = _q_np(syn_nearest_center_dist_all, 0.90)

            epoch_id_target_center_dist_mean = _mean_np(id_target_center_dist_all)
            epoch_id_target_center_dist_q10 = _q_np(id_target_center_dist_all, 0.10)
            epoch_id_target_center_dist_q50 = _q_np(id_target_center_dist_all, 0.50)
            epoch_id_target_center_dist_q90 = _q_np(id_target_center_dist_all, 0.90)

            if syn_nearest_center_dist_all.size > 0 and id_target_center_dist_all.size > 0:
                id_epoch_q50 = np.quantile(id_target_center_dist_all, 0.50)
                id_epoch_q75 = np.quantile(id_target_center_dist_all, 0.75)
                epoch_syn_farther_than_epoch_id_q50_ratio = float(np.mean(syn_nearest_center_dist_all > id_epoch_q50))
                epoch_syn_farther_than_epoch_id_q75_ratio = float(np.mean(syn_nearest_center_dist_all > id_epoch_q75))
            else:
                epoch_syn_farther_than_epoch_id_q50_ratio = 0.0
                epoch_syn_farther_than_epoch_id_q75_ratio = 0.0

            epoch_syn_farther_than_batch_id_q50_ratio = synood_farther_than_id_q50_ratio_sum / synood_batch_total
            epoch_syn_farther_than_batch_id_q75_ratio = synood_farther_than_id_q75_ratio_sum / synood_batch_total

            # Save raw arrays for future figures / reviewer questions.
            npz_dir = os.path.join(self.arg.work_dir, 'synood_detailed_npz')
            os.makedirs(npz_dir, exist_ok=True)
            np.savez_compressed(
                os.path.join(npz_dir, f'epoch_{epoch+1:03d}.npz'),
                id_energy_all=id_energy_all,
                id_energy_pen_all=id_energy_pen_all,
                id_target_center_dist_all=id_target_center_dist_all,
                syn_energy_all=syn_energy_all_np,
                margin_gap_all=margin_all,
                syn_penalty_all=penalty_all,
                syn_nearest_center_dist_all=syn_nearest_center_dist_all,
                syn_count_per_batch=syn_count_per_batch_np,
            )

        else:
            epoch_active_batch_ratio = 0.0
            epoch_generated_batch_ratio = 0.0
            epoch_nonzero_penalty_batch_ratio = 0.0
            epoch_mean_syn_energy_pen = 0.0
            epoch_mean_num_syn_generated = 0.0
            epoch_mean_margin_gap = 0.0
            epoch_mean_ce_loss = 0.0
            epoch_mean_total_loss = 0.0
            epoch_mean_id_energy_pen = 0.0
            epoch_id_hinge_positive_ratio = 0.0

            epoch_id_energy_mean = 0.0
            epoch_id_energy_q10 = epoch_id_energy_q25 = epoch_id_energy_q50 = 0.0
            epoch_id_energy_q75 = epoch_id_energy_q90 = 0.0
            epoch_id_energy_pen_q50 = epoch_id_energy_pen_q90 = epoch_id_energy_pen_max = 0.0

            epoch_bank_nonempty_class_ratio = 0.0
            epoch_bank_full_class_ratio = 0.0
            epoch_bank_count_min = epoch_bank_count_median = epoch_bank_count_max = 0.0
            epoch_warmup_blocked_ratio = 0.0
            epoch_unique_class_count_mean = 0.0
            epoch_boundary_pool_available_class_ratio = 0.0
            epoch_boundary_ready_sample_ratio = 0.0
            epoch_synthesis_attempt_count_mean = 0.0
            epoch_synthesis_raw_count_mean = 0.0
            epoch_synthesis_kept_count_mean = 0.0
            epoch_synthesis_success_ratio = 0.0
            epoch_filter_keep_ratio = 0.0
            epoch_aux_success_ratio = 0.0

            epoch_syn_sample_count = 0
            epoch_syn_count_q10 = epoch_syn_count_q50 = epoch_syn_count_q90 = epoch_syn_count_max = 0.0

            epoch_margin_gap_mean = 0.0
            epoch_margin_gap_q10 = epoch_margin_gap_q25 = epoch_margin_gap_q50 = 0.0
            epoch_margin_gap_q75 = epoch_margin_gap_q90 = 0.0
            epoch_margin_gap_positive_ratio = 0.0
            epoch_margin_gap_negative_ratio = 0.0

            epoch_penalty_positive_ratio = 0.0
            epoch_penalty_mean = 0.0
            epoch_penalty_q50 = 0.0
            epoch_penalty_q90 = 0.0
            epoch_penalty_max = 0.0

            epoch_syn_energy_mean = 0.0
            epoch_syn_energy_q10 = epoch_syn_energy_q25 = epoch_syn_energy_q50 = 0.0
            epoch_syn_energy_q75 = epoch_syn_energy_q90 = 0.0

            epoch_syn_outside_energy_ratio = 0.0
            epoch_syn_inside_energy_ratio = 0.0
            epoch_syn_boundary_violation_ratio = 0.0

            epoch_syn_nearest_center_dist_mean = 0.0
            epoch_syn_nearest_center_dist_q10 = 0.0
            epoch_syn_nearest_center_dist_q50 = 0.0
            epoch_syn_nearest_center_dist_q90 = 0.0

            epoch_id_target_center_dist_mean = 0.0
            epoch_id_target_center_dist_q10 = 0.0
            epoch_id_target_center_dist_q50 = 0.0
            epoch_id_target_center_dist_q90 = 0.0

            epoch_syn_farther_than_epoch_id_q50_ratio = 0.0
            epoch_syn_farther_than_epoch_id_q75_ratio = 0.0
            epoch_syn_farther_than_batch_id_q50_ratio = 0.0
            epoch_syn_farther_than_batch_id_q75_ratio = 0.0

        if self.arg.loss_type == 'EnergySynOOD':
            csv_path = os.path.join(self.arg.work_dir, 'synood_epoch_summary.csv')
            file_exists = os.path.exists(csv_path)

            with open(csv_path, 'a', newline='') as f:
                writer = csv.writer(f)
                if not file_exists:
                    writer.writerow([
                        'epoch',

                        'generated_batch_ratio',
                        'active_batch_ratio',
                        'nonzero_penalty_batch_ratio',

                        'mean_ce_loss',
                        'mean_total_loss',

                        'mean_syn_energy_pen',
                        'mean_num_syn_generated',
                        'mean_margin_gap',

                        'mean_id_energy_pen',
                        'id_hinge_positive_ratio',

                        'id_energy_mean',
                        'id_energy_q10',
                        'id_energy_q25',
                        'id_energy_q50',
                        'id_energy_q75',
                        'id_energy_q90',
                        'id_energy_pen_q50',
                        'id_energy_pen_q90',
                        'id_energy_pen_max',

                        'bank_nonempty_class_ratio',
                        'bank_full_class_ratio',
                        'bank_count_min',
                        'bank_count_median',
                        'bank_count_max',

                        'warmup_blocked_ratio',
                        'unique_class_count_mean',
                        'boundary_pool_available_class_ratio',
                        'boundary_ready_sample_ratio',
                        'synthesis_attempt_count_mean',
                        'synthesis_raw_count_mean',
                        'synthesis_kept_count_mean',
                        'synthesis_success_ratio',
                        'filter_keep_ratio',
                        'aux_success_ratio',

                        'syn_sample_count',
                        'syn_count_q10',
                        'syn_count_q50',
                        'syn_count_q90',
                        'syn_count_max',

                        'margin_gap_mean',
                        'margin_gap_q10',
                        'margin_gap_q25',
                        'margin_gap_q50',
                        'margin_gap_q75',
                        'margin_gap_q90',
                        'margin_gap_positive_ratio',
                        'margin_gap_negative_ratio',

                        'penalty_positive_ratio',
                        'penalty_mean',
                        'penalty_q50',
                        'penalty_q90',
                        'penalty_max',

                        'syn_energy_mean',
                        'syn_energy_q10',
                        'syn_energy_q25',
                        'syn_energy_q50',
                        'syn_energy_q75',
                        'syn_energy_q90',

                        'syn_outside_energy_ratio',
                        'syn_inside_energy_ratio',
                        'syn_boundary_violation_ratio',

                        'syn_nearest_center_dist_mean',
                        'syn_nearest_center_dist_q10',
                        'syn_nearest_center_dist_q50',
                        'syn_nearest_center_dist_q90',

                        'id_target_center_dist_mean',
                        'id_target_center_dist_q10',
                        'id_target_center_dist_q50',
                        'id_target_center_dist_q90',

                        'syn_farther_than_epoch_id_q50_ratio',
                        'syn_farther_than_epoch_id_q75_ratio',
                        'syn_farther_than_batch_id_q50_ratio',
                        'syn_farther_than_batch_id_q75_ratio',
                    ])
                writer.writerow([
                    epoch + 1,

                    epoch_generated_batch_ratio,
                    epoch_active_batch_ratio,
                    epoch_nonzero_penalty_batch_ratio,

                    epoch_mean_ce_loss,
                    epoch_mean_total_loss,

                    epoch_mean_syn_energy_pen,
                    epoch_mean_num_syn_generated,
                    epoch_mean_margin_gap,

                    epoch_mean_id_energy_pen,
                    epoch_id_hinge_positive_ratio,

                    epoch_id_energy_mean,
                    epoch_id_energy_q10,
                    epoch_id_energy_q25,
                    epoch_id_energy_q50,
                    epoch_id_energy_q75,
                    epoch_id_energy_q90,
                    epoch_id_energy_pen_q50,
                    epoch_id_energy_pen_q90,
                    epoch_id_energy_pen_max,

                    epoch_bank_nonempty_class_ratio,
                    epoch_bank_full_class_ratio,
                    epoch_bank_count_min,
                    epoch_bank_count_median,
                    epoch_bank_count_max,

                    epoch_warmup_blocked_ratio,
                    epoch_unique_class_count_mean,
                    epoch_boundary_pool_available_class_ratio,
                    epoch_boundary_ready_sample_ratio,
                    epoch_synthesis_attempt_count_mean,
                    epoch_synthesis_raw_count_mean,
                    epoch_synthesis_kept_count_mean,
                    epoch_synthesis_success_ratio,
                    epoch_filter_keep_ratio,
                    epoch_aux_success_ratio,

                    epoch_syn_sample_count,
                    epoch_syn_count_q10,
                    epoch_syn_count_q50,
                    epoch_syn_count_q90,
                    epoch_syn_count_max,

                    epoch_margin_gap_mean,
                    epoch_margin_gap_q10,
                    epoch_margin_gap_q25,
                    epoch_margin_gap_q50,
                    epoch_margin_gap_q75,
                    epoch_margin_gap_q90,
                    epoch_margin_gap_positive_ratio,
                    epoch_margin_gap_negative_ratio,

                    epoch_penalty_positive_ratio,
                    epoch_penalty_mean,
                    epoch_penalty_q50,
                    epoch_penalty_q90,
                    epoch_penalty_max,

                    epoch_syn_energy_mean,
                    epoch_syn_energy_q10,
                    epoch_syn_energy_q25,
                    epoch_syn_energy_q50,
                    epoch_syn_energy_q75,
                    epoch_syn_energy_q90,

                    epoch_syn_outside_energy_ratio,
                    epoch_syn_inside_energy_ratio,
                    epoch_syn_boundary_violation_ratio,

                    epoch_syn_nearest_center_dist_mean,
                    epoch_syn_nearest_center_dist_q10,
                    epoch_syn_nearest_center_dist_q50,
                    epoch_syn_nearest_center_dist_q90,

                    epoch_id_target_center_dist_mean,
                    epoch_id_target_center_dist_q10,
                    epoch_id_target_center_dist_q50,
                    epoch_id_target_center_dist_q90,

                    epoch_syn_farther_than_epoch_id_q50_ratio,
                    epoch_syn_farther_than_epoch_id_q75_ratio,
                    epoch_syn_farther_than_batch_id_q50_ratio,
                    epoch_syn_farther_than_batch_id_q75_ratio,
                ])


        # statistics of time consumption and loss
        proportion = {
            k: '{:02d}%'.format(int(round(v * 100 / sum(timer.values()))))
            for k, v in timer.items()
        }
        self.print_log(
            '\tMean training loss: {:.4f}.  Mean training acc: {:.2f}%.'.format(np.mean(loss_value), np.mean(acc_value)*100))
        self.print_log('\tLearning Rate: {:.4f}'.format(self.lr))
        self.print_log('\tTime consumption: [Data]{dataloader}, [Network]{model}'.format(**proportion))

        if save_model:
            state_dict = self.model.state_dict()
            weights = OrderedDict([[k.split('module.')[-1], v.cpu()] for k, v in state_dict.items()])

            torch.save(weights, self.arg.model_saved_name + '-' + str(epoch+1) + '-' + str(int(self.global_step)) + '.pt')

    def eval(self, epoch, save_score=True, loader_name=['test'], wrong_file=None, result_file=None):
        if wrong_file is not None:
            f_w = open(wrong_file, 'w')
        if result_file is not None:
            f_r = open(result_file, 'w')
        self.model.eval()
        self.print_log('Eval epoch: {}'.format(epoch + 1))
        for ln in loader_name:
            loss_value = []
            score_frag = []

            process = tqdm(self.data_loader[ln])
            for batch_idx, (data, label, index) in enumerate(process):
   
                with torch.no_grad():
                    data = data.float().cuda(self.output_device)
                    label = label.long().cuda(self.output_device)
                    
                    
                    
                    output, feat = self.model(data)
                    
                
                    if self.arg.loss_type in ['Energy', 'CE']:
                        loss = self.loss(output, label)
                    else:
                        loss = self.loss(output, label, feat)
                    


                    score_frag.append(output.data.cpu().numpy())  # 用output计算score，score计算acc，所以要在score前修改output
                    loss_value.append(loss.data.item())

                    _, predict_label = torch.max(output.data, 1)
         

                if wrong_file is not None or result_file is not None:
                    predict = list(predict_label.cpu().numpy())
                    true = list(label.data.cpu().numpy())
                    for i, x in enumerate(predict):
                        if result_file is not None:
                            f_r.write(str(x) + ',' + str(true[i]) + '\n')
                        if x != true[i] and wrong_file is not None:
                            f_w.write(str(index[i]) + ',' + str(x) + ',' + str(true[i]) + '\n')
            score = np.concatenate(score_frag)
            loss = np.mean(loss_value)

            if 'ucla' in self.arg.feeder:
                self.data_loader[ln].dataset.sample_name = np.arange(len(score))

            accuracy = self.data_loader[ln].dataset.top_k(score, 1)
            if accuracy > self.best_acc:
                self.best_acc = accuracy
                self.best_acc_epoch = epoch + 1

            print(
                'Accuracy: ',
                accuracy,
                ' model: ',
                self.arg.model_saved_name
            )

            if self.arg.phase == 'train':
                self.val_writer.add_scalar(
                    'loss',
                    loss,
                    self.global_step
                )
                self.val_writer.add_scalar(
                    'acc',
                    accuracy,
                    self.global_step
                )

            score_dict = dict(
                zip(
                    self.data_loader[ln].dataset.sample_name,
                    score
                )
            )

            self.print_log(
                '\tMean {} loss of {} batches: {}.'.format(
                    ln,
                    len(self.data_loader[ln]),
                    np.mean(loss_value)
                )
            )

            for k in self.arg.show_topk:
                self.print_log(
                    '\tTop{}: {:.2f}%'.format(
                        k,
                        100 * self.data_loader[ln].dataset.top_k(score, k)
                    )
                )

            model_ = (
                self.model.module
                if isinstance(self.model, torch.nn.DataParallel)
                else self.model
            )
            cur_num_class = model_.num_class

            metric = self.data_loader[ln].dataset.get_measures(
                score,
                score,
                cur_num_class,
                self.arg.dist_type
            )

            acc = metric['seen-acc']
            auroc = metric['unseen-AUROC']
            fpr95 = metric['unseen-fpr95']
            error = metric['Error']

            self.print_log('\tACC: {:.4f}'.format(acc))
            self.print_log('\tAUROC: {:.4f}'.format(auroc))
            self.print_log('\tFPR95: {:.4f}'.format(fpr95))
            self.print_log('\tError: {:.4f}'.format(error))

            if save_score:
                with open(
                    '{}/epoch{}_{}_score.pkl'.format(
                        self.arg.work_dir,
                        epoch + 1,
                        ln
                    ),
                    'wb'
                ) as f:
                    pickle.dump(score_dict, f)
    
    
   

    def export_feats_for_dynamic(self, split='train', out_dir=None):
        """
        split: 'train' or 'test'
        - Export: {split}_feat.mmap, {split}_logit.mmap, {split}_label.mmap
        - For the test split, also export seen/OOD subsets using the dataset unknown label.
        """
   
        self.model.eval()
        if out_dir is None:
            out_dir = os.path.join(self.arg.work_dir, "dynamic_export")
        os.makedirs(out_dir, exist_ok=True)

        # ====== 1) 构造“导出专用 loader”（全量） ======
        FeederCls = import_class(self.arg.feeder)

        if split == 'train':
            feeder_args = dict(self.arg.train_feeder_args)
        elif split == 'test':
            feeder_args = dict(self.arg.test_feeder_args)
        else:
            raise ValueError("split must be 'train' or 'test'")

        # 强制全量
        feeder_args['debug'] = False

        export_loader = torch.utils.data.DataLoader(
            dataset=FeederCls(**feeder_args),
            batch_size=self.arg.test_batch_size if hasattr(self.arg, "test_batch_size") else self.arg.batch_size,
            shuffle=False,
            num_workers=self.arg.num_worker,
            drop_last=False,
            worker_init_fn=init_seed
        )

        N = len(export_loader.dataset)

        # ====== 2) 维度 ======
        model_ = self.model.module if isinstance(self.model, torch.nn.DataParallel) else self.model
        feat_dim = model_.fc.in_features
        cls_dim  = model_.num_class

        feat_mm  = np.memmap(os.path.join(out_dir, f"{split}_feat.mmap"),
                            dtype="float32", mode="w+", shape=(N, feat_dim))
        logit_mm = np.memmap(os.path.join(out_dir, f"{split}_logit.mmap"),
                            dtype="float32", mode="w+", shape=(N, cls_dim))
        label_mm = np.memmap(os.path.join(out_dir, f"{split}_label.mmap"),
                            dtype="int64", mode="w+", shape=(N,))   # 改成 int64

        cursor = 0
        with torch.no_grad():
            for data, label, _ in tqdm(export_loader, desc=f"Export {split}"):
                bs = data.shape[0]
                data = data.float().cuda(self.output_device, non_blocking=True)
                label = label.long().cuda(self.output_device, non_blocking=True)

                out, feat = self.model(data)  # out:(B,C) feat:(B,256)
                if isinstance(feat, (list, tuple)):
                    feat = feat[-1]
                if feat.dim() > 2:
                    feat = feat.mean(dim=1)

                feat_mm[cursor:cursor+bs]  = feat.detach().cpu().numpy().astype(np.float32)
                logit_mm[cursor:cursor+bs] = out.detach().cpu().numpy().astype(np.float32)
                label_mm[cursor:cursor+bs] = label.detach().cpu().numpy().astype(np.int64)
                cursor += bs

        feat_mm.flush(); logit_mm.flush(); label_mm.flush()
        print(f"[OK] Saved {split}: N={N}, feat_dim={feat_dim} -> {out_dir}")

        # ====== 3) 对 test：额外 split seen / unseen ======
        if split == 'test':
            # Dataset-adaptive OOD split.
            # Prefer dataset.unknown_label when provided by the feeder;
            # otherwise infer the unknown label from the remapped label space.
            y = np.asarray(label_mm)
            try:
                dataset_unknown = getattr(self.data_loader['test'].dataset, 'unknown_label', None)
            except Exception:
                dataset_unknown = None

            if dataset_unknown is None:
                unseen_id = int(np.max(y))
                unknown_source = "max_label"
            else:
                unseen_id = int(dataset_unknown)
                unknown_source = "dataset.unknown_label"

            ood_idx  = np.where(y == unseen_id)[0]
            seen_idx = np.where(y != unseen_id)[0]

            ood_mm = np.memmap(os.path.join(out_dir, "ood_unseen_feat.mmap"),
                            dtype="float32", mode="w+", shape=(len(ood_idx), feat_dim))
            seen_mm = np.memmap(os.path.join(out_dir, "seen_test_feat.mmap"),
                                dtype="float32", mode="w+", shape=(len(seen_idx), feat_dim))

            ood_lab_mm = np.memmap(os.path.join(out_dir, "ood_unseen_label.mmap"),
                                dtype="int64", mode="w+", shape=(len(ood_idx),))
            seen_lab_mm = np.memmap(os.path.join(out_dir, "seen_test_label.mmap"),
                                dtype="int64", mode="w+", shape=(len(seen_idx),))

            ood_mm[:]  = feat_mm[ood_idx]
            seen_mm[:] = feat_mm[seen_idx]
            ood_lab_mm[:] = y[ood_idx]
            seen_lab_mm[:] = y[seen_idx]

            ood_mm.flush(); seen_mm.flush()
            ood_lab_mm.flush(); seen_lab_mm.flush()

            print(f"[OK] Split by unknown_label=={unseen_id} ({unknown_source}): ood={len(ood_idx)}, seen={len(seen_idx)}")

         

    def start(self):
        if self.arg.phase == 'train':
            self.print_log('Parameters:\n{}\n'.format(str(vars(self.arg))))
            self.global_step = self.arg.start_epoch * len(self.data_loader['train'])
            def count_parameters(model):
                return sum(p.numel() for p in model.parameters() if p.requires_grad)
            self.print_log(f'# Parameters: {count_parameters(self.model)}')
            for epoch in range(self.arg.start_epoch, self.arg.num_epoch):
                save_model = (((epoch + 1) % self.arg.save_interval == 0) or (
                        epoch + 1 == self.arg.num_epoch)) and (epoch+1) > self.arg.save_epoch
                self.train(epoch, save_model=save_model)
                # self.eval(epoch, save_score=True, loader_name=['test'])

            # test the best model
            best_candidates = sorted(glob.glob(os.path.join(self.arg.work_dir, 'runs-' + str(self.best_acc_epoch) + '-*.pt')))
            if len(best_candidates) > 0:
                weights_path = best_candidates[0]
            else:
                all_candidates = sorted(
                    glob.glob(os.path.join(self.arg.work_dir, 'runs-*.pt')),
                    key=lambda p: int(os.path.basename(p).split('-')[1]) if len(os.path.basename(p).split('-')) >= 3 else -1
                )
                if len(all_candidates) == 0:
                    raise RuntimeError('No checkpoint found in work_dir: {}'.format(self.arg.work_dir))
                weights_path = all_candidates[-1]
                self.print_log('[WARN] best checkpoint for epoch {} not found; fallback to {}'.format(self.best_acc_epoch, weights_path))
            weights = torch.load(weights_path)
            if type(self.arg.device) is list:
                if len(self.arg.device) > 1:
                    weights = OrderedDict([['module.'+k, v.cuda(self.output_device)] for k, v in weights.items()])
            self.model.load_state_dict(weights)

            wf = weights_path.replace('.pt', '_wrong.txt')
            rf = weights_path.replace('.pt', '_right.txt')
            self.arg.print_log = False
            self.eval(epoch=0, save_score=True, loader_name=['test'], wrong_file=wf, result_file=rf)
            self.arg.print_log = True


            num_params = sum(p.numel() for p in self.model.parameters() if p.requires_grad)
            self.print_log(f'Best accuracy: {self.best_acc}')
            self.print_log(f'Epoch number: {self.best_acc_epoch}')
            self.print_log(f'Model name: {self.arg.work_dir}')
            self.print_log(f'Model total number of params: {num_params}')
            self.print_log(f'Weight decay: {self.arg.weight_decay}')
            self.print_log(f'Base LR: {self.arg.base_lr}')
            self.print_log(f'Batch Size: {self.arg.batch_size}')
            self.print_log(f'Test Batch Size: {self.arg.test_batch_size}')
            self.print_log(f'seed: {self.arg.seed}')

        elif self.arg.phase == 'test':
            if self.arg.weights is None:
                raise ValueError('Please appoint --weights.')

            wf = self.arg.weights.replace('.pt', '_wrong.txt')
            rf = self.arg.weights.replace('.pt', '_right.txt')

            self.arg.print_log = False
            self.print_log('Model:   {}.'.format(self.arg.model))
            self.print_log('Weights: {}.'.format(self.arg.weights))
            self.eval(epoch=0, save_score=self.arg.save_score, loader_name=['test'], wrong_file=wf, result_file=rf)
            # self.export_full_train_feats(out_dir=os.path.join(self.arg.work_dir, "dynamic_export"), tag="id_train")

            # === 导出给 Dynamic 用的特征（全量 train + test）===
            out_dir = os.path.join(self.arg.work_dir, "dynamic_export")
            self.export_feats_for_dynamic(
                split='train',
                out_dir=out_dir
            )
            self.export_feats_for_dynamic(
                split='test',
                out_dir=out_dir
            )
            self.print_log('Done.\n')

if __name__ == '__main__':
    parser = get_parser()

    # load arg form config file
    p = parser.parse_args()
    if p.config is not None:
        with open(p.config, 'r') as f:
            default_arg = yaml.load(f, Loader=yaml.FullLoader)
        key = vars(p).keys()
        for k in default_arg.keys():
            if k not in key:
                print('WRONG ARG: {}'.format(k))
                assert (k in key)
        parser.set_defaults(**default_arg)

    arg = parser.parse_args()
    init_seed(arg.seed)
    processor = Processor(arg)
    
   
    

    processor.start()
