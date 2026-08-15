import argparse
import os

import numpy as np
from sklearn.metrics import roc_auc_score

EXPORT_DIR = None
OUT_DIR = None

UNSEEN_LABEL = 55
NORMALIZE_FEAT = True
NUM_SEEN_CLASSES = 55

LAMBDAS = [1.0]
GATE_FLOORS = [0.00]

TOPK_RIVALS = 3
CORE_TOPK = 64
CORE_KNN_K = 5
MIN_CLEAN_PER_CLASS = 32
CALIB_PER_CLASS = 128

ENERGY_Q_CENTER = 0.05
ENERGY_Q_HIGH = 0.25

RIVAL_Q_LOW = 0.25
RIVAL_Q_HIGH = 0.75

SUPPORT_Q_LOW = 0.25
SUPPORT_Q_HIGH = 0.75




# =========================
# 3. 基础工具
# =========================
def infer_num_samples(label_path: str) -> int:
    n_bytes = os.path.getsize(label_path)
    itemsize = np.dtype(np.int64).itemsize
    assert n_bytes % itemsize == 0, f"Bad label file size: {label_path}"
    return n_bytes // itemsize

def infer_dim_from_file(path: str, n: int, dtype: np.dtype) -> int:
    n_bytes = os.path.getsize(path)
    itemsize = np.dtype(dtype).itemsize
    total = n_bytes // itemsize
    assert total % n == 0, f"Cannot infer dim for {path} with N={n}"
    return total // n

def load_memmap(path: str, dtype: np.dtype, shape: tuple):
    return np.memmap(path, dtype=dtype, mode="r", shape=shape)

def l2_normalize(x: np.ndarray, eps: float = 1e-12) -> np.ndarray:
    norm = np.linalg.norm(x, axis=1, keepdims=True)
    return x / (norm + eps)

def logsumexp_np(x: np.ndarray, axis: int = 1) -> np.ndarray:
    m = np.max(x, axis=axis, keepdims=True)
    return (m + np.log(np.sum(np.exp(x - m), axis=axis, keepdims=True))).squeeze(axis)

def compute_threshold_from_seen(seen_scores: np.ndarray) -> float:
    # 尽量贴近你现有 feeder 的 5% seen 阈值逻辑
    s = np.sort(seen_scores.copy())
    idx = int(round(0.05 * len(s)))
    idx = min(max(idx, 0), len(s) - 1)
    return s[idx]

def compute_metrics_from_seen_ood(
    seen_scores: np.ndarray,
    ood_scores: np.ndarray,
    seen_logits: np.ndarray,
    seen_labels: np.ndarray,
    num_seen_classes: int = 55,
    unseen_label: int = 55
):
    # 保留 threshold，只用于 seen-acc 与诊断打印
    threshold = compute_threshold_from_seen(seen_scores)

    # ===== paper-style ROC construction，与 feeder_ntu.py 主指标口径一致 =====
    energy_in = np.sort(seen_scores.astype(np.float64).copy())
    energy_ood = np.sort(ood_scores.astype(np.float64).copy())
    all_scores = np.concatenate((energy_in, energy_ood))
    all_scores.sort()

    num_k = energy_in.shape[0]
    num_n = energy_ood.shape[0]

    tp = -np.ones([num_k + num_n + 1], dtype=np.int64)
    fp = -np.ones([num_k + num_n + 1], dtype=np.int64)
    tp[0], fp[0] = num_k, num_n
    k, n = 0, 0

    for l in range(num_k + num_n):
        if k == num_k:
            tp[l + 1:] = tp[l]
            fp[l + 1:] = np.arange(fp[l] - 1, -1, -1)
            break
        elif n == num_n:
            tp[l + 1:] = np.arange(tp[l] - 1, -1, -1)
            fp[l + 1:] = fp[l]
            break
        else:
            if energy_ood[n] < energy_in[k]:
                n += 1
                tp[l + 1] = tp[l]
                fp[l + 1] = fp[l] - 1
            else:
                k += 1
                tp[l + 1] = tp[l] - 1
                fp[l + 1] = fp[l]

    j = num_k + num_n - 1
    for l in range(num_k + num_n - 1):
        if all_scores[j] == all_scores[j - 1]:
            tp[j] = tp[j + 1]
            fp[j] = fp[j + 1]
        j -= 1

    tpr_curve = np.concatenate([[1.], tp / tp[0], [0.]])
    fpr_curve = np.concatenate([[1.], fp / fp[0], [0.]])

    auroc = -np.trapz(1.0 - fpr_curve, tpr_curve) * 100.0

    idx95 = np.abs(tpr_curve - 0.95).argmin()
    tpr95 = tpr_curve[idx95]
    fpr95 = fpr_curve[idx95] * 100.0

    error = (0.5 * (1.0 - tpr95) + 0.5 * fpr_curve[idx95]) * 100.0

    # ===== seen-acc 仍然保留 threshold 逻辑，仅作辅助诊断 =====
    seen_pred = np.full_like(seen_labels, unseen_label)
    seen_indices = seen_scores > threshold
    max_positions = np.argmax(seen_logits[:, :num_seen_classes], axis=1)
    seen_pred[seen_indices] = max_positions[seen_indices]
    seen_acc = (seen_pred == seen_labels).mean() * 100.0

    return {
        "threshold": threshold,
        "TPR@selected": tpr95 * 100.0,
        "AUROC": auroc,
        "FPR95": fpr95,
        "Error": error,
        "seen-acc": seen_acc
    }

def zscore(x: np.ndarray, eps: float = 1e-12) -> np.ndarray:
    mu = x.mean()
    std = x.std()
    return (x - mu) / (std + eps)

# =========================
# 4. 读取 mmap
# =========================
def load_all():
    files = {
        "train_feat": os.path.join(EXPORT_DIR, "train_feat.mmap"),
        "train_logit": os.path.join(EXPORT_DIR, "train_logit.mmap"),
        "train_label": os.path.join(EXPORT_DIR, "train_label.mmap"),
        "test_feat": os.path.join(EXPORT_DIR, "test_feat.mmap"),
        "test_logit": os.path.join(EXPORT_DIR, "test_logit.mmap"),
        "test_label": os.path.join(EXPORT_DIR, "test_label.mmap"),
    }

    n_train = infer_num_samples(files["train_label"])
    n_test = infer_num_samples(files["test_label"])

    feat_dim_train = infer_dim_from_file(files["train_feat"], n_train, np.float32)
    logit_dim_train = infer_dim_from_file(files["train_logit"], n_train, np.float32)
    feat_dim_test = infer_dim_from_file(files["test_feat"], n_test, np.float32)
    logit_dim_test = infer_dim_from_file(files["test_logit"], n_test, np.float32)

    train_feat = np.array(load_memmap(files["train_feat"], np.float32, (n_train, feat_dim_train)))
    train_logit = np.array(load_memmap(files["train_logit"], np.float32, (n_train, logit_dim_train)))
    train_label = np.array(load_memmap(files["train_label"], np.int64, (n_train,)))

    test_feat = np.array(load_memmap(files["test_feat"], np.float32, (n_test, feat_dim_test)))
    test_logit = np.array(load_memmap(files["test_logit"], np.float32, (n_test, logit_dim_test)))
    test_label = np.array(load_memmap(files["test_label"], np.int64, (n_test,)))

    return train_feat, train_logit, train_label, test_feat, test_logit, test_label

# =========================
# 5. 构建最简单 prototype
# =========================
def build_class_prototypes(train_feat: np.ndarray, train_label: np.ndarray, num_seen_classes: int):
    protos = []
    counts = []
    for c in range(num_seen_classes):
        idx = np.where(train_label == c)[0]
        assert len(idx) > 0, f"class {c} has no training samples"
        mu = train_feat[idx].mean(axis=0)
        protos.append(mu)
        counts.append(len(idx))
    protos = np.stack(protos, axis=0)   # [55, 256]
    counts = np.array(counts)
    return protos, counts

# =========================
# 6. 计算最近 prototype 距离
# =========================
def nearest_proto_distance(feat: np.ndarray, protos: np.ndarray):
    # feat: [N, D], protos: [C, D]
    # 返回每个样本到最近原型的平方距离
    x2 = np.sum(feat ** 2, axis=1, keepdims=True)          # [N,1]
    p2 = np.sum(protos ** 2, axis=1, keepdims=True).T      # [1,C]
    xp = feat @ protos.T                                   # [N,C]
    d2 = x2 + p2 - 2.0 * xp
    d2 = np.maximum(d2, 0.0)
    nearest_d2 = d2.min(axis=1)
    nearest_cls = d2.argmin(axis=1)
    return nearest_d2, nearest_cls



def predicted_class_distance(feat: np.ndarray, protos: np.ndarray, pred_cls: np.ndarray):
    """
    对每个样本，只计算它的预测类 prototype 距离：
        d_pred(x) = ||f(x) - mu_{argmax(logits)}||^2

    feat: [N, D]
    protos: [C, D]
    pred_cls: [N]
    """
    proto_of_pred = protos[pred_cls]                    # [N, D]
    d2 = np.sum((feat - proto_of_pred) ** 2, axis=1)   # [N]
    return d2

def select_calibration_indices_by_class(
    train_logit: np.ndarray,
    train_label: np.ndarray,
    num_seen_classes: int,
    per_class: int = 128,
    seed: int = 0
):
    """
    从训练集里，按类挑一批 calibration 样本。
    优先挑该类中“训练时自己也分对了”的样本；
    如果某类没有足够 clean 样本，就退回该类全部样本。

    作用：
      1) 用于 gate 的分位点标定
      2) 严格避免用 test 集去标定 gate
      3) 避免大类把 calibration 分布完全主导
    """
    rng = np.random.default_rng(seed)
    pred_train_cls = np.argmax(train_logit[:, :num_seen_classes], axis=1)

    picked = []
    for c in range(num_seen_classes):
        idx_clean = np.where((train_label == c) & (pred_train_cls == c))[0]
        if len(idx_clean) == 0:
            idx_clean = np.where(train_label == c)[0]

        if len(idx_clean) > per_class:
            idx_clean = rng.choice(idx_clean, size=per_class, replace=False)

        picked.append(np.sort(idx_clean))

    return np.concatenate(picked, axis=0)


def build_class_core_banks(
    train_feat: np.ndarray,
    train_logit: np.ndarray,
    train_label: np.ndarray,
    protos: np.ndarray,
    num_seen_classes: int,
    core_topk: int = 64,
    min_clean_per_class: int = 32
):
    """
    为每个类构建 core support bank。

    核心思想：
      我们不再构建失败的 BoundaryBank，
      而是为每个类构建“核心支持集”：
        - 优先使用训练时分对的该类样本
        - 偏好高 energy
        - 偏好低 PredClass distance
      取综合得分最高的一批，作为该类的 core bank
    """
    train_energy = logsumexp_np(train_logit, axis=1)
    pred_train_cls = np.argmax(train_logit[:, :num_seen_classes], axis=1)

    core_banks = {}
    core_counts = np.zeros(num_seen_classes, dtype=np.int64)
    fallback_flag = np.zeros(num_seen_classes, dtype=np.int64)

    for c in range(num_seen_classes):
        idx_all = np.where(train_label == c)[0]
        idx_clean = idx_all[pred_train_cls[idx_all] == c]

        if len(idx_clean) >= min_clean_per_class:
            idx_use = idx_clean
            fallback_flag[c] = 0
        else:
            idx_use = idx_all
            fallback_flag[c] = 1

        feat_c = train_feat[idx_use]
        energy_c = train_energy[idx_use]

        pred_c = np.full(len(idx_use), c, dtype=np.int64)
        d2_c = predicted_class_distance(feat_c, protos, pred_c)

        # 高 energy + 低 distance = 更核心的 ID 样本
        score_c = zscore(energy_c) - zscore(d2_c)

        order = np.argsort(score_c)[::-1]
        keep = min(core_topk, len(order))

        idx_keep = idx_use[order[:keep]]
        core_banks[c] = train_feat[idx_keep]
        core_counts[c] = keep

    return core_banks, core_counts, fallback_flag


def build_energy_boundary_stats(
    energy_clean: np.ndarray,
    q_center: float = 0.05,
    q_high: float = 0.25
):
    """
    用训练集 clean calibration 样本的 energy 分布，
    标定“energy 边界附近”的中心与宽度。

    center:
      取低 tail 的分位点，近似视作 energy 的边界中心。

    high:
      再取一个稍高的分位点，用来定义边界带宽。
    """
    center = np.quantile(energy_clean, q_center)
    high = np.quantile(energy_clean, q_high)
    width = max(high - center, 1e-6)
    return float(center), float(high), float(width)



def energy_boundary_gate(
    energy: np.ndarray,
    center: float,
    width: float,
    eps: float = 1e-12
):
    """
    Energy-Boundary Gate

    设计思想：
      - 靠近 energy 边界时，gate 大
      - 离边界太远时，gate 小

    这一步不是在判断 seen / ood，
    而是在判断：这个样本需不需要 feature correction。
    """
    gate = np.exp(-np.abs(energy - center) / (width + eps))
    return gate.astype(np.float32)


def compute_multirival_pressure(
    logits_seen: np.ndarray,
    topk_rivals: int = 3,
    eps: float = 1e-12
):
    """
    计算 multi-rival pressure，而不是粗糙的 top1-top2 gap。

    对每个样本：
      1) 取 seen logits 的 top1 类
      2) 再取 topK rivals
      3) 用 rivals 的 soft weighting 求一个“整体 rival 压力”
      4) pressure = top1_logit - weighted_rival_logit

    pressure 越小，说明：
      - top1 并没有明显压住 rival 集合
      - 局部竞争越激烈
      - 越需要 feature correction
    """
    order = np.argsort(logits_seen, axis=1)[:, ::-1]   # 从大到小
    top1_cls = order[:, 0]
    rival_cls = order[:, 1:1 + topk_rivals]

    rows = np.arange(logits_seen.shape[0])
    top1_logit = logits_seen[rows, top1_cls]                    # [N]
    rival_logits = logits_seen[rows[:, None], rival_cls]        # [N, K]

    # 用 rival 自身 logits 做 soft weighting
    m = np.max(rival_logits, axis=1, keepdims=True)
    rival_w = np.exp(rival_logits - m)
    rival_w = rival_w / (np.sum(rival_w, axis=1, keepdims=True) + eps)

    weighted_rival = np.sum(rival_w * rival_logits, axis=1)
    pressure = top1_logit - weighted_rival

    return (
        pressure.astype(np.float32),
        top1_cls.astype(np.int64),
        rival_cls.astype(np.int64),
        rival_w.astype(np.float32)
    )

def build_quantile_reference(
    x: np.ndarray,
    q_low: float = 0.25,
    q_high: float = 0.75
):
    """
    给任意一维 calibration 变量建立分位点参考。

    用途：
      - rival pressure 的 gate 标定
      - support margin 的 gate 标定

    返回：
      lo, hi
    """
    lo = np.quantile(x, q_low)
    hi = np.quantile(x, q_high)
    if hi <= lo:
        hi = lo + 1e-6
    return float(lo), float(hi)


def apply_reverse_quantile_gate(
    x: np.ndarray,
    lo: float,
    hi: float,
    eps: float = 1e-12
):
    


    """
    将 x 映射到 [0, 1] 区间，并且满足：
      x 越小 -> gate 越大

    适用于：
      - rival pressure 小 => gate 大
      - support margin 小 => gate 大
    """
    z = np.clip((x - lo) / (hi - lo + eps), 0.0, 1.0)
    gate = 1.0 - z
    return gate.astype(np.float32)

def build_pressure_sigmoid_stats(x: np.ndarray, eps: float = 1e-12):
    """
    用训练 calibration 集的 pressure 分布，构建平滑 rival gate 的中心和尺度。

    返回：
      q25, q50, q75, scale
    其中：
      q50 作为中心
      q75-q25 作为尺度（IQR）
    """
    q25 = np.quantile(x, 0.25)
    q50 = np.quantile(x, 0.50)
    q75 = np.quantile(x, 0.75)
    scale = max(q75 - q25, eps)
    return float(q25), float(q50), float(q75), float(scale)


def sigmoid_reverse_gate(
    x: np.ndarray,
    center: float,
    scale: float,
    eps: float = 1e-12
):
    """
    平滑版本的 reverse gate：
      x 越小 -> gate 越大
      x 越大 -> gate 越小
    """
    z = (x - center) / (scale + eps)
    gate = 1.0 / (1.0 + np.exp(z))
    return gate.astype(np.float32)

def knn_mean_d2_single(
    x: np.ndarray,
    bank: np.ndarray,
    k: int = 5
):
    """
    计算单个样本 x 到一个 bank 的局部 KNN 平均平方距离。

    返回：
      x 到该 bank 中最近 k 个点的平均 d2

    如果 bank 为空，则返回一个很大的距离。
    """
    if bank.shape[0] == 0:
        return 1e6

    d2 = np.sum((bank - x[None, :]) ** 2, axis=1)
    kk = min(k, len(d2))
    if kk == 0:
        return 1e6

    return float(np.partition(d2, kk - 1)[:kk].mean())


def compute_support_margin_batch(
    feat: np.ndarray,
    pred_cls: np.ndarray,
    rival_cls: np.ndarray,
    rival_w: np.ndarray,
    core_banks: dict,
    knn_k: int = 5,
    eps: float = 1e-12
):
    """
    批量计算 support margin。

    对每个测试样本：
      1) d_pred_core  = 到预测类 core bank 的局部 KNN 平均距离
      2) d_rival_core = 到 topK rival core banks 的加权局部 KNN 平均距离

    定义：
      support_margin = (d_rival_core - d_pred_core) / (d_rival_core + d_pred_core + eps)

    解释：
      - margin 越大：预测类核心支持越强
      - margin 越小：预测类核心支持越弱 / rival 核心支持也很近
    """
    N = feat.shape[0]
    d_pred_core = np.zeros(N, dtype=np.float32)
    d_rival_core = np.zeros(N, dtype=np.float32)
    support_margin = np.zeros(N, dtype=np.float32)

    for i in range(N):
        x = feat[i]
        c = int(pred_cls[i])

        dp = knn_mean_d2_single(x, core_banks[c], knn_k)
        dr = 0.0

        for j, r in enumerate(rival_cls[i]):
            dr += float(rival_w[i, j]) * knn_mean_d2_single(x, core_banks[int(r)], knn_k)

        d_pred_core[i] = dp
        d_rival_core[i] = dr
        support_margin[i] = (dr - dp) / (dr + dp + eps)

    return support_margin, d_pred_core, d_rival_core

# =========================
# 7. 主流程
# =========================
# =========================
# 7. 主流程
# =========================
def parse_args():
    parser = argparse.ArgumentParser(
        description="Run NTU60 class-conditional geometry evaluation."
    )
    parser.add_argument(
        "--export-dir",
        required=True,
        help="Directory containing train/test feature, logit, and label mmap files."
    )
    parser.add_argument(
        "--output-dir",
        required=True,
        help="Directory for Stage20 outputs."
    )
    return parser.parse_args()


def main(export_dir, output_dir):
    global EXPORT_DIR, OUT_DIR
    EXPORT_DIR = export_dir
    OUT_DIR = output_dir

    os.makedirs(OUT_DIR, exist_ok=True)

    train_feat, train_logit, train_label, test_feat, test_logit, test_label = load_all()
    print("Loaded arrays:")
    print("train_feat :", train_feat.shape)
    print("train_logit:", train_logit.shape)
    print("train_label:", train_label.shape)
    print("test_feat  :", test_feat.shape)
    print("test_logit :", test_logit.shape)
    print("test_label :", test_label.shape)

    # train 里只有 seen 类；test 里 label==55 为 unseen
    seen_mask = (test_label != UNSEEN_LABEL)
    ood_mask = (test_label == UNSEEN_LABEL)

    print(f"\n#seen_test = {seen_mask.sum()}, #ood_test = {ood_mask.sum()}")

    if NORMALIZE_FEAT:
        train_feat = l2_normalize(train_feat)
        test_feat = l2_normalize(test_feat)

    # ===== 1) 构建 prototype =====
    protos, counts = build_class_prototypes(train_feat, train_label, NUM_SEEN_CLASSES)
    if NORMALIZE_FEAT:
        protos = l2_normalize(protos)

    np.save(os.path.join(OUT_DIR, "class_prototypes.npy"), protos)
    np.save(os.path.join(OUT_DIR, "class_counts.npy"), counts)

    

    # ===== 1.2) train-only calibration subset =====
    calib_idx = select_calibration_indices_by_class(
        train_logit=train_logit,
        train_label=train_label,
        num_seen_classes=NUM_SEEN_CLASSES,
        per_class=CALIB_PER_CLASS,
        seed=0
    )

    np.save(os.path.join(OUT_DIR, "calibration_indices.npy"), calib_idx)

    # ===== 1.3) calibration: energy-boundary stats =====
    np.save(os.path.join(OUT_DIR, "calibration_indices.npy"), calib_idx)

    calib_feat = train_feat[calib_idx]
    calib_logit = train_logit[calib_idx]
    calib_label = train_label[calib_idx]

    # ===== 1.3) calibration: energy-boundary stats =====
    calib_energy = logsumexp_np(calib_logit, axis=1)

    energy_center, energy_high, energy_width = build_energy_boundary_stats(
        energy_clean=calib_energy,
        q_center=ENERGY_Q_CENTER,
        q_high=ENERGY_Q_HIGH
    )

    # ===== 1.4) calibration: multi-rival pressure =====
    calib_logits_seen = calib_logit[:, :NUM_SEEN_CLASSES]

    calib_pressure, calib_top1_cls, calib_rival_cls, calib_rival_w = compute_multirival_pressure(
        calib_logits_seen,
        topk_rivals=TOPK_RIVALS
    )

    pressure_q25, pressure_q50, pressure_q75, pressure_scale = build_pressure_sigmoid_stats(
        calib_pressure
    )

       


    # ===== 2) baseline: energy only =====
    energy = logsumexp_np(test_logit, axis=1)   # 分数越大越像 seen

    seen_energy = energy[seen_mask]
    ood_energy = energy[ood_mask]
    seen_logits = test_logit[seen_mask]
    seen_labels = test_label[seen_mask]

    metric_energy = compute_metrics_from_seen_ood(
        seen_scores=seen_energy,
        ood_scores=ood_energy,
        seen_logits=seen_logits,
        seen_labels=seen_labels,
        num_seen_classes=NUM_SEEN_CLASSES,
        unseen_label=UNSEEN_LABEL
    )
    # ===== 2.1) energy-boundary gate on test =====
    gate_energy = energy_boundary_gate(
        energy=energy,
        center=energy_center,
        width=energy_width
    )

    # ===== 3) predicted-class distance only =====
    pred_cls = np.argmax(test_logit[:, :NUM_SEEN_CLASSES], axis=1)
    d2_pred = predicted_class_distance(test_feat, protos, pred_cls)

    # 距离越小越像 seen，因此 seen-score 取负号
    seen_score_dist = -d2_pred

    metric_dist = compute_metrics_from_seen_ood(
        seen_scores=seen_score_dist[seen_mask],
        ood_scores=seen_score_dist[ood_mask],
        seen_logits=seen_logits,
        seen_labels=seen_labels,
        num_seen_classes=NUM_SEEN_CLASSES,
        unseen_label=UNSEEN_LABEL
    )

        # ===== 3.1) multi-rival pressure on test =====
    logits_seen_all = test_logit[:, :NUM_SEEN_CLASSES]

    pressure, top1_cls, rival_cls, rival_w = compute_multirival_pressure(
        logits_seen_all,
        topk_rivals=TOPK_RIVALS
    )

    gate_rival = sigmoid_reverse_gate(
        x=pressure,
        center=pressure_q50,
        scale=pressure_scale
    )




    # ===== 3.2) combined GE*GR gate =====
    combined_gate_base = gate_energy * gate_rival
    combined_gate_base = np.clip(combined_gate_base, 0.0, 1.0).astype(np.float32)




      # ===== 4) weighted hybrid prep =====
    z_energy = zscore(energy)
    z_dist = zscore(seen_score_dist)

   # ===== 5) 先保存基础分数 =====
    np.save(os.path.join(OUT_DIR, "test_energy.npy"), energy)
    np.save(os.path.join(OUT_DIR, "test_predclass_distance.npy"), d2_pred)
    np.save(os.path.join(OUT_DIR, "test_predicted_class.npy"), pred_cls)

    np.save(os.path.join(OUT_DIR, "test_pressure.npy"), pressure)
    np.save(os.path.join(OUT_DIR, "test_gate_energy.npy"), gate_energy)
    np.save(os.path.join(OUT_DIR, "test_gate_rival_soft.npy"), gate_rival)
    np.save(os.path.join(OUT_DIR, "test_combined_gate_base.npy"), combined_gate_base)

    # ===== 6) 打印与写总结 =====
    def fmt(m):
        return (
            f"AUROC={m['AUROC']:.4f}, "
            f"FPR95={m['FPR95']:.4f}, "
            f"Error={m['Error']:.4f}, "
            f"seen-acc={m['seen-acc']:.4f}, "
            f"threshold={m['threshold']:.6f}"
        )

    print("\n===== RESULTS =====")
    print("[Energy only ]", fmt(metric_energy))
    print("[PredClass Distance only]", fmt(metric_dist))


    summary_path = os.path.join(OUT_DIR, "stage20_predclass_softgegr_floor_sweep_summary.txt")
    with open(summary_path, "w") as f:
        f.write("NORMALIZE_FEAT = {}\n".format(NORMALIZE_FEAT))
        f.write("TOPK_RIVALS = {}\n".format(TOPK_RIVALS))
        f.write("GATE_FLOORS = {}\n".format(GATE_FLOORS))
        f.write("pressure_q25(actual) = {:.6f}\n".format(pressure_q25))
        f.write("pressure_q50(actual) = {:.6f}\n".format(pressure_q50))
        f.write("pressure_q75(actual) = {:.6f}\n".format(pressure_q75))
        f.write("pressure_scale(actual) = {:.6f}\n".format(pressure_scale))
        f.write("#seen_test = {}\n".format(seen_mask.sum()))
        f.write("#ood_test  = {}\n".format(ood_mask.sum()))
        f.write("\n[Energy only ] " + fmt(metric_energy) + "\n")
        f.write("[PredClass Distance only] " + fmt(metric_dist) + "\n")

        
        print("\n===== WEIGHTED SINGLE-CHECKPOINT HYBRID (PRED-CLASS SOFT-GE*GR FLOOR SWEEP)=====")

        for floor in GATE_FLOORS:
            combined_gate = floor + (1.0 - floor) * combined_gate_base
            combined_gate = np.clip(combined_gate, 0.0, 1.0).astype(np.float32)

            z_dist_gated_floor = combined_gate * z_dist

            metric_dist_gated_floor = compute_metrics_from_seen_ood(
                seen_scores=z_dist_gated_floor[seen_mask],
                ood_scores=z_dist_gated_floor[ood_mask],
                seen_logits=seen_logits,
                seen_labels=seen_labels,
                num_seen_classes=NUM_SEEN_CLASSES,
                unseen_label=UNSEEN_LABEL
            )

            np.save(os.path.join(OUT_DIR, f"test_combined_gate_floor_{floor:.2f}.npy"), combined_gate)
            np.save(os.path.join(OUT_DIR, f"test_softgegr_predclass_score_floor_{floor:.2f}.npy"), z_dist_gated_floor)

            print(f"\n[FLOOR={floor:.2f}] [Soft-GE*GR Base only] {fmt(metric_dist_gated_floor)}")
            f.write(f"\n[FLOOR={floor:.2f}] [Soft-GE*GR Base only] " + fmt(metric_dist_gated_floor) + "\n")

            for lam in LAMBDAS:
                hybrid_score = z_energy + lam * z_dist_gated_floor

                metric_hybrid = compute_metrics_from_seen_ood(
                    seen_scores=hybrid_score[seen_mask],
                    ood_scores=hybrid_score[ood_mask],
                    seen_logits=seen_logits,
                    seen_labels=seen_labels,
                    num_seen_classes=NUM_SEEN_CLASSES,
                    unseen_label=UNSEEN_LABEL
                )

                np.save(
                    os.path.join(OUT_DIR, f"test_hybrid_score_floor_{floor:.2f}_lambda_{lam:.2f}.npy"),
                    hybrid_score
                )

                print(f"[floor={floor:.2f}, lambda={lam:.2f}] {fmt(metric_hybrid)}")
                f.write(f"[floor={floor:.2f}, lambda={lam:.2f}] " + fmt(metric_hybrid) + "\n")

    print(f"\n[OK] saved summary to: {summary_path}")

if __name__ == "__main__":
    args = parse_args()
    main(
        export_dir=args.export_dir,
        output_dir=args.output_dir
    )
