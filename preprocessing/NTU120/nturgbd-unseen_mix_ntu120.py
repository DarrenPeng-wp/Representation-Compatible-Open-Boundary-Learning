import argparse
from pathlib import Path

import numpy as np
# =========================
# NTU120 open-set setting
# =========================
TOTAL_CLASSES_OLD = 120

# 你当前选定的 10 个 OOD / unseen 类（0-based）

# NTU120 open-set class splits reported in the paper.
# All class indices are 0-based.

PAPER_UNSEEN_SPLITS = {
    1: [2, 8, 40, 41, 42, 49, 50, 51, 87, 89],
    2: [0, 40, 41, 42, 49, 50, 51, 60, 86, 87],
    3: [5, 32, 48, 54, 56, 62, 75, 102, 104, 110],
    4: [0, 10, 40, 41, 42, 49, 50, 51, 67, 87],
    5: [0, 2, 40, 41, 42, 49, 50, 51, 67, 86],
}

# Default split used by the released NTU120 checkpoint.
comb_idx = 1

if comb_idx not in PAPER_UNSEEN_SPLITS:
    raise ValueError(
        f"Invalid comb_idx: {comb_idx}. "
        f"Expected one of {sorted(PAPER_UNSEEN_SPLITS)}."
    )

UNSEEN_LABEL = PAPER_UNSEEN_SPLITS[comb_idx]


# The unknown class is fixed at index 110 in the 111-class open-set label space.
UNKNOWN_INDEX = 110

# 110 seen + 1 unknown = 111
NUM_CLASSES_NEW = TOTAL_CLASSES_OLD - len(UNSEEN_LABEL) + 1
assert NUM_CLASSES_NEW == 111


def seenAndunseen(label_id):
    unseen_indices = np.empty(0, dtype=np.int32)
    seen_indices = np.empty(0, dtype=np.int32)

    unseen_label = sorted(UNSEEN_LABEL)
    print('unseen labels (0-based):', unseen_label)
    print('unseen labels (1-based):', [x + 1 for x in unseen_label])

    seen_label = [i for i in range(TOTAL_CLASSES_OLD) if i not in unseen_label]

    for idx in unseen_label:
        temp = np.where(label_id == idx)[0]
        unseen_indices = np.hstack((unseen_indices, temp))

    for idx in seen_label:
        temp = np.where(label_id == idx)[0]
        seen_indices = np.hstack((seen_indices, temp))

    return seen_indices, unseen_indices, unseen_label


def build_old2new_mapping():
    """
    构造 old label -> new label 映射
    seen 类压缩到连续新标签空间
    unseen 类统一映射到 UNKNOWN_INDEX
    """
    unseen_set = set(UNSEEN_LABEL)
    seen_old_classes = [i for i in range(TOTAL_CLASSES_OLD) if i not in unseen_set]

    # 新标签空间里，除了 UNKNOWN_INDEX 之外，其余 110 个位置给 seen 类
    new_seen_indices = [i for i in range(NUM_CLASSES_NEW) if i != UNKNOWN_INDEX]

    assert len(seen_old_classes) == 110
    assert len(new_seen_indices) == 110

    old2new_seen = {old: new for old, new in zip(seen_old_classes, new_seen_indices)}
    return old2new_seen


def remap_labels(label_id, old2new_seen):
    """
    old label -> new label
    unseen -> UNKNOWN_INDEX
    seen -> old2new_seen[old]
    """
    unseen_set = set(UNSEEN_LABEL)
    label_id_new = np.empty_like(label_id, dtype=np.int64)

    for i, old_label in enumerate(label_id):
        old_label = int(old_label)
        if old_label in unseen_set:
            label_id_new[i] = UNKNOWN_INDEX
        else:
            label_id_new[i] = old2new_seen[old_label]

    return label_id_new


def one_hot_vector(labels, num_classes=NUM_CLASSES_NEW):
    num_skes = len(labels)
    labels_vector = np.zeros((num_skes, num_classes), dtype=np.int64)
    labels_vector[np.arange(num_skes), labels] = 1
    return labels_vector


def split_seen_train_test_stratified(seen_x, seen_y, seen_label_new, ratio=0.9, seed=2026):
    """
    将 seen 数据按类别分层划分为 train / test
    比你原来直接全局随机切更稳
    """
    rng = np.random.RandomState(seed)

    train_idx_all = []
    test_idx_all = []

    unique_labels = np.unique(seen_label_new)

    for c in unique_labels:
        idx = np.where(seen_label_new == c)[0]
        idx = idx.copy()
        rng.shuffle(idx)

        split = int(len(idx) * ratio)

        # 保证每个类至少留一点到 test
        if split >= len(idx):
            split = len(idx) - 1
        if split <= 0:
            split = 1

        train_idx = idx[:split]
        test_idx = idx[split:]

        train_idx_all.append(train_idx)
        test_idx_all.append(test_idx)

    train_idx_all = np.concatenate(train_idx_all)
    test_idx_all = np.concatenate(test_idx_all)

    # 固定输出顺序，便于复现
    train_idx_all.sort()
    test_idx_all.sort()

    return (
        seen_x[train_idx_all], seen_y[train_idx_all], seen_label_new[train_idx_all], train_idx_all,
        seen_x[test_idx_all], seen_y[test_idx_all], seen_label_new[test_idx_all], test_idx_all
    )

def split_seen_train_test_stratified_exact(
    seen_x,
    seen_y,
    seen_label_new,
    target_seen_test=10447,
    seed=2026
):
    rng = np.random.RandomState(seed)

    unique_labels = np.unique(seen_label_new)
    seen_counts = {c: int(np.sum(seen_label_new == c)) for c in unique_labels}
    seen_total = len(seen_label_new)

    # 理论 test 配额
    raw_quota = {
        c: seen_counts[c] * target_seen_test / seen_total
        for c in unique_labels
    }

    # 先 floor
    base_quota = {
        c: int(np.floor(raw_quota[c]))
        for c in unique_labels
    }

    # 剩余名额按小数部分最大优先补齐
    remain = target_seen_test - sum(base_quota.values())

    frac_sorted = sorted(
        unique_labels,
        key=lambda c: (raw_quota[c] - base_quota[c], -int(c)),
        reverse=True
    )

    final_quota = base_quota.copy()
    for c in frac_sorted[:remain]:
        final_quota[c] += 1

    assert sum(final_quota.values()) == target_seen_test

    train_idx_all = []
    test_idx_all = []

    for c in unique_labels:
        idx = np.where(seen_label_new == c)[0]
        idx = idx.copy()
        rng.shuffle(idx)

        n_test = final_quota[c]

        # 安全保护
        if n_test >= len(idx):
            n_test = len(idx) - 1
        if n_test < 1:
            n_test = 1

        idx_test = idx[:n_test]
        idx_train = idx[n_test:]

        test_idx_all.append(idx_test)
        train_idx_all.append(idx_train)

    train_idx_all = np.concatenate(train_idx_all)
    test_idx_all = np.concatenate(test_idx_all)

    train_idx_all.sort()
    test_idx_all.sort()

    return (
        seen_x[train_idx_all], seen_y[train_idx_all], seen_label_new[train_idx_all], train_idx_all,
        seen_x[test_idx_all], seen_y[test_idx_all], seen_label_new[test_idx_all], test_idx_all
    )

def dataProcess(data_path):
    npz_data = np.load(data_path, allow_pickle=True)

    # 这里沿用你原始 npz 的字段名
    skel_x = npz_data['x_test']                 # (N, 300, 150) or similar
    label_id_old = npz_data['label_id'].astype(np.int64)   # (N,)

    seen_indices, unseen_indices, unseen_label_id = seenAndunseen(label_id_old)

    # ---------- 自动构造映射 ----------
    old2new_seen = build_old2new_mapping()

    label_id_new = remap_labels(label_id_old, old2new_seen)
    label_onehot_new = one_hot_vector(label_id_new)

    # ---------- 拿出 unseen ----------
    unseen_x = skel_x[unseen_indices]
    unseen_y = label_onehot_new[unseen_indices]
    unseen_label_old = label_id_old[unseen_indices]
    unseen_label_new = label_id_new[unseen_indices]

    # ---------- 拿出 seen ----------
    seen_x = skel_x[seen_indices]
    seen_y = label_onehot_new[seen_indices]
    seen_label_old = label_id_old[seen_indices]
    seen_label_new = label_id_new[seen_indices]

    print('seen samples  :', len(seen_x))
    print('unseen samples:', len(unseen_x))

# ---------- class-stratified split with exactly 10,447 known evaluation samples ----------
    # (
    #     seen_x_train, seen_y_train, seen_label_new_train, train_local_idx,
    #     seen_x_test, seen_y_test, seen_label_new_test, test_local_idx
    # ) = split_seen_train_test_stratified(
    #     seen_x, seen_y, seen_label_new, ratio=0.9, seed=2026
    # )
    
    (
        seen_x_train, seen_y_train, seen_label_new_train, train_local_idx,
        seen_x_test, seen_y_test, seen_label_new_test, test_local_idx
    ) = split_seen_train_test_stratified_exact(
        seen_x,
        seen_y,
        seen_label_new,
        target_seen_test=10447,
        seed=2026
    )

    seen_label_old_train = seen_label_old[train_local_idx]
    seen_label_old_test = seen_label_old[test_local_idx]

    print('seen train:', seen_x_train.shape[0])
    print('seen test :', seen_x_test.shape[0])

    return (
        seen_x_train, seen_y_train, seen_label_old_train, seen_label_new_train,
        seen_x_test,  seen_y_test,  seen_label_old_test,  seen_label_new_test,
        unseen_x, unseen_y, unseen_label_old, unseen_label_new
    )


if __name__ == '__main__':
    parser = argparse.ArgumentParser(
        description='Build the NTU120 seen/unseen split.'
    )
    parser.add_argument(
        '--input',
        required=True,
        help='Path to NTU120_all.npz.'
    )
    parser.add_argument(
        '--output-dir',
        required=True,
        help='Directory for the generated split files.'
    )
    parser.add_argument(
        '--comb',
        type=int,
        choices=sorted(PAPER_UNSEEN_SPLITS),
        default=1,
        help='Paper split index. Default: 1.'
    )
    args = parser.parse_args()

    comb_idx = args.comb
    UNSEEN_LABEL = PAPER_UNSEEN_SPLITS[comb_idx]

    data_path = args.input
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    (
        seen_x_train, seen_y_train, seen_label_old_train, seen_label_new_train,
        seen_x_test, seen_y_test, seen_label_old_test, seen_label_new_test,
        unseen_x, unseen_y, unseen_label_old, unseen_label_new
    ) = dataProcess(data_path)

    # ---------- 保存 seen ----------
    seen_output = output_dir / f'NTU120_all_seen_111_comb_{comb_idx}.npz'

    np.savez(
        seen_output,
        x_train=seen_x_train,
        y_train=seen_y_train,
        label_id_old_train=seen_label_old_train.astype(np.int32),
        label_id_new_train=seen_label_new_train.astype(np.int32),

        x_test=seen_x_test,
        y_test=seen_y_test,
        label_id_old_test=seen_label_old_test.astype(np.int32),
        label_id_new_test=seen_label_new_test.astype(np.int32),
    )

    # ---------- 保存 unseen ----------
    unseen_output = output_dir / f'NTU120_all_unseen_111_comb_{comb_idx}.npz'

    np.savez(
        unseen_output,
        x_test=unseen_x,
        y_test=unseen_y,
        label_id_old=unseen_label_old.astype(np.int32),
        label_id_new=unseen_label_new.astype(np.int32),
    )

    print(f'\n[OK] Saved seen file   -> {seen_output}')
    print(f'[OK] Saved unseen file -> {unseen_output}')