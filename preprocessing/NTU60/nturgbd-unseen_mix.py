import argparse
from pathlib import Path

import numpy as np

def seenAndunseen(skel_x, label_onehot, label_id):
    unseen_indices = np.empty(0, dtype=np.int32)
    seen_indices = np.empty(0, dtype=np.int32)

    # 固定 OOD 类别（0-based）
    unseen_label = [22, 23, 33, 46, 56]
    print('unseen labels:', unseen_label)

    seen_label = [i for i in range(60) if i not in unseen_label]

    for idx in unseen_label:
        temp = np.where(label_id == idx)[0]
        unseen_indices = np.hstack((unseen_indices, temp))

    for idx in seen_label:
        temp = np.where(label_id == idx)[0]
        seen_indices = np.hstack((seen_indices, temp))

    return seen_indices, unseen_indices, unseen_label


def one_hot_vector(labels):
    num_skes = len(labels)
    labels_vector = np.zeros((num_skes, 56))  # 55 seen + 1 unseen
    for idx, l in enumerate(labels):
        labels_vector[idx, l] = 1
    return labels_vector


def split_seen_train_test(seen_x, seen_y, ratio=0.9, seed=1234):
    """
    将 seen 数据按 9:1 划分为 train / test
    """
    np.random.seed(seed)
    num = seen_x.shape[0]
    indices = np.random.permutation(num)

    split = int(num * ratio)
    train_idx = indices[:split]
    test_idx  = indices[split:]

    return (
        seen_x[train_idx], seen_y[train_idx],
        seen_x[test_idx],  seen_y[test_idx]
    )


def dataProcess(data_path):
    npz_data = np.load(data_path)

    skel_x = npz_data['x_test']      # (N, 300, 150)
    label_id = npz_data['label_id']  # (N,)

    seen_indices, unseen_indices, unseen_label_id = seenAndunseen(
        skel_x, None, label_id
    )

    # ---------- label 映射到 56 类 ----------
    label_id_new = label_id.copy()
    for i in range(len(label_id_new)):
        if label_id_new[i] in unseen_label_id:
            label_id_new[i] = 55  # unseen
        elif label_id_new[i] == 55:
            label_id_new[i] = 22
        elif label_id_new[i] == 57:
            label_id_new[i] = 23
        elif label_id_new[i] == 58:
            label_id_new[i] = 33
        elif label_id_new[i] == 59:
            label_id_new[i] = 46

    label_onehot_new = one_hot_vector(label_id_new)

    unseen_x = skel_x[unseen_indices]
    unseen_y = label_onehot_new[unseen_indices]

    seen_x = skel_x[seen_indices]
    seen_y = label_onehot_new[seen_indices]

    print('seen samples:', len(seen_x))
    print('unseen samples:', len(unseen_x))

    # ---------- 关键新增：seen → 9:1 ----------
    seen_x_train, seen_y_train, seen_x_test, seen_y_test = \
        split_seen_train_test(seen_x, seen_y, ratio=0.9)

    print('seen train:', seen_x_train.shape[0])
    print('seen test :', seen_x_test.shape[0])

    return (
        seen_x_train, seen_y_train,
        seen_x_test,  seen_y_test,
        unseen_x, unseen_y
    )


if __name__ == '__main__':
    parser = argparse.ArgumentParser(
        description='Build the NTU60 seen/unseen split.'
    )
    parser.add_argument(
        '--input',
        required=True,
        help='path to NTU60_all.npz'
    )
    parser.add_argument(
        '--output-dir',
        required=True,
        help='directory for the generated split files'
    )
    args = parser.parse_args()

    data_path = args.input
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    (
        seen_x_train, seen_y_train,
        seen_x_test, seen_y_test,
        unseen_x, unseen_y
    ) = dataProcess(data_path)
    # ---------- 保存 ----------
    np.savez(
        output_dir / 'NTU60_all_seen_56.npz',
        x_train=seen_x_train,
        y_train=seen_y_train,
        x_test=seen_x_test,
        y_test=seen_y_test
    )

    np.savez(
        output_dir / 'NTU60_all_unseen_56.npz',
        x_test=unseen_x,
        y_test=unseen_y
    )
