import pickle
from pathlib import Path

import numpy as np
from numpy import inf
from torch.utils.data import Dataset

from feeders import tools


class Feeder(Dataset):
    """
    ANUBIS open-set feeder.

    It does not materialize a new large npz file.
    It reads the official ANUBIS npy tensor by mmap:
        data: (N, C, T, V, M) = (N, 3, 300, 32, 2)

    It uses a pre-audited split/remap npz:
        train_seen_idx / y_train_seen_new
        val_seen_idx / y_val_seen_new
        val_ood_idx / y_val_ood_new
        val_mix_idx / y_val_mix_new

    Supported mode:
        train_seen
        val_seen
        val_ood
        val_mix
    """

    def __init__(
        self,
        data_path,
        label_path=None,
        split_npz=None,
        mode="train_seen",
        random_choose=False,
        random_shift=False,
        random_move=False,
        window_size=-1,
        normalization=False,
        debug=False,
        use_mmap=True,
        **kwargs,
    ):
        self.data_path = data_path
        self.label_path = label_path
        self.split_npz = split_npz
        self.mode = mode

        self.random_choose = random_choose
        self.random_shift = random_shift
        self.random_move = random_move
        self.window_size = window_size
        self.normalization = normalization
        self.debug = debug
        self.use_mmap = use_mmap
        self.kwargs = kwargs

        self.load_data()

        if self.normalization:
            self.get_mean_map()

    def load_data(self):
        if self.split_npz is None:
            raise ValueError("split_npz must be provided for ANUBIS open-set feeder.")

        self.data = np.load(self.data_path, mmap_mode="r" if self.use_mmap else None)
        pack = np.load(self.split_npz, allow_pickle=True)

        if self.mode == "train_seen":
            self.indices = pack["train_seen_idx"].astype(np.int64)
            self.label = pack["y_train_seen_new"].astype(np.int64)
        elif self.mode == "val_seen":
            self.indices = pack["val_seen_idx"].astype(np.int64)
            self.label = pack["y_val_seen_new"].astype(np.int64)
        elif self.mode == "val_ood":
            self.indices = pack["val_ood_idx"].astype(np.int64)
            self.label = pack["y_val_ood_new"].astype(np.int64)
        elif self.mode == "val_mix":
            self.indices = pack["val_mix_idx"].astype(np.int64)
            self.label = pack["y_val_mix_new"].astype(np.int64)
        else:
            raise ValueError(f"Unsupported mode: {self.mode}")

        self.unknown_label = int(pack["unknown_label"][0])
        self.num_class = int(pack["num_class"][0])

        if len(self.indices) != len(self.label):
            raise ValueError(f"indices/label length mismatch: {len(self.indices)} vs {len(self.label)}")

        if len(self.indices) == 0:
            raise ValueError("Empty split indices.")

        if self.indices.min() < 0 or self.indices.max() >= len(self.data):
            raise ValueError(
                f"Index out of range: min={self.indices.min()}, max={self.indices.max()}, data_len={len(self.data)}"
            )

        if self.debug:
            self.indices = self.indices[:100]
            self.label = self.label[:100]

        # test_wp.py expects dataset.sample_name when save_score=True.
        # ANUBIS label pkl does not provide per-sample names for the remapped split,
        # so we create deterministic names from split mode and original raw index.
        self.sample_name = [
            f"{self.mode}_{i:06d}_raw{int(raw_idx):06d}"
            for i, raw_idx in enumerate(self.indices)
        ]

        print(f"[ANUBIS Feeder] data_path={self.data_path}")
        print(f"[ANUBIS Feeder] data_shape={self.data.shape}, dtype={self.data.dtype}")
        print(f"[ANUBIS Feeder] split_npz={self.split_npz}")
        print(f"[ANUBIS Feeder] mode={self.mode}")
        print(f"[ANUBIS Feeder] len={len(self.label)}")
        print(f"[ANUBIS Feeder] label_min={self.label.min()}, label_max={self.label.max()}, unique={len(set(self.label.tolist()))}")
        print(f"[ANUBIS Feeder] unknown_label={self.unknown_label}, num_class={self.num_class}")

    def get_mean_map(self):
        # For memory safety, normalization is not recommended before training-time benchmarking.
        # This follows the official ANUBIS config where normalization=False.
        data = self.data[self.indices]
        N, C, T, V, M = data.shape
        self.mean_map = data.mean(axis=2, keepdims=True).mean(axis=4, keepdims=True).mean(axis=0)
        self.std_map = data.transpose((0, 2, 4, 1, 3)).reshape((N * T * M, C * V)).std(axis=0).reshape((C, 1, V, 1))

    def __len__(self):
        return len(self.label)

    def __getitem__(self, index):
        raw_idx = int(self.indices[index])
        data_numpy = np.asarray(self.data[raw_idx]).copy()
        label = int(self.label[index])

        if self.normalization:
            data_numpy = (data_numpy - self.mean_map) / self.std_map
        if self.random_shift:
            data_numpy = tools.random_shift(data_numpy)

        # Deterministic temporal adaptation for ANUBIS.
        # NTU experiments use window_size=64. For ANUBIS, the official tensor has T=300.
        # If random_choose=False and T > window_size, use a center crop instead of only padding.
        if self.random_choose:
            data_numpy = tools.random_choose(data_numpy, self.window_size)
        elif self.window_size > 0:
            C, T, V, M = data_numpy.shape
            if T > self.window_size:
                begin = (T - self.window_size) // 2
                data_numpy = data_numpy[:, begin:begin + self.window_size, :, :]
            else:
                data_numpy = tools.auto_pading(data_numpy, self.window_size)

        if self.random_move:
            data_numpy = tools.random_move(data_numpy)

        data_numpy = np.nan_to_num(data_numpy)
        data_numpy[data_numpy == -inf] = 0

        return data_numpy, label, index

    def get_measures(self, score, score_ood=None, num_class=None, dist_type="Energy"):
        """
        Compute open-set metrics on the remapped ANUBIS mixed test set.

        score: logits with shape (N, num_class).
        labels: 0..91 are seen classes, unknown_label=92 is OOD.
        Seen-score uses logsumexp over seen-class logits only.
        Larger score means more likely to be seen.
        """
        import numpy as np
        try:
            from sklearn.metrics import roc_auc_score
        except Exception as e:
            raise RuntimeError("sklearn is required for AUROC in get_measures") from e

        logits = np.asarray(score, dtype=np.float64)
        labels = np.asarray(self.label, dtype=np.int64)

        unknown_label = int(self.unknown_label)
        num_seen = unknown_label

        seen_mask = labels != unknown_label
        ood_mask = labels == unknown_label

        if seen_mask.sum() == 0 or ood_mask.sum() == 0:
            raise ValueError(
                f"Need both seen and OOD samples, got seen={seen_mask.sum()}, ood={ood_mask.sum()}"
            )

        logits_seen = logits[:, :num_seen]

        # numerically stable logsumexp over seen logits
        m = logits_seen.max(axis=1, keepdims=True)
        seen_score = (m[:, 0] + np.log(np.exp(logits_seen - m).sum(axis=1)))

        y_binary = seen_mask.astype(np.int64)  # seen=1, ood=0
        auroc = roc_auc_score(y_binary, seen_score) * 100.0

        order = np.argsort(-seen_score)
        sorted_seen = seen_mask[order].astype(np.float64)
        sorted_ood = ood_mask[order].astype(np.float64)

        tpr = np.cumsum(sorted_seen) / max(float(seen_mask.sum()), 1.0)
        fpr = np.cumsum(sorted_ood) / max(float(ood_mask.sum()), 1.0)

        idx95 = int(np.abs(tpr - 0.95).argmin())
        tpr95 = float(tpr[idx95])
        fpr95 = float(fpr[idx95]) * 100.0
        error = (0.5 * (1.0 - tpr95) + 0.5 * float(fpr[idx95])) * 100.0
        threshold = float(seen_score[order[idx95]])

        seen_logits = logits[seen_mask, :num_seen]
        seen_labels = labels[seen_mask]
        seen_scores_only = seen_score[seen_mask]

        seen_pred = np.full_like(seen_labels, unknown_label)
        accept = seen_scores_only >= threshold
        pred_cls = np.argmax(seen_logits, axis=1)
        seen_pred[accept] = pred_cls[accept]
        seen_acc = (seen_pred == seen_labels).mean() * 100.0

        return {
            "seen-acc": float(seen_acc),
            "unseen-AUROC": float(auroc),
            "unseen-fpr95": float(fpr95),
            "Error": float(error),
            "threshold": float(threshold),
            "TPR@selected": float(tpr95 * 100.0),
        }

    def top_k(self, score, top_k):
        rank = score.argsort()
        hit_top_k = [int(l) in rank[i, -top_k:] for i, l in enumerate(self.label)]
        return sum(hit_top_k) * 1.0 / len(hit_top_k)
