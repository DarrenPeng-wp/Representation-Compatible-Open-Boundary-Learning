
import numpy as np
import pickle
from pathlib import Path

from feeders import tools


class Feeder:
    """
    BABEL60 open-set feeder.

    Data:
      N, C, T, V, M = N, 3, 150, 25, 1
      dtype may be float64 in the official preprocessed release.
      __getitem__ casts each sample to float32.

    Split:
      train_seen: train split restricted to seen classes
      val_mix:    val split with seen classes remapped to 0..49 and unseen classes mapped to unknown_label=50

    Label pkl:
      FIELD0 = obj[1][0] is the action class label.
    """

    def __init__(
        self,
        data_path,
        split_npz,
        mode="train_seen",
        debug=False,
        use_mmap=True,
        random_choose=False,
        random_shift=False,
        random_move=False,
        window_size=-1,
        normalization=False,
        **kwargs,
    ):
        self.data_path = str(data_path)
        self.split_npz = str(split_npz)
        self.mode = mode
        self.debug = debug
        self.use_mmap = use_mmap
        self.random_choose = random_choose
        self.random_shift = random_shift
        self.random_move = random_move
        self.window_size = int(window_size)
        self.normalization = normalization

        self.data = np.load(self.data_path, mmap_mode="r" if self.use_mmap else None)
        split = np.load(self.split_npz, allow_pickle=False)

        self.seen_classes = split["seen_classes"].astype(np.int64)
        self.unseen_classes = split["unseen_classes"].astype(np.int64)
        self.unknown_label = int(split["unknown_label"][0])
        self.num_class = int(split["num_class"][0])

        if self.mode == "train_seen":
            self.indices = split["train_seen_idx"].astype(np.int64)
            self.label = split["y_train_seen_new"].astype(np.int64)
        elif self.mode == "val_seen":
            self.indices = split["val_seen_idx"].astype(np.int64)
            self.label = split["y_val_seen_new"].astype(np.int64)
        elif self.mode == "val_ood":
            self.indices = split["val_ood_idx"].astype(np.int64)
            self.label = split["y_val_ood_new"].astype(np.int64)
        elif self.mode == "val_mix":
            self.indices = split["val_mix_idx"].astype(np.int64)
            self.label = split["y_val_mix_new"].astype(np.int64)
        else:
            raise ValueError(f"Unsupported mode: {self.mode}")

        if self.debug:
            self.indices = self.indices[:100]
            self.label = self.label[:100]

        assert len(self.indices) == len(self.label), (len(self.indices), len(self.label))

        self.sample_name = [
            f"{self.mode}_{i:06d}_raw{int(raw_idx):06d}"
            for i, raw_idx in enumerate(self.indices.tolist())
        ]

        print(f"[BABEL60 Feeder] data_path={self.data_path}")
        print(f"[BABEL60 Feeder] data_shape={self.data.shape}, dtype={self.data.dtype}")
        print(f"[BABEL60 Feeder] split_npz={self.split_npz}")
        print(f"[BABEL60 Feeder] mode={self.mode}")
        print(f"[BABEL60 Feeder] len={len(self.label)}")
        print(f"[BABEL60 Feeder] label_min={int(self.label.min())}, label_max={int(self.label.max())}, unique={len(set(self.label.tolist()))}")
        print(f"[BABEL60 Feeder] unknown_label={self.unknown_label}, num_class={self.num_class}")

        if self.normalization:
            raise NotImplementedError("Normalization is intentionally disabled for BABEL60 smoke protocol.")

    def __len__(self):
        return len(self.label)

    def _temporal_adapt(self, data_numpy):
        # data_numpy: C,T,V,M
        if self.random_shift:
            data_numpy = tools.random_shift(data_numpy)

        if self.random_choose:
            data_numpy = tools.random_choose(data_numpy, self.window_size)
        elif self.window_size > 0:
            C, T, V, M = data_numpy.shape
            if T > self.window_size:
                start = (T - self.window_size) // 2
                data_numpy = data_numpy[:, start:start + self.window_size, :, :]
            else:
                data_numpy = tools.auto_pading(data_numpy, self.window_size)

        if self.random_move:
            data_numpy = tools.random_move(data_numpy)

        return data_numpy

    def __getitem__(self, index):
        raw_idx = int(self.indices[index])
        data_numpy = np.asarray(self.data[raw_idx], dtype=np.float32)
        data_numpy = self._temporal_adapt(data_numpy)

        # BABEL official skeleton release is single-person: C,T,V,M = 3,150,25,1.
        # ActionOOD method=ours uses an SE branch initialized with channel=2 over the
        # person dimension. To keep the global model unchanged and remain compatible
        # with the NTU-style pipeline, pad a zero-valued second person here.
        if data_numpy.shape[-1] == 1:
            zero_person = np.zeros_like(data_numpy)
            data_numpy = np.concatenate([data_numpy, zero_person], axis=-1)
        elif data_numpy.shape[-1] != 2:
            raise ValueError(f"Expected person dimension M=1 or M=2, got shape={data_numpy.shape}")

        label = int(self.label[index])
        return data_numpy, label, index

    def top_k(self, score, top_k):
        score = np.asarray(score)
        label = np.asarray(self.label, dtype=np.int64)
        rank = score.argsort()
        hit_top_k = [l in rank[i, -top_k:] for i, l in enumerate(label)]
        return float(np.mean(hit_top_k))

    @staticmethod
    def _logsumexp(x, axis=1):
        x = np.asarray(x, dtype=np.float64)
        m = np.max(x, axis=axis, keepdims=True)
        return (m + np.log(np.sum(np.exp(x - m), axis=axis, keepdims=True))).squeeze(axis)

    def get_measures(self, score, *args, **kwargs):
        """
        Return open-set metrics using knownness = logsumexp(seen logits).
        seen label: label != unknown_label
        OOD label:  label == unknown_label
        """
        logits = np.asarray(score)
        label = np.asarray(self.label, dtype=np.int64)

        if logits.ndim == 2:
            seen_logits = logits[:, :self.unknown_label]
            known_score = self._logsumexp(seen_logits, axis=1)
            pred = np.argmax(seen_logits, axis=1)
        else:
            known_score = logits.reshape(-1)
            pred = np.zeros_like(label)

        seen_mask = label != self.unknown_label
        ood_mask = label == self.unknown_label

        if seen_mask.sum() > 0 and logits.ndim == 2:
            seen_acc = float(np.mean(pred[seen_mask] == label[seen_mask]) * 100.0)
        else:
            seen_acc = 0.0

        # AUROC with seen as positive class.
        y_true = seen_mask.astype(np.int64)
        order_asc = np.argsort(known_score)
        ranks = np.empty_like(order_asc, dtype=np.float64)
        ranks[order_asc] = np.arange(len(known_score), dtype=np.float64) + 1.0

        n_pos = float(seen_mask.sum())
        n_neg = float(ood_mask.sum())
        if n_pos > 0 and n_neg > 0:
            sum_ranks_pos = float(ranks[seen_mask].sum())
            auroc = (sum_ranks_pos - n_pos * (n_pos + 1.0) / 2.0) / (n_pos * n_neg) * 100.0
        else:
            auroc = 0.0

        order = np.argsort(-known_score)
        sorted_seen = seen_mask[order].astype(np.float64)
        sorted_ood = ood_mask[order].astype(np.float64)

        tpr = np.cumsum(sorted_seen) / max(n_pos, 1.0)
        fpr = np.cumsum(sorted_ood) / max(n_neg, 1.0)

        idx95 = int(np.abs(tpr - 0.95).argmin())
        tpr95 = float(tpr[idx95])
        fpr95 = float(fpr[idx95]) * 100.0
        error = (0.5 * (1.0 - tpr95) + 0.5 * float(fpr[idx95])) * 100.0
        threshold = float(known_score[order[idx95]])

        return {
            "seen-acc": seen_acc,
            "unseen-AUROC": auroc,
            "unseen-fpr95": fpr95,
            "Error": error,
            "threshold": threshold,
            "TPR@selected": tpr95 * 100.0,
        }
