import argparse
import json
from pathlib import Path
import re

import numpy as np
import yaml


def parse_args():
    parser = argparse.ArgumentParser(
        description="Build the five BABEL120 open-set splits reported in the paper."
    )
    parser.add_argument(
        "--base-npz",
        required=True,
        help="NPZ file providing the original BABEL120 train/validation labels."
    )
    parser.add_argument(
        "--base-config",
        required=True,
        help="Full formal BABEL120 training YAML used as the template."
    )
    parser.add_argument(
        "--train-data",
        required=True,
        help="Path to release/train_ntu_sk_120.npy."
    )
    parser.add_argument(
        "--val-data",
        required=True,
        help="Path to release/val_ntu_sk_120.npy."
    )
    parser.add_argument(
        "--output-root",
        required=True,
        help="Directory for generated splits, configs, and reports."
    )
    return parser.parse_args()


args = parse_args()

BASE_NPZ = Path(args.base_npz)
BASE_CONFIG = Path(args.base_config)
TRAIN_DATA = Path(args.train_data)
VAL_DATA = Path(args.val_data)
CB_ROOT = Path(args.output_root)

for input_path in (BASE_NPZ, BASE_CONFIG, TRAIN_DATA, VAL_DATA):
    if not input_path.exists():
        raise FileNotFoundError(input_path)

base_config = yaml.safe_load(BASE_CONFIG.read_text())

required_config_keys = {
    "phase",
    "loss_type",
    "energy_m_in",
    "energy_alpha",
    "seed",
    "synood_m_out",
    "synood_beta",
    "synood_bank_size",
    "synood_knn_k",
    "synood_boundary_topk",
    "synood_per_sample",
    "synood_sigma",
    "synood_mix_alpha",
    "synood_keep_ratio",
    "synood_warmup",
    "synood_norm_feat",
}

missing_config_keys = sorted(
    required_config_keys - set(base_config.keys())
)

if missing_config_keys:
    raise ValueError(
        "Base config is not a complete formal BABEL120 training config; "
        f"missing keys: {missing_config_keys}"
    )

if base_config["phase"] != "train":
    raise ValueError(
        f"Base config must use phase=train, got {base_config['phase']!r}"
    )

base = np.load(BASE_NPZ, allow_pickle=False)
y_train_old = base["y_train_old"].astype(np.int64)
y_val_old = base["y_val_old"].astype(np.int64)

NUM_ORIGINAL_CLASSES = 120
UNKNOWN_LABEL = 110
NUM_CLASS = 111


val_counts = np.bincount(y_val_old, minlength=NUM_ORIGINAL_CLASSES)
train_counts = np.bincount(y_train_old, minlength=NUM_ORIGINAL_CLASSES)



# BABEL120 open-set class splits reported in the paper (Table 10).
# All class indices are 0-based.

PAPER_UNSEEN_SPLITS = {
    1: [8, 20, 26, 36, 52, 67, 74, 93, 106, 110],
    2: [3, 13, 31, 47, 54, 63, 78, 85, 104, 116],
    3: [5, 15, 29, 40, 57, 62, 77, 86, 97, 113],
    4: [2, 12, 24, 38, 49, 68, 80, 84, 101, 112],
    5: [0, 14, 28, 43, 50, 71, 82, 95, 96, 118],
}

EXPECTED_SAMPLE_COUNTS = {
    1: (46130, 17304, 1059),
    2: (45212, 16927, 1436),
    3: (45030, 16817, 1546),
    4: (43819, 16379, 1984),
    5: (40210, 15037, 3326),
}




def build_split(comb_id, unseen_classes):
    unseen_classes = np.array(unseen_classes, dtype=np.int64)
    unseen_set = set(unseen_classes.tolist())
    seen_classes = np.array(
        [c for c in range(NUM_ORIGINAL_CLASSES) if c not in unseen_set],
        dtype=np.int64
    )

    old_to_new = {int(old): int(new) for new, old in enumerate(seen_classes.tolist())}

    train_seen_mask = np.isin(y_train_old, seen_classes)
    train_unseen_mask = np.isin(y_train_old, unseen_classes)
    val_seen_mask = np.isin(y_val_old, seen_classes)
    val_ood_mask = np.isin(y_val_old, unseen_classes)

    train_seen_idx = np.where(train_seen_mask)[0].astype(np.int64)
    train_unseen_excluded_idx = np.where(train_unseen_mask)[0].astype(np.int64)
    val_seen_idx = np.where(val_seen_mask)[0].astype(np.int64)
    val_ood_idx = np.where(val_ood_mask)[0].astype(np.int64)
    val_mix_idx = np.arange(len(y_val_old), dtype=np.int64)

    expected_train_seen, expected_val_seen, expected_val_ood = (
        EXPECTED_SAMPLE_COUNTS[comb_id]
    )

    actual_counts = (
        len(train_seen_idx),
        len(val_seen_idx),
        len(val_ood_idx),
    )

    expected_counts = (
        expected_train_seen,
        expected_val_seen,
        expected_val_ood,
    )

    if actual_counts != expected_counts:
        raise RuntimeError(
            f"Paper split comb{comb_id} sample-count mismatch: "
            f"actual={actual_counts}, expected={expected_counts}"
        )


    

    y_train_seen_new = np.array([old_to_new[int(y)] for y in y_train_old[train_seen_idx]], dtype=np.int64)
    y_train_unseen_new = np.full(len(train_unseen_excluded_idx), UNKNOWN_LABEL, dtype=np.int64)
    y_val_seen_new = np.array([old_to_new[int(y)] for y in y_val_old[val_seen_idx]], dtype=np.int64)
    y_val_ood_new = np.full(len(val_ood_idx), UNKNOWN_LABEL, dtype=np.int64)

    y_val_mix_new = np.empty(len(y_val_old), dtype=np.int64)
    for i, y in enumerate(y_val_old.tolist()):
        y = int(y)
        if y in old_to_new:
            y_val_mix_new[i] = old_to_new[y]
        elif y in unseen_set:
            y_val_mix_new[i] = UNKNOWN_LABEL
        else:
            raise RuntimeError(f"Unexpected val label {y}")

    out_dir = CB_ROOT / f"split_comb{comb_id}"
    split_dir = out_dir / "splits"
    config_dir = out_dir / "config"
    report_dir = out_dir / "reports"
    split_dir.mkdir(parents=True, exist_ok=True)
    config_dir.mkdir(parents=True, exist_ok=True)
    report_dir.mkdir(parents=True, exist_ok=True)

    out_npz = split_dir / f"babel120_countbalanced_split_comb{comb_id}_seen110_unseen10_indices_remap.npz"

    np.savez(
        out_npz,
        seen_classes=seen_classes,
        unseen_classes=unseen_classes,
        unknown_label=np.array([UNKNOWN_LABEL], dtype=np.int64),
        num_class=np.array([NUM_CLASS], dtype=np.int64),
        train_seen_idx=train_seen_idx,
        train_unseen_excluded_idx=train_unseen_excluded_idx,
        val_seen_idx=val_seen_idx,
        val_ood_idx=val_ood_idx,
        val_mix_idx=val_mix_idx,
        y_train_old=y_train_old,
        y_val_old=y_val_old,
        y_train_seen_new=y_train_seen_new,
        y_train_unseen_new=y_train_unseen_new,
        y_val_seen_new=y_val_seen_new,
        y_val_ood_new=y_val_ood_new,
        y_val_mix_new=y_val_mix_new,
        old_to_new_old=seen_classes.astype(np.int64),
        old_to_new_new=np.arange(len(seen_classes), dtype=np.int64),
    )

    unseen_counts = {
        str(int(c)): {
            "train": int(train_counts[int(c)]),
            "val": int(val_counts[int(c)]),
        }
        for c in unseen_classes
    }

    summary = {
        "dataset": "BABEL120",
        "protocol": f"countbalanced_split_comb{comb_id}_seen110_unseen10",
        "selection_rule": (
                                "Fixed BABEL120 open-set class splits reported in Table 10 "
                                "of the paper; class indices are 0-based"
                            ),

        "seen_classes": seen_classes.tolist(),
        "unseen_classes": unseen_classes.tolist(),
        "unknown_label": UNKNOWN_LABEL,
        "num_class": NUM_CLASS,
        "train_total": int(len(y_train_old)),
        "train_seen": int(len(train_seen_idx)),
        "train_unseen_excluded": int(len(train_unseen_excluded_idx)),
        "val_total_mixtest": int(len(y_val_old)),
        "val_seen": int(len(val_seen_idx)),
        "val_ood": int(len(val_ood_idx)),
        "unseen_counts": unseen_counts,
        "out_npz": str(out_npz),
    }

    summary_json = report_dir / f"babel120_countbalanced_split_comb{comb_id}_summary.json"
    summary_txt = report_dir / f"babel120_countbalanced_split_comb{comb_id}_summary.txt"
    summary_json.write_text(json.dumps(summary, indent=2, ensure_ascii=False))

    with open(summary_txt, "w") as f:
        for k, v in summary.items():
            f.write(f"{k}: {v}\n")

    cfg_text = BASE_CONFIG.read_text()

    cfg_text, split_replace_count = re.subn(
        r"split_npz:\s*.*babel120.*indices_remap\.npz",
        f"split_npz: {out_npz}",
        cfg_text
    )

    cfg_text, train_replace_count = re.subn(
        r"data_path:\s*.*/train_ntu_sk_120\.npy",
        f"data_path: {TRAIN_DATA}",
        cfg_text,
        count=1
    )

    cfg_text, val_replace_count = re.subn(
        r"data_path:\s*.*/val_ntu_sk_120\.npy",
        f"data_path: {VAL_DATA}",
        cfg_text,
        count=1
    )

    if split_replace_count != 2:
        raise RuntimeError(
            f"Expected to replace 2 split_npz entries, got {split_replace_count}"
        )

    if train_replace_count != 1:
        raise RuntimeError(
            f"Expected to replace 1 train data_path, got {train_replace_count}"
        )

    if val_replace_count != 1:
        raise RuntimeError(
            f"Expected to replace 1 val data_path, got {val_replace_count}"
        )

    cfg_text = cfg_text.replace(
        "BABEL120 count-balanced open-set protocol",
        f"BABEL120 count-balanced open-set protocol split_comb{comb_id}"
    )

    out_config = config_dir / f"babel120_countbalanced_split_comb{comb_id}_actionood_111.yaml"
    out_config.write_text(cfg_text)

    return summary, out_npz, out_config

all_summary = {}

for comb_id in [1, 2, 3, 4, 5]:
    summary, out_npz, out_config = build_split(
        comb_id,
        PAPER_UNSEEN_SPLITS[comb_id],
    )

    all_summary[f"split_comb{comb_id}"] = summary

    print(f"[SAVED] split_comb{comb_id} npz: {out_npz}")
    print(f"[SAVED] split_comb{comb_id} config: {out_config}")
    print(
        f"[INFO] split_comb{comb_id} unseen: "
        f"{summary['unseen_classes']}"
    )
    print(
        f"[INFO] split_comb{comb_id} val_ood: "
        f"{summary['val_ood']}"
    )
    

master = (
    CB_ROOT
    / "reports/babel120_countbalanced_split_comb1to5_master_summary.json"
)

master.parent.mkdir(parents=True, exist_ok=True)

master.write_text(
    json.dumps(all_summary, indent=2, ensure_ascii=False)
)

print("[SAVED]", master)
