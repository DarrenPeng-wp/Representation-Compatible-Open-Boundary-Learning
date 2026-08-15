import argparse
from pathlib import Path

import numpy as np


MIX_ORDER = {
    "ntu60": ("unseen", "seen"),
    "ntu120": ("seen", "unseen"),
}


def build_mixed_test(seen_path, unseen_path, output_path, dataset):
    seen_path = Path(seen_path)
    unseen_path = Path(unseen_path)
    output_path = Path(output_path)

    if dataset not in MIX_ORDER:
        raise ValueError(
            f"Unsupported dataset: {dataset}. "
            f"Expected one of {sorted(MIX_ORDER)}."
        )

    if not seen_path.exists():
        raise FileNotFoundError(f"Seen file not found: {seen_path}")

    if not unseen_path.exists():
        raise FileNotFoundError(f"Unseen file not found: {unseen_path}")

    with np.load(seen_path, allow_pickle=False) as seen_data, \
            np.load(unseen_path, allow_pickle=False) as unseen_data:

        seen_x = seen_data["x_test"]
        seen_y = seen_data["y_test"]

        unseen_x = unseen_data["x_test"]
        unseen_y = unseen_data["y_test"]

        if seen_x.shape[1:] != unseen_x.shape[1:]:
            raise ValueError(
                "Seen and unseen x_test shapes are incompatible: "
                f"{seen_x.shape} vs {unseen_x.shape}"
            )

        if seen_y.shape[1:] != unseen_y.shape[1:]:
            raise ValueError(
                "Seen and unseen y_test shapes are incompatible: "
                f"{seen_y.shape} vs {unseen_y.shape}"
            )

        if MIX_ORDER[dataset] == ("unseen", "seen"):
            mix_x = np.concatenate((unseen_x, seen_x), axis=0)
            mix_y = np.concatenate((unseen_y, seen_y), axis=0)
        else:
            mix_x = np.concatenate((seen_x, unseen_x), axis=0)
            mix_y = np.concatenate((seen_y, unseen_y), axis=0)

    output_path.parent.mkdir(parents=True, exist_ok=True)

    np.savez(
        output_path,
        x_test=mix_x,
        y_test=mix_y,
    )

    print(f"dataset      : {dataset}")
    print(f"mix order    : {' -> '.join(MIX_ORDER[dataset])}")
    print(f"seen samples : {len(seen_x)}")
    print(f"unseen samples: {len(unseen_x)}")
    print(f"mixed samples: {len(mix_x)}")
    print(f"saved to     : {output_path}")


def parse_args():
    parser = argparse.ArgumentParser(
        description="Build the mixed open-set evaluation set."
    )

    parser.add_argument(
        "--dataset",
        required=True,
        choices=sorted(MIX_ORDER),
        help="Dataset protocol.",
    )

    parser.add_argument(
        "--seen",
        required=True,
        help="Path to the seen NPZ file.",
    )

    parser.add_argument(
        "--unseen",
        required=True,
        help="Path to the unseen NPZ file.",
    )

    parser.add_argument(
        "--output",
        required=True,
        help="Output path for the mixed-test NPZ file.",
    )

    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()

    build_mixed_test(
        seen_path=args.seen,
        unseen_path=args.unseen,
        output_path=args.output,
        dataset=args.dataset,
    )