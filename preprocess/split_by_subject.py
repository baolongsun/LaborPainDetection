"""Subject-independent k-fold split.

Reads a label file where each line is "<sample_path> <label>", groups the
samples by subject (the parent directory name of each sample path), shuffles
the subject list with a random seed, and writes per-fold train/test lists.
No sample from a given subject appears in both the training and test set of
the same fold.
"""

import argparse
import os
import random
from collections import defaultdict


def subject_id(path):
    """Subject identifier = parent directory name of the sample path."""
    return os.path.basename(os.path.dirname(path.replace("\\", "/")))


def main():
    parser = argparse.ArgumentParser(description="Subject-independent k-fold split")
    parser.add_argument("--labels", required=True, help="label file: '<sample_path> <label>' per line")
    parser.add_argument("--out_dir", required=True, help="output directory for fold lists")
    parser.add_argument("--folds", type=int, default=6, help="number of folds")
    parser.add_argument("--seed", type=int, required=True, help="random seed for the subject shuffle")
    args = parser.parse_args()

    random.seed(args.seed)

    subject_samples = defaultdict(list)
    with open(args.labels, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            subject_samples[subject_id(line.split()[0])].append(line + "\n")

    subjects = sorted(subject_samples.keys())
    random.shuffle(subjects)

    os.makedirs(args.out_dir, exist_ok=True)
    fold_size = len(subjects) // args.folds

    for idx in range(args.folds):
        test_subjects = set(subjects[idx * fold_size:(idx + 1) * fold_size])
        train_subjects = [s for s in subjects if s not in test_subjects]

        with open(os.path.join(args.out_dir, f"train_{idx}.txt"), "w", encoding="utf-8") as f:
            for s in train_subjects:
                f.writelines(subject_samples[s])

        with open(os.path.join(args.out_dir, f"test_{idx}.txt"), "w", encoding="utf-8") as f:
            for s in sorted(test_subjects):
                f.writelines(subject_samples[s])


if __name__ == "__main__":
    main()
