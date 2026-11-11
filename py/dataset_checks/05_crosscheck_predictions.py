"""Cross-check a run's prediction file against the dataset and scikit-learn.

1. Does every row's target equal the class of the image at its position?
   (The loader runs with several workers; the Rust code pairs positions in
   dataset order with logits in loader order.)
2. Do balanced accuracy and macro one-vs-rest AUROC from scikit-learn match
   results.json?

Usage: python3 05_crosscheck_predictions.py <hsi100.npz> <run dir>
"""
import json
import sys

import numpy as np
from sklearn.metrics import balanced_accuracy_score, confusion_matrix, roc_auc_score

S = np.load(sys.argv[1])["scores"]
run = sys.argv[2]
cls = np.array([1, 0, 1, 2, -1, 3])[S.argmax(1)]
results = json.load(open(f"{run}/results.json"))

for split in ("valid", "test"):
    rows = np.loadtxt(f"{run}/{split}_predictions.csv", delimiter=",", skiprows=1)
    position, target, logits = rows[:, 0].astype(int), rows[:, 1].astype(int), rows[:, 2:]
    print(f"{split}: {len(rows)} rows, positions unique: {len(set(position)) == len(position)}")
    print(f"  target equals class at position: {np.mean(cls[position] == target):.4f}")

    e = np.exp(logits - logits.max(1, keepdims=True))
    prob = e / e.sum(1, keepdims=True)
    ba = balanced_accuracy_score(target, prob.argmax(1))
    auc = roc_auc_score(target, prob, multi_class="ovr", average="macro")
    r = results[split]
    print(f"  balanced accuracy  sklearn {ba:.6f}   rust {r['balanced_accuracy']:.6f}")
    print(f"  mean AUROC         sklearn {auc:.6f}   rust {r['mean_auroc']:.6f}")
    print(f"  confusion equal: {np.array_equal(confusion_matrix(target, prob.argmax(1)), np.array(r['confusion']))}")
