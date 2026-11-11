"""Does the chunked split still leak near-duplicates?

Compares every validation and test image with ALL training images. The split
is read back from a run's prediction files, so it is the one the Rust code
actually used.

Usage: python3 04_split_leakage.py <hsi100.npz> <run dir with *_predictions.csv>
"""
import sys

import numpy as np

SIDE = 128
d = np.load(sys.argv[1])
X, S = d["images"], d["scores"]
run = sys.argv[2]

# Same filter as src/labels.rs: unanimous single state, tip change dropped.
kept = (S.max(1) == 1.0) & (S.sum(1) == 1.0) & (S.argmax(1) != 4)
cls = np.array([1, 0, 1, 2, -1, 3])[S.argmax(1)]


def positions(name):
    return np.loadtxt(f"{run}/{name}_predictions.csv", delimiter=",", skiprows=1, usecols=0).astype(int)


val, test = positions("valid"), positions("test")
held = np.zeros(len(X), bool)
held[val] = held[test] = True
train = np.flatnonzero(kept & ~held)
print(f"kept {kept.sum()}  train {len(train)}  valid {len(val)}  test {len(test)}")

t = np.linspace(-1, 1, SIDE)


def flat(a):
    a = a.astype(np.float64)
    a = a - a.mean(2, keepdims=True)
    a = a - (a * t).sum(2, keepdims=True) / (t * t).sum() * t
    s = a.std(2, keepdims=True)
    return a / np.where(s == 0, 1, s)


def unit(a):
    a = a.reshape(len(a), -1)
    a = a - a.mean(1, keepdims=True)
    n = np.linalg.norm(a, axis=1, keepdims=True)
    return a / np.where(n == 0, 1, n)


def signature(idx):
    out = np.empty((len(idx), 32 * 32))
    for s in range(0, len(idx), 1024):
        f = flat(X[idx[s:s + 1024]])
        out[s:s + 1024] = f.reshape(len(f), 32, 4, 32, 4).mean(axis=(2, 4)).reshape(len(f), -1)
    return unit(out)


sig_train = signature(train)
for name, idx in (("valid", val), ("test", test)):
    sim = signature(idx) @ sig_train.T
    # Re-score the five best signature matches at full resolution.
    top = np.argsort(-sim, axis=1)[:, :5]
    best = np.zeros(len(idx))
    same = np.zeros(len(idx), bool)
    dist = np.zeros(len(idx), int)
    for j, i in enumerate(idx):
        cand = train[top[j]]
        cc = unit(flat(X[cand])) @ unit(flat(X[i:i + 1]))[0]
        b = cc.argmax()
        best[j], same[j], dist[j] = cc[b], cls[cand[b]] == cls[i], abs(int(cand[b]) - int(i))
    print(f"\n{name}: best full-resolution correlation with any training image (after line flattening)")
    for thr in (0.99, 0.95, 0.9, 0.8):
        print(f"  > {thr}: {np.mean(best > thr):.3f}")
    hit = best > 0.9
    if hit.any():
        print(f"  of those > 0.9: same class {np.mean(same[hit]):.3f}, median file distance {np.median(dist[hit]):.0f}")
