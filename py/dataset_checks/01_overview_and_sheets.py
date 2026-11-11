"""Read-only inspection of processed_data.npz: labels, duplicates, sample sheets.

Usage: python3 01_overview_and_sheets.py <npz> <output dir>

Trust only the label counts, the duplicate counts and the rendered sheets.
The smoothness ratio, the "already normalised" block and the constant-region
counts use absolute thresholds (1e-9, 1e-6) that are as large as the data,
which is stored in raw units of about 1e-9. 03_orientation_and_leakage.py
redoes the orientation test without them.
"""
import sys
import hashlib
import numpy as np
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

path, outdir = sys.argv[1], sys.argv[2]
data = np.load(path, allow_pickle=False)
for name in data.files:
    print(f"{name}: shape={data[name].shape} dtype={data[name].dtype}")
images = data["images"] if "images" in data.files else data[data.files[0]]
labels = data["labels"] if "labels" in data.files else data[data.files[1]]
n = len(images)

print("\n== labels")
u, c = np.unique(labels, return_counts=True)
for a, b in zip(u, c):
    print(f"  class {a}: {b} ({100*b/n:.2f}%)")
# order structure: run lengths of identical labels
change = np.flatnonzero(np.diff(labels) != 0)
print(f"  label changes along file order: {len(change)} (n={n}); first 30 labels: {labels[:30].tolist()}")
runs = np.diff(np.concatenate([[0], change + 1, [n]]))
print(f"  run lengths: min={runs.min()} median={np.median(runs)} max={runs.max()} count={len(runs)}")

print("\n== value range / NaN")
print(f"  min={images.min():.4f} max={images.max():.4f} mean={images.mean():.4f} std={images.std():.4f} nan={np.isnan(images).sum()}")

print("\n== which axis is already normalised (mean 0 / std 1)?")
sub = images[:: max(1, n // 2000)]
rm, rs = sub.mean(axis=2), sub.std(axis=2)  # per row (axis 1 index), along axis 2
cm, cs = sub.mean(axis=1), sub.std(axis=1)  # per column, along axis 1
print(f"  along axis 2 (rows as lines):    |mean| avg={np.abs(rm).mean():.4f}  std avg={rs.mean():.4f}  std spread={rs.std():.4f}")
print(f"  along axis 1 (columns as lines): |mean| avg={np.abs(cm).mean():.4f}  std avg={cs.mean():.4f}  std spread={cs.std():.4f}")
im = sub.reshape(len(sub), -1)
print(f"  per image: |mean| avg={np.abs(im.mean(1)).mean():.4f} std avg={im.std(1).mean():.4f} std spread={im.std(1).std():.4f}")

print("\n== smoothness: mean |difference| between neighbours")
d_within_row = np.abs(np.diff(sub, axis=2)).mean()   # neighbours along axis 2
d_between_rows = np.abs(np.diff(sub, axis=1)).mean()  # neighbours along axis 1
print(f"  along axis 2 (inside a row):   {d_within_row:.4f}")
print(f"  along axis 1 (row to row):     {d_between_rows:.4f}")
# per-image ratio distribution: fast axis is smoother, slow axis carries line offsets
r = np.abs(np.diff(sub, axis=1)).mean(axis=(1, 2)) / (np.abs(np.diff(sub, axis=2)).mean(axis=(1, 2)) + 1e-9)
print(f"  per-image ratio row-to-row / in-row: median={np.median(r):.3f}  frac>1.1={np.mean(r>1.1):.3f}  frac<0.9={np.mean(r<0.9):.3f}")
for k in u:
    rk = r[labels[:: max(1, n // 2000)] == k]
    print(f"    class {k}: median ratio={np.median(rk):.3f} frac>1.1={np.mean(rk>1.1):.3f} frac<0.9={np.mean(rk<0.9):.3f} (n={len(rk)})")

print("\n== stripe direction: variance of row means vs column means of raw image (line offsets show up as row-mean variance)")
vr = sub.mean(axis=2).var(axis=1)
vc = sub.mean(axis=1).var(axis=1)
print(f"  var of row means: median={np.median(vr):.5f}   var of column means: median={np.median(vc):.5f}")
print(f"  frac images with row-mean var > column-mean var: {np.mean(vr>vc):.3f}")

print("\n== rotation fill / constant regions")
corner = images[:, :6, :6].reshape(n, -1)
const_corner = (corner.std(axis=1) < 1e-6)
print(f"  images with a constant top-left 6x6 corner: {const_corner.sum()} ({100*const_corner.mean():.2f}%)")
zero_frac = (images == 0).reshape(n, -1).mean(axis=1)
print(f"  images with >5% exactly-zero pixels: {(zero_frac>0.05).sum()};  with any constant row: {((images.std(axis=2) < 1e-6).any(axis=1)).sum()}")

print("\n== exact duplicates and flip duplicates")
def h(a):
    return hashlib.md5(np.ascontiguousarray(a).tobytes()).hexdigest()
ident = {}
for i in range(n):
    ident.setdefault(h(images[i]), []).append(i)
dups = [v for v in ident.values() if len(v) > 1]
print(f"  exact duplicate groups: {len(dups)} covering {sum(len(v) for v in dups)} images")
canon = {}
for i in range(n):
    a = images[i]
    variants = [a, a[:, ::-1], a[::-1], a[::-1, ::-1], a.T, a.T[:, ::-1], a.T[::-1], a.T[::-1, ::-1]]
    key = min(h(v) for v in variants)
    canon.setdefault(key, []).append(i)
g = [v for v in canon.values() if len(v) > 1]
print(f"  groups identical up to flips/transpose/90deg rotation: {len(g)} covering {sum(len(v) for v in g)} images")
if g:
    print(f"  example groups (indices): {g[:5]}")
    print(f"  label agreement inside groups: {np.mean([len(set(labels[v].tolist()))==1 for v in g]):.3f}")

print("\n== near-duplicates via coarse signature (crops/pans of the same source would not match exactly)")
# 8x8 block-mean signature, cosine similarity on a random subset
rng = np.random.default_rng(0)
idx = rng.choice(n, size=min(3000, n), replace=False)
sig = images[idx].reshape(len(idx), 8, 16, 8, 16).mean(axis=(2, 4)).reshape(len(idx), -1)
sig = sig - sig.mean(1, keepdims=True)
sig /= (np.linalg.norm(sig, axis=1, keepdims=True) + 1e-9)
S = sig @ sig.T
np.fill_diagonal(S, 0)
best = S.max(axis=1)
print(f"  max cosine similarity to another image in a 3000 subset: median={np.median(best):.3f}  frac>0.9={np.mean(best>0.9):.3f}  frac>0.98={np.mean(best>0.98):.3f}")

# contact sheets
for name, sel in [("first", lambda k: np.flatnonzero(labels == k)[:10]),
                  ("random", lambda k: rng.choice(np.flatnonzero(labels == k), size=10, replace=False))]:
    fig, axes = plt.subplots(len(u), 10, figsize=(20, 2 * len(u)))
    for r_, k in enumerate(u):
        for c_, i in enumerate(sel(k)):
            ax = axes[r_, c_]
            ax.imshow(images[i], cmap="gray", interpolation="nearest")
            ax.set_title(f"c{k} #{i}", fontsize=7)
            ax.axis("off")
    fig.tight_layout()
    fig.savefig(f"{outdir}/sheet_{name}.png", dpi=70)
    plt.close(fig)

# consecutive images in file order (shows whether neighbours are augmented copies)
fig, axes = plt.subplots(3, 12, figsize=(24, 6))
for j, start in enumerate([0, n // 2, n - 12]):
    for c_ in range(12):
        i = start + c_
        axes[j, c_].imshow(images[i], cmap="gray", interpolation="nearest")
        axes[j, c_].set_title(f"#{i} c{labels[i]}", fontsize=7)
        axes[j, c_].axis("off")
fig.tight_layout()
fig.savefig(f"{outdir}/sheet_consecutive.png", dpi=70)
print("\nwrote contact sheets")
