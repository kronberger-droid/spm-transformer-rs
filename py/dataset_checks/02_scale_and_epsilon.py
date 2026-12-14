"""Second pass: physical scale, sibling groups, split leakage, and the effect
of the 1e-8 epsilon the first pipeline added (src/preprocess.rs has none)."""
import sys
import numpy as np

path = sys.argv[1]
d = np.load(path, allow_pickle=False)
X, y = d["images"], d["labels"]
n = len(X)

print("== scale (raw units)")
print(f"  global min={X.min():.3e} max={X.max():.3e} std={X.std():.3e}")
rs = X.std(axis=2)  # per-row std, shape [n,128]
q = np.quantile(rs, [0.01, 0.1, 0.5, 0.9, 0.99])
print(f"  per-row std quantiles 1/10/50/90/99%: {q}")
eps = 1e-8
scale = rs / (rs + eps)  # std of a row after the Rust normalisation
qs = np.quantile(scale, [0.01, 0.1, 0.5, 0.9, 0.99])
print(f"  std of a row AFTER (x-mean)/(std+1e-8): quantiles {qs}")
print(f"  fraction of rows whose normalised std is below 0.1: {np.mean(scale < 0.1):.4f}")
print(f"  rows with exactly zero std: {np.mean(rs == 0):.5f}")

print("\n== tilt: how much of a row's variance is a straight line (unflattened data)?")
sub = X[:: max(1, n // 1500)].astype(np.float64)
t = np.linspace(-1, 1, 128)
t /= np.linalg.norm(t)
c = sub - sub.mean(axis=2, keepdims=True)
slope = (c * t).sum(axis=2, keepdims=True)
resid = c - slope * t
frac = 1 - (resid ** 2).sum(axis=2) / ((c ** 2).sum(axis=2) + 1e-300)
print(f"  fraction of row variance explained by a linear ramp: median={np.median(frac):.3f} 25%={np.quantile(frac,.25):.3f} 75%={np.quantile(frac,.75):.3f}")

print("\n== sibling structure in file order")
def zs(a):
    a = a.reshape(len(a), -1).astype(np.float64)
    a = a - a.mean(1, keepdims=True)
    return a / (np.linalg.norm(a, axis=1, keepdims=True) + 1e-300)
Z = zs(X)
for lag in (1, 2, 3, 4, 5, 8):
    cc = (Z[:-lag] * Z[lag:]).sum(1)
    print(f"  corr(image i, i+{lag}): median={np.median(cc):.3f} frac>0.95={np.mean(cc>0.95):.3f} frac>0.8={np.mean(cc>0.8):.3f}")
# by position inside block of 4
for a, b in ((0, 1), (0, 2), (0, 3), (1, 3), (3, 4)):
    ia = np.arange(a, n - 4, 4)
    ib = ia - a + b
    cc = (Z[ia] * Z[ib]).sum(1)
    # also against horizontal / vertical flip of b
    Xb = X[ib]
    ch = (Z[ia] * zs(Xb[:, :, ::-1])).sum(1)
    cv = (Z[ia] * zs(Xb[:, ::-1, :])).sum(1)
    print(f"  block pos {a} vs {b}: plain median={np.median(cc):.3f} (>0.9: {np.mean(cc>0.9):.2f}) | vs h-flip median={np.median(ch):.3f} (>0.9: {np.mean(ch>0.9):.2f}) | vs v-flip median={np.median(cv):.3f} (>0.9: {np.mean(cv>0.9):.2f})")
blk = y[: n - n % 4].reshape(-1, 4)
print(f"  blocks of 4 with one label throughout: {np.mean((blk == blk[:, :1]).all(1)):.4f}  (n blocks={len(blk)})")

print("\n== leakage under a random 70/15/15 per-image split (seed 42, numpy stand-in for the Rust shuffle)")
rng = np.random.default_rng(42)
perm = rng.permutation(n)
tr = np.zeros(n, bool); tr[perm[: int(0.7 * n)]] = True
va = perm[int(0.7 * n): int(0.85 * n)]
block = np.arange(n) // 4
train_blocks = set(block[tr].tolist())
print(f"  validation images with at least one same-block sibling in train: {np.mean([b in train_blocks for b in block[va]]):.4f}")

print("\n== merged 4-class shares (1+2, 4+5)")
m = np.array([0, 1, 1, 2, 3, 3])[y]
u, c_ = np.unique(m, return_counts=True)
print("  ", {int(a): f"{100*b/n:.2f}%" for a, b in zip(u, c_)})
w = n / (c_ * len(u))
print("   inverse-frequency weights:", np.round(w, 3))
u6, c6 = np.unique(y, return_counts=True)
print("   6-class inverse-frequency weights:", np.round(n / (c6 * 6), 3))
