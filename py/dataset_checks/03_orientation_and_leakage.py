"""Third pass: orientation without additive constants, coherent jumps, measured leakage, rotation traces."""
import sys
import numpy as np

path = sys.argv[1]
d = np.load(path, allow_pickle=False)
X = d["images"].astype(np.float64) * 1e9  # to nanometre-scale numbers
y = d["labels"]
n = len(X)

print("== orientation, no additive constants (units 1e-9 of raw)")
step = max(1, n // 3000)
S = X[::step]
ys = y[::step]
d_in_row = np.abs(np.diff(S, axis=2)).mean(axis=(1, 2))   # neighbours inside a row
d_row_row = np.abs(np.diff(S, axis=1)).mean(axis=(1, 2))  # same column, adjacent rows
ok = (d_in_row > 0) & (d_row_row > 0)
r = d_row_row[ok] / d_in_row[ok]
print(f"  images used: {ok.sum()} of {len(S)}")
print(f"  mean|diff| inside a row: median={np.median(d_in_row):.4f}   row to row: median={np.median(d_row_row):.4f}")
print(f"  ratio row-to-row / in-row: median={np.median(r):.3f}  frac>1={np.mean(r>1):.3f}")
print(f"  std along axis 2 (within a row): median={np.median(S.std(axis=2)):.4f}")
print(f"  std along axis 1 (within a column): median={np.median(S.std(axis=1)):.4f}")

print("\n== same, after removing a fitted line from every row AND every column separately")
t = np.linspace(-1, 1, 128); t /= np.linalg.norm(t)
def detrend(a, axis):
    a = a - a.mean(axis=axis, keepdims=True)
    shape = [1, 1, 1]; shape[axis] = 128
    tt = t.reshape(shape)
    return a - (a * tt).sum(axis=axis, keepdims=True) * tt
Rr = detrend(S, 2)   # treat rows as lines
Cc = detrend(S, 1)   # treat columns as lines
# if rows are lines: after per-row detrend, columns should be smooth-ish but carry line-offset noise
print(f"  rows-as-lines:    in-line |diff| median={np.median(np.abs(np.diff(Rr,axis=2)).mean(axis=(1,2))):.4f}  across-line |diff| median={np.median(np.abs(np.diff(Rr,axis=1)).mean(axis=(1,2))):.4f}")
print(f"  columns-as-lines: in-line |diff| median={np.median(np.abs(np.diff(Cc,axis=1)).mean(axis=(1,2))):.4f}  across-line |diff| median={np.median(np.abs(np.diff(Cc,axis=2)).mean(axis=(1,2))):.4f}")

print("\n== coherent full-width jumps (a tip change or line offset shifts a whole scan line at once)")
# signed difference between adjacent rows, averaged over the row; compare to typical in-row roughness
dr = np.diff(S, axis=1)                    # [m,127,128] row k+1 minus row k
dc = np.diff(S, axis=2)                    # [m,128,127] column k+1 minus column k
coh_r = np.abs(dr.mean(axis=2)) / (dr.std(axis=2) + 0)   # coherence of each row step
coh_c = np.abs(dc.mean(axis=1)) / (dc.std(axis=1) + 0)
coh_r = np.nan_to_num(coh_r, nan=0, posinf=0); coh_c = np.nan_to_num(coh_c, nan=0, posinf=0)
print(f"  coherence |mean|/std of a step between adjacent ROWS:    median={np.median(coh_r):.3f}  99th pct={np.quantile(coh_r,.99):.2f}  frac>3={np.mean(coh_r>3):.4f}")
print(f"  coherence |mean|/std of a step between adjacent COLUMNS: median={np.median(coh_c):.3f}  99th pct={np.quantile(coh_c,.99):.2f}  frac>3={np.mean(coh_c>3):.4f}")
mr, mc = coh_r.max(axis=1), coh_c.max(axis=1)
print(f"  per image, strongest coherent step: rows median={np.median(mr):.2f}  columns median={np.median(mc):.2f}  frac images rows>columns={np.mean(mr>mc):.3f}")
for k in np.unique(ys):
    m = ys == k
    print(f"    class {k}: frac rows>columns={np.mean(mr[m]>mc[m]):.3f}  (n={m.sum()})")

print("\n== rotation traces: orientation of the strongest non-DC Fourier peak of the row-detrended image")
F = np.abs(np.fft.fftshift(np.fft.fft2(Rr - Rr.mean(axis=(1, 2), keepdims=True)), axes=(1, 2)))
c0 = 64
F[:, c0 - 1:c0 + 2, c0 - 1:c0 + 2] = 0
idx = F.reshape(len(F), -1).argmax(axis=1)
ky, kx = np.unravel_index(idx, (128, 128))
ang = np.degrees(np.arctan2(ky - c0, kx - c0)) % 180
hist, edges = np.histogram(ang, bins=12, range=(0, 180))
print("  angle histogram (deg, 15-degree bins):", dict(zip(edges[:-1].astype(int).tolist(), hist.tolist())))
print("  (a file with random 0-360 rotations would be roughly flat for lattice peaks; pile-ups at 0 or 90 are line noise)")

print("\n== measured leakage: for each validation image, best full-resolution correlation with a TRAIN image within +-12 file positions")
rng = np.random.default_rng(42)
perm = rng.permutation(n)
is_train = np.zeros(n, bool); is_train[perm[: int(0.7 * n)]] = True
val = np.sort(perm[int(0.7 * n): int(0.85 * n)])
Xf = d["images"].reshape(n, -1).astype(np.float64)
def unit(a):
    a = a - a.mean(axis=-1, keepdims=True)
    nrm = np.linalg.norm(a, axis=-1, keepdims=True)
    return a / np.where(nrm == 0, 1, nrm)
best = np.zeros(len(val)); same_label = np.zeros(len(val), bool)
for j, i in enumerate(val):
    lo, hi = max(0, i - 12), min(n, i + 13)
    cand = np.array([k for k in range(lo, hi) if k != i and is_train[k]])
    if len(cand) == 0:
        continue
    cc = unit(Xf[cand]) @ unit(Xf[i])
    b = cc.argmax()
    best[j] = cc[b]; same_label[j] = y[cand[b]] == y[i]
for thr in (0.99, 0.95, 0.9, 0.8):
    print(f"  validation images with a train neighbour correlated > {thr}: {np.mean(best>thr):.3f}")
print(f"  of those > 0.9, share with the same label: {np.mean(same_label[best>0.9]):.3f}")
# also flipped siblings
bestf = np.zeros(len(val))
Ximg = d["images"]
for j, i in enumerate(val[:1500]):
    lo, hi = max(0, i - 12), min(n, i + 13)
    cand = np.array([k for k in range(lo, hi) if k != i and is_train[k]])
    if len(cand) == 0:
        continue
    a = unit(Ximg[i].reshape(-1).astype(np.float64))
    m = 0
    for f in (lambda z: z[:, :, ::-1], lambda z: z[:, ::-1, :], lambda z: z[:, ::-1, ::-1]):
        cc = unit(f(Ximg[cand]).reshape(len(cand), -1).astype(np.float64)) @ a
        m = max(m, cc.max())
    bestf[j] = m
print(f"  (first 1500 val) with a FLIPPED train neighbour correlated > 0.9: {np.mean(bestf[:1500]>0.9):.3f}")
