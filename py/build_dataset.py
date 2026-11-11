"""Convert the published H:Si(100) file to npz, keeping the soft label scores.

Source: "Augmented Training Data of H:Si(100)", doi:10.25412/iop.9767282.v1,
file LineDataNewNew128.mat (MATLAB v7.3, read through h5py).

Output arrays:
  images  float32 [n, 128, 128]  raw heights, row = one scan line
  scores  float32 [n, 6]         per-category label scores as published
  labels  int64   [n]            argmax of scores (what processed_data.npz holds)

Nothing is filtered, merged or normalised here. That happens at load time in
src/data.rs, so the choices stay in one place and are covered by tests.

Usage: python3 build_dataset.py <mat> <out.npz> [--compare processed_data.npz]
"""
import argparse

import h5py
import numpy as np

SIDE = 128
CHUNK = 512  # images per read; x_raw is 2.5 GB as float64


def line_axis(block):
    """Which axis of a [128, 128] block runs along a scan line: 0 or 1.

    Neighbouring pixels inside a line are closer than neighbouring lines, so
    the axis with the smaller mean absolute difference is the fast axis.
    """
    d0 = np.abs(np.diff(block, axis=0)).mean()
    d1 = np.abs(np.diff(block, axis=1)).mean()
    return 0 if d0 < d1 else 1


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("mat")
    parser.add_argument("out")
    parser.add_argument("--compare", help="existing npz to check images and labels against")
    args = parser.parse_args()

    with h5py.File(args.mat, "r") as f:
        x, y = f["x_raw"], f["y"]
        print(f"x_raw {x.shape} {x.dtype}, y {y.shape} {y.dtype}")
        if x.shape[0] != SIDE or x.shape[1] % SIDE or y.shape[1] != x.shape[1]:
            raise SystemExit("unexpected layout")
        n = x.shape[1] // SIDE

        # One h5py column is one line or one pixel column; measure which.
        votes = [line_axis(x[:, i * SIDE:(i + 1) * SIDE]) for i in range(0, n, max(1, n // 200))]
        fast = int(round(np.mean(votes)))
        print(f"fast axis of an h5py block: {fast} (votes for axis 0: {votes.count(0)}, axis 1: {votes.count(1)})")
        # We want images[i, line, pixel]: transpose when the fast axis is 0.
        transpose = fast == 0
        print("blocks are transposed on read" if transpose else "blocks are kept as read")

        images = np.empty((n, SIDE, SIDE), dtype=np.float32)
        scores = np.empty((n, y.shape[0]), dtype=np.float32)
        inconsistent = 0
        for start in range(0, n, CHUNK):
            stop = min(n, start + CHUNK)
            cols = slice(start * SIDE, stop * SIDE)
            block = x[:, cols].reshape(SIDE, stop - start, SIDE).transpose(1, 0, 2)
            images[start:stop] = block.transpose(0, 2, 1) if transpose else block
            yb = y[:, cols].reshape(y.shape[0], stop - start, SIDE)
            inconsistent += int((yb != yb[:, :, :1]).any(axis=(0, 2)).sum())
            scores[start:stop] = yb[:, :, 0].T
        print(f"images with a label that changes inside the block: {inconsistent}")

    labels = scores.argmax(axis=1).astype(np.int64)

    print("\nscore values:", np.unique(np.round(scores, 3)))
    peak = scores.max(axis=1)
    one_hot = (peak == 1.0) & (scores.sum(axis=1) == 1.0)
    ties = (scores == peak[:, None]).sum(axis=1) > 1
    print(f"strictly one-hot: {one_hot.sum()} ({100 * one_hot.mean():.1f} %)")
    print(f"argmax ties:      {ties.sum()} ({100 * ties.mean():.1f} %)")
    print(f"all-zero scores:  {(peak == 0).sum()}")
    for k in range(scores.shape[1]):
        print(
            f"  row {k}: argmax {(labels == k).sum():5d}   one-hot {(one_hot & (labels == k)).sum():5d}"
            f"   any score {(scores[:, k] > 0).sum():5d}"
        )

    if args.compare:
        old = np.load(args.compare)
        oi, ol = old["images"], old["labels"]
        same_shape = oi.shape == images.shape
        print(f"\ncompare with {args.compare}: shape match {same_shape}")
        if same_shape:
            idx = np.linspace(0, n - 1, 500).astype(int)
            plain = np.mean([np.array_equal(oi[i], images[i]) for i in idx])
            transposed = np.mean([np.array_equal(oi[i], images[i].T) for i in idx])
            print(f"  identical images: {plain:.3f}   identical to the transpose: {transposed:.3f}")
            print(f"  identical labels: {np.mean(ol == labels):.4f}")

    np.savez(args.out, images=images, scores=scores, labels=labels)
    print(f"\nwrote {args.out}: images {images.shape}, scores {scores.shape}, labels {labels.shape}")


if __name__ == "__main__":
    main()
