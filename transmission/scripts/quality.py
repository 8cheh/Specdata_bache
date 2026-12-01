"""Data-quality numbers: wavelength-dependent scatter, repeatability, near-duplicates."""
import importlib.util
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent


def load_module(name):
    spec = importlib.util.spec_from_file_location(name, HERE / f'{name}.py')
    if spec is None or spec.loader is None:
        sys.exit(f'cannot load {name}.py')
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


A = load_module('analyze')

BANDS = [(200, 260), (260, 300), (300, 340), (340, 400), (400, 500),
         (500, 600), (600, 700), (700, 800), (800, 900), (900, 1000), (1000, 1050)]

if __name__ == '__main__':
    keys = A.names()
    # 1) point-to-point scatter on the 0.52 nm .xp grid, per band
    print(f'{"band (nm)":>12s} {"level%":>8s} {"step noise":>11s} {"p95 max%":>9s}')
    for lo, hi in BANDS:
        lvl, sc, mx = [], [], []
        for k in keys:
            d = next(p for p in A.DATA.iterdir() if p.is_dir() and p.name == k)
            x, y = A.load_xp(next(d.glob('*.xp')))
            m = (x >= lo) & (x < hi)
            lvl.append(np.median(y[m]))
            sc.append(np.median(np.abs(np.diff(y[m]))) / max(np.median(y[m]), 0.5))
            mx.append(np.percentile(y[m], 99.5))
        print(f'{f"{lo}-{hi}":>12s} {np.median(lvl):8.1f} {np.median(sc):11.2f} {np.median(mx):9.1f}')

    # 2) repeatability of the two files after 10 nm binning
    P, _ = A.load_all()
    rep = []
    for k in keys:
        d = next(p for p in A.DATA.iterdir() if p.is_dir() and p.name == k)
        p0 = A.bin_median(*A.load_txt(next(d.glob('*.txt'))))
        p1 = A.bin_median(*A.load_xp(next(d.glob('*.xp'))))
        m = (A.CENT > 400) & (A.CENT < 700)
        rep.append(np.median(np.abs(p0[m] - p1[m]) / p0[m]))
    print(f'\nrepeatability |txt-xp|/T over 400-700 nm: median {np.median(rep):.3f}, '
          f'worst {max(rep):.3f} ({keys[int(np.argmax(rep))]})')

    # 3) near-duplicate spectra in the trusted window
    wl = A.CENT
    win = (wl > 400) & (wl < 580)
    X = np.array([np.log(np.clip(P[k][win], 2, None)) for k in keys])
    X = X - X.mean(axis=1, keepdims=True)
    X = X / np.linalg.norm(X, axis=1, keepdims=True)
    C = X @ X.T
    print('\nmost similar pairs (shape of 400-580 nm):')
    pairs = sorted(((C[i, j], keys[i], keys[j]) for i in range(len(keys))
                    for j in range(i + 1, len(keys))), reverse=True)
    for c, a, b in pairs[:8]:
        print(f'  {a:10s} {b:10s} cos={c:.4f}')

    # 4) do the A/B/C/D labels describe spectral classes?
    fam = np.array([k[0] for k in keys])
    Xc = X - X.mean(axis=0)
    within = sum(((Xc[fam == f] - Xc[fam == f].mean(axis=0)) ** 2).sum() for f in np.unique(fam))
    iu = np.triu_indices_from(C, 1)
    same = fam[iu[0]] == fam[iu[1]]
    print(f'\nfamily label explains {1 - within / (Xc ** 2).sum():.2f} of the shape variance')
    print(f'mean cosine same-family {C[iu][same].mean():.3f}, cross-family {C[iu][~same].mean():.3f}')
