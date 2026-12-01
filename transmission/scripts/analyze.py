"""Classification of the 26 film transmittance spectra.

Pipeline
  2 repeats (.txt, .xp) -> 10 nm median bins -> normalise to the clearest part
  of the trusted window (400-580 nm) -> band optical densities in three
  windows -> CIE colour -> interference estimate -> rule based classes.

Trusted vs untrusted windows
  * 400-580 nm: 2nd-order stray light is only a constant scale factor here,
    because lambda/2 = 200-290 nm is fully absorbed by every sample.
  * 600-860 nm: lambda/2 = 300-430 nm sits on the substrate cut-off, so a
    second-order artefact AND interference both modulate this window; it is
    reported but not used as sole evidence.
"""
import csv
import re
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from scipy import cluster, signal

plt.rcParams['font.sans-serif'] = ['Microsoft YaHei', 'SimHei', 'DejaVu Sans']
plt.rcParams['axes.unicode_minus'] = False

ROOT = Path(__file__).resolve().parent.parent
DATA = ROOT
OUT = ROOT / 'figs'
EDGES = np.arange(200, 1051, 10)
CENT = EDGES[:-1] + 5
W_BLUE = (400, 475)
W_GREEN = (490, 580)
W_RED = (600, 680)
W_FAR = (700, 860)
W_VIS = (400, 700)


def slurp(path):
    try:
        return path.read_text(encoding='utf-8', errors='replace').replace('\ufeff', '')
    except OSError as exc:
        sys.exit(f'cannot read {path}: {exc}')


def load_txt(path):
    lines = [ln for ln in slurp(path).splitlines() if ln.strip()]
    rows = [[f for f in ln.split('\t') if f.strip()] for ln in lines[1:]]
    return (np.array([float(r[0]) for r in rows]),
            np.array([float(r[1]) for r in rows]))


def load_xp(path):
    t = slurp(path)
    out = []
    for tag in ('x', 'y'):
        m = re.search(rf'<{tag}>(.*?)</{tag}>', t, re.S)
        assert m, f'missing <{tag}> in {path}'
        h = ''.join(m.group(1).split())
        out.append(np.frombuffer(bytes.fromhex(h), dtype='<f4').astype(float))
    return out[0], out[1]


def names():
    return sorted(p.name for p in DATA.iterdir() if p.is_dir() and any(p.glob('*.xp')))


def bin_median(x, y, edges=EDGES, hi=150.0):
    y = np.clip(y, 0.0, hi)
    out = np.full(len(edges) - 1, np.nan)
    for i in range(len(out)):
        m = (x >= edges[i]) & (x < edges[i + 1])
        if m.any():
            out[i] = np.median(y[m])
    return out


def load_all():
    """({sample: 10 nm binned transmittance}, {sample: repeat scatter})."""
    P, noise = {}, {}
    for nm in names():
        d = next(p for p in DATA.iterdir() if p.is_dir() and p.name == nm)
        reps = [load_txt(next(d.glob('*.txt'))), load_xp(next(d.glob('*.xp')))]
        prof = np.array([bin_median(x, y) for x, y in reps])
        P[nm] = np.nanmedian(prof, axis=0)
        noise[nm] = float(np.nanmedian(np.abs(prof[0] - prof[1]) / np.maximum(P[nm], 1.0)))
    return P, noise


def raw_scatter(sample):
    """Median |point - binned profile| / profile over 400-700 nm, both repeats."""
    d = next(p for p in DATA.iterdir() if p.is_dir() and p.name == sample)
    out = []
    for x, y in (load_txt(next(d.glob('*.txt'))), load_xp(next(d.glob('*.xp')))):
        k = np.clip(((x - EDGES[0]) // 10).astype(int), 0, len(EDGES) - 2)
        prof = bin_median(x, y)
        m = (x >= 400) & (x <= 700) & (prof[k] > 5)
        out.append(np.median(np.abs(y[m] - prof[k][m]) / prof[k][m]))
    return float(np.mean(out))


def cmf(wl):
    """CIE 1931 2-deg colour matching functions (Wyman et al. 2013 fits)."""
    def g(mu, s1, s2):
        return np.exp(-0.5 * ((wl - mu) / np.where(wl < mu, s1, s2)) ** 2)
    return (1.056 * g(599.8, 37.9, 31.0) + 0.362 * g(442.0, 16.0, 26.7) - 0.065 * g(501.1, 20.4, 26.2),
            0.821 * g(568.8, 46.9, 40.5) + 0.286 * g(530.9, 16.3, 31.1),
            1.217 * g(437.0, 11.8, 36.0) + 0.681 * g(459.0, 26.0, 13.8))


def colour(trel, wl):
    xb, yb, zb = cmf(wl)
    X, Y, Z = (trel * xb).sum(), (trel * yb).sum(), (trel * zb).sum()
    tot = X + Y + Z
    M = np.array([[3.2406, -1.5372, -0.4986], [-0.9689, 1.8758, 0.0415], [0.0557, -0.2040, 1.0570]])
    rgb = np.clip(M @ (np.array([X, Y, Z]) / max(Y, 1e-9)), 0, None)
    rgb = rgb / max(rgb.max(), 1e-9)
    enc = np.where(rgb <= 0.0031308, 12.92 * rgb, 1.055 * rgb ** (1 / 2.4) - 0.055)
    return X / tot, Y / tot, Y, '#' + ''.join(f'{int(round(np.clip(v, 0, 1) * 255)):02x}' for v in enc)


def optical_thickness(T, wl, lo=600, hi=1040):
    """Dominant fringe frequency in the NIR -> optical thickness nd (nm), amplitude."""
    m = (wl >= lo) & (wl <= hi)
    nu = 1e7 / wl[m]
    lt = np.log(np.clip(T[m], 1.0, None))
    o = np.argsort(nu)
    grid = np.linspace(nu[o].min(), nu[o].max(), 512)
    lt = np.interp(grid, nu[o], lt[o])
    resid = lt - signal.medfilt(lt, 31)
    win = np.hanning(len(grid))
    sp = np.abs(np.fft.rfft(resid * win, 4096))
    fr = np.fft.rfftfreq(4096, grid[1] - grid[0])
    sp[0] = 0
    k = int(np.argmax(sp))
    return (float(1 / (2 * fr[k])) if fr[k] > 0 else np.nan), float(resid.std())


def uv_edge(T, wl):
    half = 0.5 * np.nanpercentile(T, 95)
    seg = wl < 430
    above = np.where(T[seg] >= half)[0]
    return float(wl[seg][above[0]]) if len(above) else np.nan


def classify(od):
    """od: dict with blue/green/red optical densities. Returns (code, name)."""
    strong = 0.35
    lo = 0.12
    dom = max(od, key=od.get)
    if od[dom] < lo:
        return 'I', '近中性（无选择性吸收）'
    colour = {'green': '绿吸收→品红/紫', 'red': '红吸收→青/蓝', 'blue': '蓝吸收→黄'}[dom]
    depth = '深' if od[dom] >= strong else '浅'
    code = {'green': 'II', 'red': 'III', 'blue': 'IV'}[dom]
    return code, f'{depth}{colour}'


def main():
    OUT.mkdir(exist_ok=True)
    P, noise = load_all()
    keys = list(P)
    M = np.array([P[k] for k in keys])
    wl = CENT
    keep = (wl > 335) & (wl < 1045)
    wl, T = wl[keep], M[:, keep]

    ref_win = (wl > 400) & (wl < 580)      # trusted clear window (400-580 nm)
    tclear = np.array([np.nanpercentile(t[ref_win], 95) for t in T])
    rel = np.clip(T / tclear[:, None], 1e-3, None)
    A = -np.log10(rel)

    rows = []
    for i, k in enumerate(keys):
        win = {}
        od = {'blue': 0.0, 'green': 0.0, 'red': 0.0}
        for tag, (lo, hi) in (('blue', W_BLUE), ('green', W_GREEN), ('red', W_RED), ('far', W_FAR)):
            m = (wl >= lo) & (wl <= hi)
            win[tag] = float(A[i][m].mean())
            if tag in od:
                od[tag] = win[tag]
        code, cname = classify(od)
        vis = (wl >= W_VIS[0]) & (wl <= W_VIS[1])
        col = colour(rel[i][vis], wl[vis])
        nd, famp = optical_thickness(T[i], wl)
        rows.append({
            'sample': k, 'group': k[0], 'code': code, 'class': f'{code} {cname}',
            'T_clear': tclear[i], 'T_vis': float(T[i][vis].mean()),
            'OD_blue': round(win['blue'], 2), 'OD_green': round(win['green'], 2),
            'OD_red': round(win['red'], 2), 'OD_far': round(win['far'], 2),
            'uv_edge_nm': uv_edge(T[i], wl), 'rgb': col[3],
            'x': round(col[0], 4), 'y': round(col[1], 4),
            'nd_nm': round(nd, -1), 'fringe_amp': round(famp, 3),
            'rep_diff': round(noise[k], 3), 'raw_scatter': round(raw_scatter(k), 2),
        })

    try:
        with open(ROOT / 'analysis.csv', 'w', newline='', encoding='utf-8-sig') as f:
            wr = csv.DictWriter(f, fieldnames=list(rows[0]))
            wr.writeheader()
            wr.writerows(rows)
    except OSError as exc:
        sys.exit(f'cannot write analysis.csv: {exc}')

    order = sorted(rows, key=lambda r: (r['class'], r['T_vis']))
    hdr = ['sample', 'class', 'T_clear', 'T_vis', 'OD_blue', 'OD_green', 'OD_red', 'OD_far',
           'uv_edge_nm', 'rgb', 'nd_nm', 'fringe_amp', 'rep_diff', 'raw_scatter']
    print(' '.join(f'{h:>9s}' for h in hdr))
    for r in order:
        print(f"{r['sample']:>9s} {r['class']:>9s} " + ' '.join(
            f'{r[h]:9.2f}' if isinstance(r[h], (int, float)) else f'{str(r[h]):>9s}' for h in hdr[2:]))

    feats = np.array([[r['OD_blue'], r['OD_green'], r['OD_red']] for r in rows])
    Z = cluster.hierarchy.linkage(feats, method='ward')
    print('\nWard clusters in (OD_blue, OD_green, OD_red):')
    for kk in (3, 4, 5):
        lab = cluster.hierarchy.fcluster(Z, kk, criterion='maxclust')
        print(f'  k={kk}:')
        for c in sorted(set(lab)):
            grp = [r['sample'] for r, cl in zip(rows, lab, strict=True) if cl == c]
            print(f'    {c:2d} ({len(grp)}): ' + ', '.join(grp))

    # ---- figures -------------------------------------------------------
    codes = {'I': '#9aa5b1', 'II': '#d1495b', 'III': '#2e86ab', 'IV': '#e0a800'}

    fig, ax = plt.subplots(figsize=(12, 6.5))
    for r in rows:
        i = keys.index(r['sample'])
        ax.semilogy(wl, T[i], lw=1.1, color=codes[r['code']], alpha=0.55)
    for code in ['I', 'II', 'III', 'IV']:
        sel = [keys.index(r['sample']) for r in rows if r['code'] == code]
        if sel:
            ax.semilogy(wl, np.median(T[sel], axis=0), lw=2.6, color=codes[code],
                        label=f'class {code} (n={len(sel)})')
    ax.axvspan(W_GREEN[0], W_GREEN[1], color='green', alpha=0.07)
    ax.axvspan(W_RED[0], W_RED[1], color='red', alpha=0.07)
    ax.axvspan(W_FAR[0], W_FAR[1], color='orange', alpha=0.10)
    ax.set_ylim(1, 110)
    ax.set_xlabel('wavelength (nm)')
    ax.set_ylabel('T (%)')
    ax.set_title('26 films: class medians (thin lines = members); '
                 'shaded = green / red / far windows')
    ax.legend(fontsize=8)
    ax.grid(alpha=0.3, which='both')
    fig.savefig(OUT / 'classes.png', dpi=130, bbox_inches='tight')

    fig, axes = plt.subplots(1, 2, figsize=(14, 6))
    for r in rows:
        axes[0].scatter(r['OD_green'], r['OD_red'], s=150, color=r['rgb'], edgecolor='k', zorder=3)
        axes[0].annotate(r['sample'], (r['OD_green'], r['OD_red']), fontsize=7,
                         xytext=(4, 3), textcoords='offset points')
    axes[0].set_xlabel('OD green window 490-580 nm')
    axes[0].set_ylabel('OD red window 600-680 nm')
    axes[0].grid(alpha=0.3)
    axes[0].set_title('band strengths (chip colour = predicted hue)')

    for r in rows:
        axes[1].scatter(r['x'], r['y'], s=150, color=r['rgb'], edgecolor='k', zorder=3)
        axes[1].annotate(r['sample'], (r['x'], r['y']), fontsize=7, xytext=(4, 3),
                         textcoords='offset points')
    locus = np.arange(380, 701, 2.0)
    xb, yb, zb = cmf(locus)
    axes[1].plot(xb / (xb + yb + zb), yb / (xb + yb + zb), 'k-', lw=0.7)
    axes[1].set_xlabel('CIE x')
    axes[1].set_ylabel('CIE y')
    axes[1].set_title('predicted hue of transmitted light')
    axes[1].grid(alpha=0.3)
    fig.savefig(OUT / 'features.png', dpi=130, bbox_inches='tight')

    print('\nfigures ->', OUT)


if __name__ == '__main__':
    main()
