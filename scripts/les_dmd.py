"""
LES スパン平均速度場の DMD（Dynamic Mode Decomposition）
========================================================
使い方:
  uv run python scripts/les_dmd.py extract cases/runs/naca0012_les_a14      # スナップショット行列を作る
  uv run python scripts/les_dmd.py analyze cases/runs/naca0012_les_a14 cases/runs/naca0012_les_a14_z40

extract: t=T_WIN の書き出し時刻ごとに U をスパン方向に平均し、解析領域 BOX の (u, w) を集めて
         <case>/postProcessing/dmd/snapshots.npz に保存（数十 MB）。
analyze: 3 ms 等間隔に時間補間 → 時間平均を引く → 面積重み付き exact DMD（SVD ランク打ち切り）。
         周波数・減衰率・振幅を表と図（docs/figures/dmd_*.png）に出し、ランク・時間窓の感度も確認する。

座標系: x = 流れ方向(翼弦), y = スパン方向, z = 揚力方向（翼型は回転させず迎角は流入で与える）。
"""
import argparse
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from les_span_analysis import (CHORD, PALETTE, U_INF, INK2, _style, build_columns,   # noqa: E402
                               cell_centres, load_force_coeffs, read_internal, time_dirs)

T_WIN = (0.2, 1.0)            # 平均場の統計開始（fieldAverage timeStart=0.2）以降
DT = 3e-3                     # 等間隔化の刻み（書き出し間隔の中央値 ≈3 ms）
BOX = dict(x=(-0.2, 2.5), z=(-0.5, 0.7))
ENERGY = 0.995                # SVD ランクを決める累積エネルギー
R_MAX = 60
BANDS = {"低周波（失速振動）": (1.0, 6.0), "渦放出": (20.0, 45.0)}


# --------------------------------------------------------------------------- #
def extract(case: Path):
    import pyvista as pv
    t0 = time.time()
    case = case.resolve()
    cc = cell_centres(case)
    cols, xz, nspan, _ = build_columns(cc)
    m = (xz[:, 0] >= BOX["x"][0]) & (xz[:, 0] <= BOX["x"][1]) & (xz[:, 1] >= BOX["z"][0]) & (xz[:, 1] <= BOX["z"][1])
    cols, xz = cols[m], xz[m]
    # 2D セル面積（スパン方向の列でセル体積を合計し、スパン幅で割る）→ DMD の重み
    r = pv.OpenFOAMReader(str(case / "case.foam"))
    r.disable_all_patch_arrays(); r.enable_patch_array("internalMesh"); r.disable_all_cell_arrays()
    mesh = r.read()["internalMesh"].compute_cell_sizes(length=False, area=False, volume=True)
    vol = np.asarray(mesh.cell_data["Volume"])
    span = cc[:, 1].max() - cc[:, 1].min()
    area = vol[cols].sum(axis=1) / (span * nspan / (nspan - 1))

    times = [(t, d) for t, d in time_dirs(case) if T_WIN[0] <= t <= T_WIN[1] and (d / "U").exists()]
    X = np.empty((2 * len(cols), len(times)), dtype=np.float32)
    for k, (t, d) in enumerate(times):
        U = read_internal(d / "U", 3)
        Um = U[cols].mean(axis=1)                    # スパン平均
        X[:, k] = np.r_[Um[:, 0], Um[:, 2]]
        if k % 50 == 0:
            print(f"  {k+1}/{len(times)} t={t:.4f} ({time.time()-t0:.0f}s)", flush=True)
    dst = case / "postProcessing/dmd"
    dst.mkdir(parents=True, exist_ok=True)
    np.savez(dst / "snapshots.npz", X=X, t=np.array([t for t, _ in times]), xz=xz, area=area, nspan=nspan)
    print(f"saved {dst/'snapshots.npz'}  {X.shape}  ({time.time()-t0:.0f}s)")


# --------------------------------------------------------------------------- #
def resample(X, t, dt=DT, win=None):
    """不等間隔の書き出しを線形補間で等間隔に。"""
    lo, hi = (t[0], t[-1]) if win is None else (max(win[0], t[0]), min(win[1], t[-1]))
    tg = np.arange(lo, hi + 1e-12, dt)
    i = np.clip(np.searchsorted(t, tg) - 1, 0, len(t) - 2)
    w = (tg - t[i]) / (t[i + 1] - t[i])
    return X[:, i] * (1 - w) + X[:, i + 1] * w, tg


def dmd(X, dt, weights, energy=ENERGY, r=None):
    """面積重み付き exact DMD。X は時間平均を引いた (n, m)。"""
    Xw = X * weights[:, None]
    X1, X2 = Xw[:, :-1], Xw[:, 1:]
    U, S, Vh = np.linalg.svd(X1, full_matrices=False)
    if r is None:
        r = int(np.searchsorted(np.cumsum(S ** 2) / np.sum(S ** 2), energy) + 1)
    r = min(r, R_MAX, len(S))
    Ur, Sr, Vr = U[:, :r], S[:r], Vh[:r].conj().T
    Atil = Ur.conj().T @ X2 @ Vr / Sr
    lam, W = np.linalg.eig(Atil)
    Phi = X2 @ Vr / Sr @ W
    Phi /= np.linalg.norm(Phi, axis=0)
    b = np.linalg.lstsq(Phi, Xw[:, 0], rcond=None)[0]
    omega = np.log(lam.astype(complex)) / dt
    m = X.shape[1]
    # 時間窓全体で積分したエネルギー（減衰の大きいモードを過大評価しない）
    k = np.arange(m)
    energy_t = np.abs(b) ** 2 * (np.abs(lam)[:, None] ** (2 * k)).sum(axis=1)
    return dict(lam=lam, f=omega.imag / (2 * np.pi), growth=omega.real, b=b, Phi=Phi / weights[:, None],
                E=energy_t, r=r, sv=S)


def dominant(res, band):
    m = (res["f"] >= band[0]) & (res["f"] <= band[1])
    if not m.any():
        return None
    j = np.flatnonzero(m)[np.argmax(res["E"][m])]
    return j


def analyze(cases, outdir=Path("docs/figures")):
    import matplotlib.font_manager as fm
    import matplotlib.pyplot as plt
    from matplotlib.tri import Triangulation
    from scipy.signal import welch
    fm.fontManager.addfont(str(Path.home() / "Library/Fonts/NotoSansCJKjp-Regular.otf"))
    plt.rcParams["font.family"] = "Noto Sans CJK JP"
    plt.rcParams["axes.unicode_minus"] = False
    from airfoil_cfd import geometry
    up, lo = geometry.naca4("0012", 200, CHORD)

    runs = []
    for c in map(Path, cases):
        d = np.load(c / "postProcessing/dmd/snapshots.npz")
        X, t, xz, area = d["X"].astype(np.float64), d["t"], d["xz"], d["area"]
        lab = f"{int(d['nspan'])} 層"
        Xg, tg = resample(X, t)
        Xm = Xg - Xg.mean(axis=1, keepdims=True)
        w = np.sqrt(np.r_[area, area])
        res = dmd(Xm, DT, w)
        runs.append(dict(case=c, lab=lab, xz=xz, res=res, X=X, t=t, w=w, n=len(area)))

        print(f"\n== {lab}  snapshots={Xg.shape[1]} (Δt={DT*1e3:.0f} ms, {tg[0]:.3f}–{tg[-1]:.3f} s)  rank={res['r']}")
        pos = res["f"] >= 0
        order = np.argsort(-res["E"] * pos)[: 12]
        print("   f[Hz]   St_c=fc/U   growth[1/s]   |λ|     energy share")
        Etot = res["E"][pos].sum()
        for j in order:
            if res["f"][j] < 0:
                continue
            print(f"  {res['f'][j]:7.2f}   {res['f'][j]*CHORD/U_INF:8.3f}   {res['growth'][j]:10.2f}   {abs(res['lam'][j]):.4f}   {res['E'][j]/Etot:6.1%}")
        # 感度: ランク・時間窓を変えて帯域ごとの卓越周波数がぶれないか
        for name, band in BANDS.items():
            vals = []
            for win in [(0.2, 1.0), (0.4, 1.0), (0.2, 0.8)]:
                Xs, _ = resample(X, t, win=win)
                Xs -= Xs.mean(axis=1, keepdims=True)
                for r in (20, 40, 60):
                    rr = dmd(Xs, DT, w, r=r)
                    j = dominant(rr, band)
                    if j is not None:
                        vals.append(rr["f"][j])
            vals = np.array(vals)
            print(f"  感度 {name}: f = {np.median(vals):.2f} Hz（範囲 {vals.min():.2f}–{vals.max():.2f}, n={len(vals)}）")

    # 図1: DMD スペクトル・固有値・Cl の PSD
    fig = plt.figure(figsize=(13, 8.5))
    ax1 = fig.add_subplot(2, 2, (1, 2)); ax2 = fig.add_subplot(2, 2, 3); ax3 = fig.add_subplot(2, 2, 4)
    for i, R in enumerate(runs):
        res = R["res"]; pos = res["f"] >= 0
        E = res["E"][pos] / res["E"][pos].sum()
        ml, sl, bl = ax1.stem(res["f"][pos], E, linefmt=PALETTE[i], markerfmt="o", basefmt=" ", label=R["lab"])
        ml.set_color(PALETTE[i]); ml.set_markersize(5); sl.set_linewidth(1.5)
        th = np.linspace(0, 2 * np.pi, 200)
        ax2.plot(np.cos(th), np.sin(th), color=INK2, lw=0.8)
        ax2.scatter(res["lam"].real, res["lam"].imag, s=18, color=PALETTE[i], label=R["lab"], zorder=3)
        fc = load_force_coeffs(R["case"])
        m = (fc[:, 0] >= T_WIN[0]) & (fc[:, 0] <= T_WIN[1])
        tt = np.arange(fc[m, 0][0], fc[m, 0][-1], 1e-3)
        cl = np.interp(tt, fc[m, 0], fc[m, 3])
        f, P = welch(cl - cl.mean(), fs=1e3, nperseg=len(tt), window="hann")
        ax3.semilogy(f, P, color=PALETTE[i], lw=1.5, label=R["lab"])
    ax1.set_xlim(0, 80); ax1.set_yscale("log"); ax1.set_ylim(1e-4, 1)
    ax1.set_xlabel("周波数 f [Hz]"); ax1.set_ylabel("モードのエネルギー割合（時間窓で積分）")
    sec = ax1.secondary_xaxis("top", functions=(lambda f: f * CHORD / U_INF, lambda s: s * U_INF / CHORD))
    sec.set_xlabel("St_c = f c / U∞")
    ax1.legend(frameon=False); ax1.set_title("DMD スペクトル（スパン平均 u, w、t=0.2–1.0 s、時間平均を除去）", fontsize=11)
    ax2.set_aspect("equal"); ax2.set_xlim(0.7, 1.05); ax2.set_ylim(-0.05, 0.7)
    ax2.set_xlabel("Re λ"); ax2.set_ylabel("Im λ"); ax2.set_title("DMD 固有値（単位円の内側ほど減衰）", fontsize=11); ax2.legend(frameon=False)
    ax3.set_xlim(0, 80); ax3.set_xlabel("周波数 f [Hz]"); ax3.set_ylabel("Cl の PSD")
    ax3.set_title("参考: Cl のパワースペクトル（同じ時間窓）", fontsize=11); ax3.legend(frameon=False)
    for ax in (ax1, ax2, ax3):
        _style(ax)
    fig.tight_layout(); fig.savefig(outdir / "dmd_spectrum.png", dpi=150); plt.close(fig)

    # 図2: 各帯域の卓越モード形状（u 成分の実部）
    fig, axes = plt.subplots(len(runs), len(BANDS), figsize=(13, 3.3 * len(runs) + 0.6), squeeze=False)
    for i, R in enumerate(runs):
        res, n, xz = R["res"], R["n"], R["xz"]
        tri = Triangulation(xz[:, 0], xz[:, 1])
        for j, (name, band) in enumerate(BANDS.items()):
            ax = axes[i, j]
            k = dominant(res, band)
            if k is None:
                ax.set_axis_off(); continue
            phi = res["Phi"][:n, k]
            phi = phi * np.exp(-1j * np.angle(phi[np.argmax(abs(phi))]))     # 最大点で位相をそろえる
            v = phi.real / np.abs(phi).max()
            ax.tripcolor(tri, v, cmap="RdBu_r", vmin=-1, vmax=1, shading="gouraud", rasterized=True)
            ax.fill(np.r_[up[:, 0], lo[::-1, 0]], np.r_[up[:, 1], lo[::-1, 1]], color=INK2, zorder=3)
            ax.set_aspect("equal"); ax.set_xlim(-0.2, 2.5); ax.set_ylim(-0.4, 0.6)
            f = res["f"][k]
            ax.set_title(f"{R['lab']} — {name}: f={f:.1f} Hz (St_c={f*CHORD/U_INF:.3f}), 減衰 {res['growth'][k]:.1f} 1/s", fontsize=10)
            ax.set_xlabel("x/c"); ax.set_ylabel("z/c")
    fig.suptitle("DMD モード形状（流れ方向速度 u の実部、最大値で正規化）", fontsize=11)
    fig.tight_layout(); fig.savefig(outdir / "dmd_modes.png", dpi=150); plt.close(fig)
    print("\nsaved docs/figures/dmd_spectrum.png, dmd_modes.png")


def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    e = sub.add_parser("extract"); e.add_argument("case")
    a = sub.add_parser("analyze"); a.add_argument("cases", nargs="+")
    args = ap.parse_args()
    if args.cmd == "extract":
        extract(Path(args.case))
    else:
        analyze(args.cases)


if __name__ == "__main__":
    main()
