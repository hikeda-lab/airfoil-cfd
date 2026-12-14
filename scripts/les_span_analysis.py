"""
LES スパン方向解像度の比較解析（20 層 vs 40 層など）
=====================================================
使い方（計算と並行させるときは 1 コア・低優先度で）:
  nice -n 19 taskpolicy -c background env OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 \
      VTK_SMP_MAX_THREADS=1 uv run python scripts/les_span_analysis.py extract cases/runs/naca0012_les_a14
  uv run python scripts/les_span_analysis.py compare cases/runs/naca0012_les_a14 cases/runs/naca0012_les_a14_z40

extract: ケース 1 つから解析量を取り出し <case>/postProcessing/spanAnalysis/summary.npz に保存
  - スパン方向 2 点相関 R_uu(Δy), R_ww(Δy)（領域ごと、時間平均 UMean からの変動で評価）
  - 3 次元性指標: スパン方向変動エネルギー / 全変動エネルギー
  - 翼面 Cp（壁隣接セルの p、スパン平均・時間平均）と Cp のスパン方向ばらつき
  - Cl/Cd 時系列（forceCoeffs）
compare: 複数ケースの summary.npz と forceCoeffs を重ねた図を docs/figures/span_compare_*.png に出力

座標系（blockMesh+extrudeMesh 系）: x = 流れ方向(翼弦), y = スパン方向, z = 揚力方向。
翼型は回転させず、迎角は流入速度で与えている（翼弦は x=0〜1）。
"""
import argparse
import re
import sys
import time
from pathlib import Path

import numpy as np

U_INF, CHORD = 30.0, 1.0
T_FLOW = CHORD / U_INF
T_STAT = (0.6, 1.0)            # 統計区間（延長計算の過渡を除いた後半。20 層の結果に合わせる）
N_SNAP = 40                    # 統計に使う瞬時場の数（区間内で等間隔に選ぶ）

# 2 点相関を評価する領域 (x, z) の範囲 [c]
REGIONS = {
    "upper_aft":  dict(x=(0.5, 1.0), z=(0.03, 0.20), label="翼上面後半 (x=0.5–1.0c, z=0.03–0.2c)"),
    "near_wake":  dict(x=(1.05, 1.5), z=(-0.10, 0.30), label="近傍後流 (x=1.05–1.5c)"),
    "far_wake":   dict(x=(1.5, 2.5), z=(-0.20, 0.40), label="後流 (x=1.5–2.5c)"),
}

sys.path.insert(0, str(Path(__file__).resolve().parent))


# --------------------------------------------------------------------------- #
# OpenFOAM ascii の高速読み込み（pyvista を時刻ごとに通すと遅いので internalField だけ直接読む）
# --------------------------------------------------------------------------- #
def _list_body(text: str, start: int = 0):
    m = re.compile(r"\n(\d+)\s*\n\(\n").search(text, start)
    n = int(m.group(1))
    end = text.index("\n)\n", m.end() - 1)
    return n, text[m.end():end], end


def read_internal(path: Path, ncomp: int) -> np.ndarray:
    text = path.read_text()
    k = text.index("internalField")
    head = text[k:k + 120]
    if "uniform" in head and "nonuniform" not in head:
        raise ValueError(f"uniform field: {path}")
    n, body, _ = _list_body(text, k)
    if ncomp > 1:
        body = body.replace("(", " ").replace(")", " ")
    a = np.fromstring(body, sep=" ")
    return a.reshape(n, ncomp) if ncomp > 1 else a


def read_label_list(path: Path) -> np.ndarray:
    n, body, _ = _list_body(path.read_text())
    return np.fromstring(body, sep=" ", dtype=np.int64)[:n]


def cell_centres(case: Path) -> np.ndarray:
    import pyvista as pv
    (case / "case.foam").touch()
    r = pv.OpenFOAMReader(str(case / "case.foam"))
    r.disable_all_cell_arrays()
    r.disable_all_point_arrays()
    r.disable_all_patch_arrays()
    r.enable_patch_array("internalMesh")
    r.set_active_time_value(r.time_values[0])
    mesh = r.read()["internalMesh"]
    return np.asarray(mesh.cell_centers().points)


def time_dirs(case: Path):
    out = []
    for d in case.iterdir():
        try:
            out.append((float(d.name), d))
        except ValueError:
            pass
    return sorted(out)


def load_force_coeffs(case: Path) -> np.ndarray:
    """再開で分かれた forceCoeffs.dat を時刻順に結合（Time Cm Cd Cl）。"""
    base = case / "postProcessing/forceCoeffs"
    if not base.is_dir():
        return np.zeros((0, 4))
    chunks = []
    for d in sorted(base.iterdir(), key=lambda p: float(p.name)):
        rows = []
        for line in (d / "forceCoeffs.dat").read_text().splitlines():
            if line.strip() and not line.startswith("#"):
                try:
                    rows.append([float(x) for x in line.split()[:4]])
                except ValueError:
                    pass
        if rows:
            chunks.append(np.array(rows))
    out = []
    for i, c in enumerate(chunks):
        if i + 1 < len(chunks):
            c = c[c[:, 0] < chunks[i + 1][0, 0]]
        out.append(c)
    return np.vstack(out) if out else np.zeros((0, 4))


# --------------------------------------------------------------------------- #
# extract
# --------------------------------------------------------------------------- #
def build_columns(cc: np.ndarray):
    """押し出しメッシュのセルを (x,z) が同じ「スパン方向の列」にまとめる → (Ncol, Nspan) の添字配列。"""
    key = np.round(cc[:, [0, 2]], 7)
    _, inv, cnt = np.unique(key, axis=0, return_inverse=True, return_counts=True)
    nspan = int(np.bincount(cnt).argmax())
    if not np.all(cnt == nspan):
        raise RuntimeError(f"列ごとのセル数が揃いません: {np.unique(cnt)}")
    order = np.lexsort((cc[:, 1], inv))           # 列番号 → y の順
    cols = order.reshape(-1, nspan)
    xz = cc[cols[:, 0]][:, [0, 2]]
    dy = np.median(np.diff(cc[cols[0], 1]))
    return cols, xz, nspan, abs(dy)


def wall_cells(case: Path) -> np.ndarray:
    b = (case / "constant/polyMesh/boundary").read_text()
    m = re.search(r"aerofoil\s*\{[^}]*?nFaces\s+(\d+);\s*startFace\s+(\d+);", b)
    nf, sf = int(m.group(1)), int(m.group(2))
    owner = read_label_list(case / "constant/polyMesh/owner")
    return owner[sf:sf + nf]


def spanwise_corr(f: np.ndarray) -> np.ndarray:
    """f: (Ncol, Nspan) のスパン方向変動。周期境界なので循環相関を FFT で。→ (Nspan//2+1,)"""
    F = np.fft.rfft(f, axis=1)
    r = np.fft.irfft(F * np.conj(F), n=f.shape[1], axis=1)   # 各列の自己相関（未正規化）
    return r[:, : f.shape[1] // 2 + 1]


def extract(case: Path, n_snap: int = N_SNAP):
    t0 = time.time()
    case = case.resolve()
    cc = cell_centres(case)
    cols, xz, nspan, dy = build_columns(cc)
    print(f"[{case.name}] cells={len(cc)} columns={len(cols)} nspan={nspan} Δy={dy:.4f}  ({time.time()-t0:.0f}s)")

    masks = {k: (xz[:, 0] >= r["x"][0]) & (xz[:, 0] <= r["x"][1]) & (xz[:, 1] >= r["z"][0]) & (xz[:, 1] <= r["z"][1])
             for k, r in REGIONS.items()}
    wc = wall_cells(case)
    # 壁隣接セル → 列（スパン平均用）
    col_of = np.empty(len(cc), dtype=np.int64)
    col_of[cols] = np.arange(len(cols))[:, None]
    wcols = np.unique(col_of[wc])
    wxz = xz[wcols]

    times = [(t, d) for t, d in time_dirs(case) if T_STAT[0] <= t <= T_STAT[1] and (d / "U").exists()]
    if not times:
        raise SystemExit(f"{case}: 統計区間 {T_STAT} に時刻ディレクトリがありません")
    idx = np.unique(np.linspace(0, len(times) - 1, min(n_snap, len(times))).round().astype(int))
    times = [times[i] for i in idx]

    acc = {k: dict(Ruu=0, Rww=0, e_span=0.0, e_tot=0.0) for k in REGIONS}
    cp_sum = np.zeros(len(wcols)); cp_sq = np.zeros(len(wcols)); cp_spanvar = np.zeros(len(wcols))
    # 全変動エネルギー用に時間平均を先に求める必要があるので、2 パスを避けて UMean（最終時刻）を使う
    umean_t, umean_d = [x for x in time_dirs(case) if (x[1] / "UMean").exists()][-1]
    Umean = read_internal(umean_d / "UMean", 3)

    for i, (t, d) in enumerate(times):
        U = read_internal(d / "U", 3)
        p = read_internal(d / "p", 1)
        for k, m in masks.items():
            c = cols[m]
            for comp, key in ((0, "Ruu"), (2, "Rww")):
                # 時間平均（UMean）からの変動。スパン平均からの変動で定義すると周期境界では
                # 全ずれ幅の和が恒等的に 0 になり、L/2 側が強制的に負になるので使わない
                fs = U[c, comp] - Umean[c, comp]
                acc[k][key] = acc[k][key] + spanwise_corr(fs).sum(axis=0)
            up = U[c] - Umean[c]                                  # 時間平均からの全変動
            us = U[c] - U[c].mean(axis=1, keepdims=True)          # スパン方向の変動
            acc[k]["e_tot"] += float((up ** 2).sum())
            acc[k]["e_span"] += float((us ** 2).sum())
        pw = p[cols[wcols]]                                       # (Nwcol, Nspan)
        cpw = pw / (0.5 * U_INF ** 2)
        cp_sum += cpw.mean(axis=1)
        cp_sq += cpw.mean(axis=1) ** 2
        cp_spanvar += cpw.var(axis=1)
        print(f"  snap {i+1}/{len(times)} t={t:.4f}  ({time.time()-t0:.0f}s)", flush=True)

    n = len(times)
    lags = np.arange(nspan // 2 + 1) * dy
    out = dict(case=str(case), nspan=nspan, dy=dy, lags=lags, times=np.array([t for t, _ in times]),
               wall_x=wxz[:, 0], wall_z=wxz[:, 1], cp_mean=cp_sum / n,
               cp_tstd=np.sqrt(np.maximum(cp_sq / n - (cp_sum / n) ** 2, 0)),
               cp_spanstd=np.sqrt(cp_spanvar / n), umean_time=umean_t)
    for k in REGIONS:
        for key in ("Ruu", "Rww"):
            r = acc[k][key]
            out[f"{k}_{key}"] = r / r[0] if r[0] > 0 else r
        out[f"{k}_span_frac"] = acc[k]["e_span"] / acc[k]["e_tot"] if acc[k]["e_tot"] > 0 else np.nan
    dst = case / "postProcessing/spanAnalysis"
    dst.mkdir(parents=True, exist_ok=True)
    np.savez(dst / "summary.npz", **out)
    print(f"saved {dst/'summary.npz'}  ({time.time()-t0:.0f}s)")
    for k in REGIONS:
        R = out[f"{k}_Ruu"]
        print(f"  {k:10s} span_frac={out[k+'_span_frac']:.3f}  Ruu(L/2)={R[-1]:+.3f}  Rww(L/2)={out[k+'_Rww'][-1]:+.3f}")


# --------------------------------------------------------------------------- #
# compare
# --------------------------------------------------------------------------- #
PALETTE = ["#2a78d6", "#eb6834", "#1baf7a", "#eda100"]   # categorical slots 1–4（固定順）
INK2, GRID = "#52514e", "#e4e3df"


def _style(ax):
    ax.grid(color=GRID, lw=0.6)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)


def compare(cases, outdir=Path("docs/figures")):
    import matplotlib.font_manager as fm
    import matplotlib.pyplot as plt
    fm.fontManager.addfont(str(Path.home() / "Library/Fonts/NotoSansCJKjp-Regular.otf"))
    plt.rcParams["font.family"] = "Noto Sans CJK JP"
    plt.rcParams["axes.unicode_minus"] = False
    outdir.mkdir(parents=True, exist_ok=True)

    labels, summ, forces = [], [], []
    for c in cases:
        c = Path(c)
        f = c / "postProcessing/spanAnalysis/summary.npz"
        s = dict(np.load(f, allow_pickle=True)) if f.exists() else None
        fc = load_force_coeffs(c)
        if s is not None:
            nspan = int(s["nspan"])
        else:   # 未抽出（計算中など）は押し出し層数から
            m = re.search(r"nLayers\s+(\d+);", (c / "system/extrudeMeshDict").read_text())
            nspan = int(m.group(1)) if m else None
        labels.append(f"{nspan} 層 (Δz={0.5/nspan:.4f}c)" if nspan else c.name)
        summ.append(s); forces.append(fc)

    # 1) Cl/Cd 時系列
    fig, axes = plt.subplots(2, 1, figsize=(10, 6), sharex=True)
    for i, (lab, fc) in enumerate(zip(labels, forces)):
        if len(fc) == 0:
            continue
        axes[0].plot(fc[:, 0], fc[:, 3], color=PALETTE[i], lw=1.0, label=lab)
        axes[1].plot(fc[:, 0], fc[:, 2], color=PALETTE[i], lw=1.0, label=lab)
    axes[0].set_ylabel("Cl"); axes[1].set_ylabel("Cd"); axes[1].set_xlabel("t [s]")
    axes[0].legend(frameon=False, loc="lower right")
    axes[0].set_title("スパン方向解像度の比較 — Cl・Cd 時間履歴（NACA0012 LES α=14°）", fontsize=11)
    for ax in axes:
        _style(ax)
    fig.tight_layout(); fig.savefig(outdir / "span_compare_forces.png", dpi=150); plt.close(fig)

    have = [(lab, s, i) for i, (lab, s) in enumerate(zip(labels, summ)) if s is not None]
    if not have:
        print("summary.npz がないので力の図だけ出力"); return

    # 2) スパン方向 2 点相関
    fig, axes = plt.subplots(2, len(REGIONS), figsize=(13, 6.4), sharex=True, sharey=True)
    for j, (k, reg) in enumerate(REGIONS.items()):
        for row, key, name in ((0, "Ruu", "R_uu"), (1, "Rww", "R_ww")):
            ax = axes[row, j]
            for lab, s, i in have:
                ax.plot(s["lags"] / CHORD, s[f"{k}_{key}"], color=PALETTE[i], lw=2, marker="o", ms=4,
                        label=f"{lab}  E_span/E={float(s[k+'_span_frac']):.2f}" if row == 0 else lab)
            ax.axhline(0, color=INK2, lw=0.8)
            ax.set_ylim(-0.8, 1.05)
            if row == 0:
                ax.set_title(reg["label"], fontsize=10)
                ax.legend(frameon=False, fontsize=8, loc="lower left")
            if j == 0:
                ax.set_ylabel(f"${name[0]}_{{{name[2:]}}}(\\Delta y)$")
            if row == 1:
                ax.set_xlabel("Δy / c（スパン幅 0.5c の半分まで）")
            _style(ax)
    fig.suptitle("スパン方向 2 点相関（時間平均からの変動, t=0.6–1.0 s）: L/2 で 0 付近まで落ちればスパン幅は十分", fontsize=11)
    fig.tight_layout(); fig.savefig(outdir / "span_compare_correlation.png", dpi=150); plt.close(fig)

    # 3) Cp 分布（スパン平均・時間平均）とスパン方向ばらつき
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.6))
    for lab, s, i in have:
        x, z, cp = s["wall_x"], s["wall_z"], s["cp_mean"]
        for side, sel in (("上面", z >= 0), ("下面", z < 0)):
            o = np.argsort(x[sel])
            axes[0].plot(x[sel][o], cp[sel][o], color=PALETTE[i], lw=1.5,
                         ls="-" if side == "上面" else "--", label=f"{lab} {side}")
            axes[1].plot(x[sel][o], s["cp_spanstd"][sel][o], color=PALETTE[i], lw=1.5,
                         ls="-" if side == "上面" else "--", label=f"{lab} {side}")
    axes[0].invert_yaxis(); axes[0].set_xlabel("x/c"); axes[0].set_ylabel("Cp（t=0.6–1.0 s 平均）")
    axes[1].set_xlabel("x/c"); axes[1].set_ylabel("Cp のスパン方向標準偏差（瞬時、時間平均）")
    axes[0].legend(frameon=False, fontsize=8); axes[1].legend(frameon=False, fontsize=8)
    axes[0].set_title("翼面 Cp 分布", fontsize=11); axes[1].set_title("Cp のスパン方向ばらつき（3 次元性）", fontsize=11)
    for ax in axes:
        _style(ax)
    fig.tight_layout(); fig.savefig(outdir / "span_compare_cp.png", dpi=150); plt.close(fig)
    print("saved docs/figures/span_compare_{forces,correlation,cp}.png")


TOP_Z = 0.10          # 上から見た断面の高さ z/c（翼上面後半の剥離せん断層付近）
BOX = dict(x=(-0.2, 2.5), z=(-0.5, 0.7))


def phase_times(case: Path):
    """統計区間内で Cl が最大・最小の時刻に最も近い書き出し時刻（位相をそろえて比較するため）。"""
    fc = load_force_coeffs(case)
    m = (fc[:, 0] >= T_STAT[0]) & (fc[:, 0] <= T_STAT[1])
    t, cl = fc[m, 0], fc[m, 3]
    written = np.array([tt for tt, d in time_dirs(case) if (d / "U").exists() and tt > 0])
    out = {}
    for name, tt in (("Cl 最大（付着側）", t[np.argmax(cl)]), ("Cl 最小（剥離側）", t[np.argmin(cl)])):
        tw = written[np.argmin(abs(written - tt))]
        out[name] = (tw, float(np.interp(tw, t, cl)))
    return out


def _read_box(case: Path, tval: float):
    import pyvista as pv
    (case / "case.foam").touch()
    r = pv.OpenFOAMReader(str(case / "case.foam"))
    r.disable_all_patch_arrays(); r.enable_patch_array("internalMesh")
    r.disable_all_cell_arrays(); r.enable_cell_array("U")
    r.set_active_time_value(min(r.time_values, key=lambda v: abs(v - tval)))
    mesh = r.read()["internalMesh"]
    b = mesh.bounds
    return mesh.clip_box((BOX["x"][0], BOX["x"][1], b[2], b[3], BOX["z"][0], BOX["z"][1]), invert=False)


def snapshots(cases, outdir=Path("docs/figures")):
    """Cl 最大・最小の位相で、上から見た u（z=TOP_Z 断面）とスパン中央の ω_y を並べる。"""
    import matplotlib.font_manager as fm
    import matplotlib.pyplot as plt
    from matplotlib.tri import Triangulation
    fm.fontManager.addfont(str(Path.home() / "Library/Fonts/NotoSansCJKjp-Regular.otf"))
    plt.rcParams["font.family"] = "Noto Sans CJK JP"
    plt.rcParams["axes.unicode_minus"] = False
    from airfoil_cfd import geometry
    up, lo = geometry.naca4("0012", 200, CHORD)

    cases = [Path(c) for c in cases]
    phases = [phase_times(c) for c in cases]
    pnames = list(phases[0])
    top = {}; side = {}
    for ci, c in enumerate(cases):
        for pn in pnames:
            tw, clv = phases[ci][pn]
            t0 = time.time()
            box = _read_box(c, tw)
            pt = box.cell_data_to_point_data()
            s = pt.slice(normal="z", origin=(0, 0, TOP_Z))
            top[ci, pn] = (s.points[:, 0], s.points[:, 1], s["U"][:, 0] / U_INF, tw, clv)
            d = pt.compute_derivative(scalars="U", vorticity=True)
            ymid = 0.5 * (box.bounds[2] + box.bounds[3])
            s2 = d.slice(normal="y", origin=(0, ymid, 0))
            side[ci, pn] = (s2.points[:, 0], s2.points[:, 2], s2["vorticity"][:, 1] * CHORD / U_INF, tw, clv)
            print(f"  {c.name} {pn} t={tw:.4f} Cl={clv:.2f} ({time.time()-t0:.0f}s)", flush=True)

    def lab(c):
        m = re.search(r"nLayers\s+(\d+);", (c / "system/extrudeMeshDict").read_text())
        return f"{m.group(1)} 層" if m else c.name

    # 上から見た図（x–y 平面, z=TOP_Z）
    fig, axes = plt.subplots(len(cases), len(pnames), figsize=(13, 2.6 * len(cases) + 0.8), squeeze=False)
    for ci, c in enumerate(cases):
        for pj, pn in enumerate(pnames):
            x, y, u, tw, clv = top[ci, pn]
            ax = axes[ci, pj]
            m = (x >= 0) & (x <= 2.5)
            tri = Triangulation(x[m], y[m])
            im = ax.tripcolor(tri, u[m], cmap="RdBu_r", vmin=-1.2, vmax=1.2, shading="gouraud", rasterized=True)
            ax.set_aspect("equal"); ax.set_xlim(0, 2.5)
            ax.set_title(f"{lab(c)} — {pn}  t={tw:.3f} s, Cl={clv:.2f}", fontsize=10)
            ax.set_ylabel("y/c（スパン）"); ax.set_xlabel("x/c")
    fig.colorbar(im, ax=axes, shrink=0.8, label="u / U∞")
    fig.suptitle(f"上から見た流れ方向速度（z = {TOP_Z}c 断面）— 青は逆流", fontsize=11)
    fig.savefig(outdir / "span_compare_topview_u.png", dpi=150, bbox_inches="tight"); plt.close(fig)

    # 横から見た図（スパン中央の x–z 断面, ω_y）
    fig, axes = plt.subplots(len(cases), len(pnames), figsize=(13, 3.2 * len(cases) + 0.8), squeeze=False)
    for ci, c in enumerate(cases):
        for pj, pn in enumerate(pnames):
            x, z, w, tw, clv = side[ci, pn]
            ax = axes[ci, pj]
            m = (x >= -0.2) & (x <= 2.5) & (z >= -0.4) & (z <= 0.6)
            tri = Triangulation(x[m], z[m])
            im = ax.tripcolor(tri, w[m], cmap="RdBu_r", vmin=-20, vmax=20, shading="gouraud", rasterized=True)
            ax.fill(np.r_[up[:, 0], lo[::-1, 0]], np.r_[up[:, 1], lo[::-1, 1]], color="#52514e", zorder=3)
            ax.set_aspect("equal"); ax.set_xlim(-0.2, 2.5); ax.set_ylim(-0.4, 0.6)
            ax.set_title(f"{lab(c)} — {pn}  t={tw:.3f} s, Cl={clv:.2f}", fontsize=10)
            ax.set_ylabel("z/c"); ax.set_xlabel("x/c")
    fig.colorbar(im, ax=axes, shrink=0.8, label="ω_y c / U∞（スパン方向渦度）")
    fig.suptitle("スパン中央断面の渦度（流入は左から α=14°）", fontsize=11)
    fig.savefig(outdir / "span_compare_side_vorticity.png", dpi=150, bbox_inches="tight"); plt.close(fig)
    print("saved docs/figures/span_compare_{topview_u,side_vorticity}.png")


def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    e = sub.add_parser("extract"); e.add_argument("case"); e.add_argument("--n-snap", type=int, default=N_SNAP)
    c = sub.add_parser("compare"); c.add_argument("cases", nargs="+")
    s = sub.add_parser("snapshots"); s.add_argument("cases", nargs="+")
    a = ap.parse_args()
    if a.cmd == "extract":
        extract(Path(a.case), a.n_snap)
    elif a.cmd == "compare":
        compare(a.cases)
    else:
        snapshots(a.cases)


if __name__ == "__main__":
    main()
