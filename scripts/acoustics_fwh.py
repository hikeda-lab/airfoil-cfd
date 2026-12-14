"""
FW-H（Farassat 1A 荷重音）とコンパクト Curle の比較（翼面圧力 t=1.0–2.0 s）
==========================================================================
使い方:
  uv run python scripts/acoustics_fwh.py cases/runs/naca0012_les_a14

入力:
  postProcessing/aerofoilSurface/<t>/aerofoil.xy  — 翼面各面の運動学的圧力（4 kHz, raw 形式）
  constant/polyMesh                                — aerofoil パッチの面積・法線
  postProcessing/forceCoeffs                        — コンパクト Curle 用の力
初回に面圧力を postProcessing/aerofoilSurface.npz にまとめる（2 回目以降はそれを読む）。

比較する 4 通り（観測点はすべて翼弦中央から θ=90°, r=1 m、スパン 0.5 m 分）:
  1. コンパクト Curle（forceCoeffs の全力、静止媒質、遠方場項）           … acoustics_compare.py と同じ
  2. コンパクト Curle（翼面圧力を積分した圧力抗力・揚力、遠方場項）       … 1 との差 = 粘性力の寄与
  3. FW-H 遠方場項、u=0（各面の距離・遅れを個別に扱う）                   … 2 との差 = 非コンパクト性
  4. FW-H 全項、一様流 u_inf（対流効果・近接場項を含む）                  … 実距離 1 m での圧力変動

生成物:
  docs/figures/acoustics_fwh.png — スペクトル・1/3 オクターブ・指向性・圧力揚力の検算
  標準出力                        — OASPL / A 特性 / 帯域別レベル / 卓越周波数
"""
import re
import sys
from pathlib import Path

import numpy as np
from scipy.signal import welch

sys.path.insert(0, str(Path(__file__).resolve().parent))
from acoustics_compare import BANDS, a_weight, third_octave            # noqa: E402
from les_span_analysis import INK2, PALETTE, _style, load_force_coeffs   # noqa: E402
from airfoil_cfd.acoustics import P_REF, compact_curle, fwh_loading     # noqa: E402

RHO, U_MAG, CHORD = 1.225, 30.0, 1.0
T_WIN = (1.0, 2.0)
R_OBS = 1.0
CENTER = np.array([0.5, 0.0, 0.0])


def observer(theta_deg):
    th = np.radians(theta_deg)          # 流れ方向 (+x) から揚力側 (+z) へ測る
    return CENTER + R_OBS * np.array([np.cos(th), 0.0, np.sin(th)])


def _foam_list(path: Path):
    """OpenFOAM ascii リスト（points / faces）の各要素の行を返す。"""
    lines = path.read_text().splitlines()
    i = next(k for k, l in enumerate(lines) if l.strip().isdigit())
    n = int(lines[i])
    return lines[i + 2:i + 2 + n]


def load_patch(case: Path, patch="aerofoil"):
    """パッチの面中心・面積・外向き単位法線（物体→流体）。OpenFOAM の境界面法線は領域の外＝物体の中を向く。"""
    bnd = (case / "constant/polyMesh/boundary").read_text()
    blk = re.search(rf"\b{patch}\s*\{{([^}}]*)\}}", bnd).group(1)
    n = int(re.search(r"nFaces\s+(\d+);", blk).group(1))
    s = int(re.search(r"startFace\s+(\d+);", blk).group(1))
    pts = np.array([l.strip("()").split() for l in _foam_list(case / "constant/polyMesh/points")], float)
    faces = [[int(v) for v in l[l.index("(") + 1:-1].split()] for l in _foam_list(case / "constant/polyMesh/faces")[s:s + n]]
    centers = np.array([pts[f].mean(axis=0) for f in faces])
    sf = np.array([0.5 * np.sum([np.cross(pts[f[k]] - centers[i], pts[f[(k + 1) % len(f)]] - centers[i])
                                 for k in range(len(f))], axis=0) for i, f in enumerate(faces)])
    areas = np.linalg.norm(sf, axis=1)
    return centers, -sf / areas[:, None], areas


def load_surface(case: Path):
    """(time, p_kinematic (nt,nf), face_centers)。再開で重なった時刻は後のものを使う（同じ時刻のディレクトリは上書き済み）。"""
    cache = case / "postProcessing/aerofoilSurface.npz"
    if cache.exists():
        z = np.load(cache)
        return z["t"], z["p"], z["xyz"]
    dirs = sorted((case / "postProcessing/aerofoilSurface").iterdir(), key=lambda d: float(d.name))
    t, p = [], []
    for d in dirs:
        a = np.loadtxt(d / "aerofoil.xy")
        if not t:
            xyz = a[:, :3]
        t.append(float(d.name)); p.append(a[:, 3])
        if len(t) % 500 == 0:
            print(f"  read {len(t)}/{len(dirs)}", flush=True)
    t, p = np.array(t), np.array(p)
    np.savez(cache, t=t, p=p, xyz=xyz)
    return t, p, xyz


def spectrum(t, p):
    dt = t[1] - t[0]
    p = p - p.mean()
    f, psd = welch(p, fs=1 / dt, nperseg=len(p) // 2, window="hann")
    oaspl = 10 * np.log10(np.trapezoid(psd, f) / P_REF**2)
    oasplA = 10 * np.log10(np.trapezoid(psd * 10 ** (a_weight(np.maximum(f, 1e-3)) / 10), f) / P_REF**2)
    return f, psd, oaspl, oasplA


def main(case):
    import matplotlib.font_manager as fm
    import matplotlib.pyplot as plt
    fm.fontManager.addfont(str(Path.home() / "Library/Fonts/NotoSansCJKjp-Regular.otf"))
    plt.rcParams["font.family"] = "Noto Sans CJK JP"
    plt.rcParams["axes.unicode_minus"] = False

    case = Path(case)
    cd = (case / "system/controlDict").read_text()
    vec = lambda k: np.array([float(x) for x in re.search(rf"{k}\s*\(([^)]*)\)", cd).group(1).split()])
    drag, lift = vec("dragDir"), vec("liftDir")
    aref = float(re.search(r"Aref\s+([\d.eE+-]+);", cd).group(1))
    u_inf = U_MAG * drag

    centers, normals, areas = load_patch(case)
    ts, ps, xyz = load_surface(case)
    # surfaces の出力は面の並びがパッチと異なるので、面中心の最近傍で対応を取る
    from scipy.spatial import cKDTree
    gap, idx = cKDTree(xyz).query(centers)
    print(f"面の対応: 最近傍の面中心の最大差 {gap.max():.2e} m（{len(areas)} 面, 総面積 {areas.sum():.4f} m²）")
    assert gap.max() < 1e-6 and len(np.unique(idx)) == len(idx), "aerofoil.xy の面とメッシュのパッチが一対一に対応しない"
    ps = ps[:, idx]

    # 等間隔に再サンプル（adjustableRunTime なので書き出し時刻がわずかにずれる）
    m = (ts >= T_WIN[0]) & (ts <= T_WIN[1])
    dt = float(np.median(np.diff(ts[m])))
    t = np.arange(ts[m][0], ts[m][-1], dt)
    pk = np.column_stack([np.interp(t, ts, ps[:, j]) for j in range(ps.shape[1])])   # 運動学的 [m²/s²]
    print(f"面圧力: {m.sum()} 時刻 → 等間隔 {len(t)} 点, dt={dt:.3e} s (fs={1/dt:.0f} Hz), t={t[0]:.4f}–{t[-1]:.4f} s")

    # 検算: 圧力積分の揚力係数と forceCoeffs（粘性込み）
    Fp = -(pk * areas) @ normals                       # 物体が受ける圧力力（運動学的, ρ=1）
    q1 = 0.5 * U_MAG**2 * aref
    cl_p, cd_p = Fp @ lift / q1, Fp @ drag / q1
    fc = load_force_coeffs(case)
    cl_f, cd_f = np.interp(t, fc[:, 0], fc[:, 3]), np.interp(t, fc[:, 0], fc[:, 2])
    print(f"検算: 平均 Cl 圧力 {cl_p.mean():.4f} / forceCoeffs {cl_f.mean():.4f},"
          f" 平均 Cd 圧力 {cd_p.mean():.4f} / forceCoeffs {cd_f.mean():.4f},"
          f" Cl 変動の相関 {np.corrcoef(cl_p, cl_f)[0, 1]:.4f}")

    p_pa = (pk - pk.mean(axis=0)) * RHO
    F_fluid_p = (p_pa * areas) @ normals               # 物体が流体に及ぼす力（圧力分）[N]
    q = 0.5 * RHO * U_MAG**2 * aref
    F_fluid_all = -(np.outer(cd_f * q, drag) + np.outer(cl_f * q, lift))
    obs = observer(90.0)

    def run_all(o):
        out = {}
        tc, pc = compact_curle(t, F_fluid_all, o - CENTER, near_field=False)
        out["1. コンパクト Curle（全力）"] = (tc, pc)
        tc, pc = compact_curle(t, F_fluid_p, o - CENTER, near_field=False)
        out["2. コンパクト Curle（圧力力）"] = (tc, pc)
        out["3. FW-H 遠方場項, u=0"] = fwh_loading(t, p_pa, centers, normals, areas, o, np.zeros(3), far_field_only=True)
        out["4. FW-H 全項, 一様流"] = fwh_loading(t, p_pa, centers, normals, areas, o, u_inf)
        return out

    res = run_all(obs)
    fig = plt.figure(figsize=(14, 9.5))
    ax1 = fig.add_subplot(2, 2, 1); ax2 = fig.add_subplot(2, 2, 2)
    ax3 = fig.add_subplot(2, 2, 3, projection="polar"); ax4 = fig.add_subplot(2, 2, 4)
    labels = list(res)
    nb = len(labels)
    for i, (lab, (tt, pp)) in enumerate(res.items()):
        f, psd, L, LA = spectrum(tt, pp)
        bands = {k: 10 * np.log10(max(np.trapezoid(psd[(f >= lo) & (f < hi)], f[(f >= lo) & (f < hi)]), 1e-30) / P_REF**2)
                 for k, (lo, hi) in BANDS.items()}
        mk = (f >= 15) & (f < 1000)
        fpk = f[mk][np.argmax(psd[mk])]
        print(f"== {lab}: OASPL={L:.1f} dB, {LA:.1f} dBA, 15–1000 Hz の卓越 {fpk:.1f} Hz (St_c={fpk*CHORD/U_MAG:.3f})")
        for k, v in bands.items():
            print(f"   {k:16s} {v:6.1f} dB")
        spl = 10 * np.log10(np.maximum(psd * f[1], 1e-30) / P_REF**2)
        ax1.semilogx(f[1:], spl[1:], color=PALETTE[i], lw=1.0, alpha=0.9, label=f"{lab}  {L:.1f} dB ({LA:.1f} dBA)")
        fc3, l3 = third_octave(f, psd)
        w = 0.8 / nb
        ax2.bar(np.arange(len(fc3)) + (i - (nb - 1) / 2) * w, l3, width=w, color=PALETTE[i], label=lab)

    thetas = np.arange(0, 360, 10)
    dirs = {lab: [] for lab in labels}
    for th in thetas:
        for lab, (_, pp) in run_all(observer(th)).items():
            dirs[lab].append(20 * np.log10(np.std(pp) / P_REF))
    for i, lab in enumerate(labels):
        d = dirs[lab]
        ax3.plot(np.radians(np.r_[thetas, thetas[0]]), np.r_[d, d[0]], color=PALETTE[i], lw=1.8, label=lab)

    ax4.plot(t, cl_f, color=PALETTE[0], lw=1.0, label="forceCoeffs（粘性込み）")
    ax4.plot(t, cl_p, color=PALETTE[1], lw=1.0, label="翼面圧力の積分")
    ax4.set_xlabel("t [s]"); ax4.set_ylabel("Cl"); ax4.set_title("検算: 揚力係数", fontsize=11); ax4.legend(frameon=False)

    ax1.axvline(343.0 / CHORD, color=INK2, ls=":", lw=1)
    ax1.text(343.0 / CHORD * 1.05, ax1.get_ylim()[1] - 5, "コンパクト限界\nc0/c", fontsize=8, color=INK2, va="top")
    ax1.set_xlim(1, 2000); ax1.set_xlabel("周波数 [Hz]"); ax1.set_ylabel(f"狭帯域 SPL [dB re 20 μPa, Δf={f[1]:.2f} Hz]")
    ax1.set_title(f"SPL スペクトル（θ=90°, r={R_OBS:.0f} m, スパン 0.5 m 分）", fontsize=11)
    ax1.legend(frameon=False, fontsize=8)
    ax2.set_xticks(np.arange(len(fc3))[::3]); ax2.set_xticklabels([f"{x:.0f}" for x in fc3[::3]], fontsize=8)
    ax2.set_xlabel("1/3 オクターブ中心周波数 [Hz]"); ax2.set_ylabel("バンドレベル [dB]")
    ax2.set_ylim(bottom=max(ax2.get_ylim()[0], 0)); ax2.set_title("1/3 オクターブバンド", fontsize=11)
    ax2.legend(frameon=False, fontsize=8)
    ax3.set_theta_zero_location("E"); ax3.set_title("OASPL 指向性 [dB]（0°=下流, 90°=上方）", fontsize=11, pad=18)
    ax3.legend(frameon=False, loc="lower left", bbox_to_anchor=(-0.2, -0.18), fontsize=8)
    for ax in (ax1, ax2, ax4):
        _style(ax)
    fig.suptitle(f"NACA0012 LES α=14°（20 層）— FW-H とコンパクト Curle（t={T_WIN[0]}–{T_WIN[1]} s）", fontsize=12)
    fig.tight_layout()
    out = Path("docs/figures/acoustics_fwh.png")
    fig.savefig(out, dpi=150)
    print(f"saved {out}")


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else "cases/runs/naca0012_les_a14")
