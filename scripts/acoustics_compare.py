"""
コンパクト Curle による空力騒音の比較（20 層 vs 40 層 LES）
==========================================================
使い方:
  uv run python scripts/acoustics_compare.py cases/runs/naca0012_les_a14 cases/runs/naca0012_les_a14_z40

手法（scripts/plot_acoustics.py の一般化）:
  forceCoeffs の Cd・Cl（風軸）を力 [N] に戻し、物体が流体に及ぼす力 F=-F_body を
  翼弦中央に置いた点双極子とみなす（compact_curle、静止媒質）。騒音レベルは放射される遠方場項だけで
  評価し r=1 m に換算する（2.7 Hz の波長は約 126 m なので、実距離 1 m では音にならない近接場の圧力変動が
  支配する。その参考値も出す）。
  コンパクト近似は f ≪ c0/c ≈ 340 Hz で成り立つ。対象はスパン 0.5 m 分（周期境界の計算領域）。

生成物:
  docs/figures/acoustics_compare.png  — SPL スペクトル・1/3 オクターブ・指向性・帯域別 OASPL
  標準出力                             — OASPL / A 特性 / 帯域別レベル / 卓越周波数
"""
import re
import sys
from pathlib import Path

import numpy as np
from scipy.signal import welch

sys.path.insert(0, str(Path(__file__).resolve().parent))
from les_span_analysis import INK2, PALETTE, _style, load_force_coeffs   # noqa: E402
from airfoil_cfd.acoustics import C0, P_REF, compact_curle               # noqa: E402

RHO, U_INF, CHORD = 1.225, 30.0, 1.0
T_WIN = (0.2, 1.0)
R_OBS = 1.0                          # 観測距離 [m]（以前の plot_acoustics.py と同じ）
CENTER = np.array([0.5, 0.0, 0.0])   # 双極子の位置（翼弦中央）
BANDS = {"<10 Hz（失速振動）": (0, 10), "10–100 Hz（渦放出）": (10, 100), ">100 Hz": (100, 1e5)}


def case_setup(case: Path):
    cd = (case / "system/controlDict").read_text()
    vec = lambda k: np.array([float(x) for x in re.search(rf"{k}\s*\(([^)]*)\)", cd).group(1).split()])
    aref = float(re.search(r"Aref\s+([\d.eE+-]+);", cd).group(1))
    nl = re.search(r"nLayers\s+(\d+);", (case / "system/extrudeMeshDict").read_text())
    return vec("dragDir"), vec("liftDir"), aref, f"{nl.group(1)} 層" if nl else case.name


def forces(case: Path):
    """一様時刻の (t, F_fluid[N] (nt,3))。"""
    drag, lift, aref, lab = case_setup(case)
    fc = load_force_coeffs(case)
    m = (fc[:, 0] >= T_WIN[0]) & (fc[:, 0] <= T_WIN[1])
    t0, cdv, clv = fc[m, 0], fc[m, 2], fc[m, 3]
    dt = float(np.median(np.diff(t0)))
    t = np.arange(t0[0], t0[-1], dt)
    q = 0.5 * RHO * U_INF**2 * aref
    Fb = np.outer(np.interp(t, t0, cdv) * q, drag) + np.outer(np.interp(t, t0, clv) * q, lift)
    return t, -Fb, lab


def a_weight(f):
    f2 = f**2
    ra = 12194**2 * f2**2 / ((f2 + 20.6**2) * np.sqrt((f2 + 107.7**2) * (f2 + 737.9**2)) * (f2 + 12194**2))
    return 20 * np.log10(np.maximum(ra, 1e-30)) + 2.0


def third_octave(f, psd):
    fc = 1000 * 2.0 ** (np.arange(-24, 14) / 3)      # 4 Hz〜20 kHz
    lv = []
    for c in fc:
        m = (f >= c * 2 ** (-1 / 6)) & (f < c * 2 ** (1 / 6))
        lv.append(10 * np.log10(max(np.trapezoid(psd[m], f[m]) if m.sum() > 1 else 1e-30, 1e-30) / P_REF**2))
    return fc, np.array(lv)


def observer(theta_deg):
    th = np.radians(theta_deg)          # 流れ方向 (+x) から揚力側 (+z) へ測る
    return CENTER + R_OBS * np.array([np.cos(th), 0.0, np.sin(th)])


def main(cases):
    import matplotlib.font_manager as fm
    import matplotlib.pyplot as plt
    fm.fontManager.addfont(str(Path.home() / "Library/Fonts/NotoSansCJKjp-Regular.otf"))
    plt.rcParams["font.family"] = "Noto Sans CJK JP"
    plt.rcParams["axes.unicode_minus"] = False

    fig = plt.figure(figsize=(14, 9.5))
    ax1 = fig.add_subplot(2, 2, 1); ax2 = fig.add_subplot(2, 2, 2)
    ax3 = fig.add_subplot(2, 2, 3, projection="polar"); ax4 = fig.add_subplot(2, 2, 4)
    thetas = np.arange(0, 360, 5)
    band_tbl = []
    for i, c in enumerate(map(Path, cases)):
        t, F, lab = forces(c)
        dt = t[1] - t[0]
        _, p = compact_curle(t, F, observer(90.0) - CENTER, near_field=False)
        p -= p.mean()
        _, pn = compact_curle(t, F, observer(90.0) - CENTER)
        near = 20 * np.log10(np.std(pn) / P_REF)
        f, psd = welch(p, fs=1 / dt, nperseg=len(p) // 2, window="hann")
        oaspl = 10 * np.log10(np.trapezoid(psd, f) / P_REF**2)
        oasplA = 10 * np.log10(np.trapezoid(psd * 10 ** (a_weight(np.maximum(f, 1e-3)) / 10), f) / P_REF**2)
        bands = {k: 10 * np.log10(max(np.trapezoid(psd[(f >= lo) & (f < hi)], f[(f >= lo) & (f < hi)]), 1e-30) / P_REF**2)
                 for k, (lo, hi) in BANDS.items()}
        m = (f >= 15) & (f < 340)
        fpk = f[m][np.argmax(psd[m])]
        print(f"== {lab}: θ=90°, r={R_OBS} m, fs={1/dt:.0f} Hz, Δf={f[1]:.2f} Hz")
        print(f"   OASPL={oaspl:.1f} dB, A 特性 {oasplA:.1f} dBA, 15–340 Hz の卓越 {fpk:.1f} Hz (St_c={fpk*CHORD/U_INF:.3f})")
        print(f"   参考: 実距離 1 m の近接場込み圧力変動 {near:.1f} dB（音として伝わらない成分を含む）")
        for k, v in bands.items():
            print(f"   {k:16s} {v:6.1f} dB")
        band_tbl.append((lab, bands, oaspl, oasplA))

        spl = 10 * np.log10(np.maximum(psd * f[1], 1e-30) / P_REF**2)
        ax1.semilogx(f[1:], spl[1:], color=PALETTE[i], lw=1.2, label=f"{lab}  OASPL {oaspl:.1f} dB ({oasplA:.1f} dBA)")
        fc3, l3 = third_octave(f, psd)
        w = 0.35
        ax2.bar(np.arange(len(fc3)) + (i - 0.5) * w, l3, width=w, color=PALETTE[i], label=lab)
        dirs = []
        for th in thetas:
            _, pp = compact_curle(t, F, observer(th) - CENTER, near_field=False)
            dirs.append(20 * np.log10(np.std(pp) / P_REF))
        ax3.plot(np.radians(np.r_[thetas, thetas[0]]), np.r_[dirs, dirs[0]], color=PALETTE[i], lw=2, label=lab)

    ax1.axvline(C0 / CHORD, color=INK2, ls=":", lw=1); ax1.text(C0 / CHORD * 1.05, ax1.get_ylim()[1] - 5, "コンパクト限界\nc0/c", fontsize=8, color=INK2, va="top")
    ax1.set_xlim(1, 3000); ax1.set_xlabel("周波数 [Hz]"); ax1.set_ylabel(f"狭帯域 SPL [dB re 20 μPa, Δf={f[1]:.2f} Hz]")
    ax1.set_title(f"遠方場 SPL スペクトル（θ=90° 真上, r={R_OBS:.0f} m 換算, スパン 0.5 m 分）", fontsize=11); ax1.legend(frameon=False, fontsize=9)
    ax2.set_xticks(np.arange(len(fc3))[::3]); ax2.set_xticklabels([f"{x:.0f}" for x in fc3[::3]], fontsize=8)
    ax2.set_xlabel("1/3 オクターブ中心周波数 [Hz]"); ax2.set_ylabel("バンドレベル [dB]")
    ax2.set_ylim(bottom=max(ax2.get_ylim()[0], 0)); ax2.set_title("1/3 オクターブバンド", fontsize=11); ax2.legend(frameon=False)
    ax3.set_theta_zero_location("E"); ax3.set_title("OASPL 指向性 [dB]（0°=下流, 90°=上方）", fontsize=11, pad=18)
    ax3.legend(frameon=False, loc="lower left", bbox_to_anchor=(-0.15, -0.12), fontsize=9)
    ks = list(BANDS)
    x = np.arange(len(ks))
    for i, (lab, bands, _, _) in enumerate(band_tbl):
        ax4.bar(x + (i - 0.5) * 0.35, [bands[k] for k in ks], width=0.35, color=PALETTE[i], label=lab)
        for xx, k in zip(x, ks):
            ax4.text(xx + (i - 0.5) * 0.35, bands[k] + 0.5, f"{bands[k]:.1f}", ha="center", fontsize=8, color=INK2)
    ax4.set_xticks(x); ax4.set_xticklabels(ks, fontsize=9); ax4.set_ylabel("帯域 SPL [dB]")
    ax4.set_title("帯域別レベル（θ=90°, r=1 m）", fontsize=11); ax4.legend(frameon=False)
    for ax in (ax1, ax2, ax4):
        _style(ax)
    fig.suptitle("NACA0012 LES α=14° — コンパクト Curle による空力騒音（t=0.2–1.0 s）", fontsize=12)
    fig.tight_layout()
    out = Path("docs/figures/acoustics_compare.png")
    fig.savefig(out, dpi=150)
    print(f"saved {out}")


if __name__ == "__main__":
    main(sys.argv[1:] or ["cases/runs/naca0012_les_a14", "cases/runs/naca0012_les_a14_z40"])
