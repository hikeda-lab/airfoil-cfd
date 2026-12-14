"""
LES α=14° 延長計算 (t=0→1.0 s) の Cl/Cd 時間履歴と区間統計
=============================================================
使い方:
  uv run python scripts/plot_les_extended.py        # t=0→1.0 → docs/figures/les_forces_t1.png
  uv run python scripts/plot_les_extended.py t2     # t=0→2.0 → docs/figures/les_forces_t2.png

入力:
  cases/runs/naca0012_les_a14/postProcessing/forceCoeffs/<start>/forceCoeffs.dat（再開ごとに分かれる）

生成物:
  docs/figures/les_forces_t1.png   — Cl・Cd の時間履歴（2 段、統計区間の平均を重ねる）
  標準出力                          — 区間ごとの平均・標準偏差
"""
import sys
from pathlib import Path

import matplotlib.font_manager as fm
import matplotlib.pyplot as plt
import numpy as np

fm.fontManager.addfont(str(Path.home() / "Library/Fonts/NotoSansCJKjp-Regular.otf"))
plt.rcParams["font.family"] = "Noto Sans CJK JP"
plt.rcParams["axes.unicode_minus"] = False

CASE = Path("cases/runs/naca0012_les_a14")
OUT = Path("docs/figures/les_forces_t1.png")
U_INF, CHORD = 30.0, 1.0
T_FLOW = CHORD / U_INF                      # 1 流過時間 [s]

# 統計区間: 前回 (平均場 timeStart=0.2 〜 再開時刻) / 延長分 / 延長分の過渡を除いた後半
WINDOWS = [(0.2, 0.46775, "前回 0.2–0.468 s"),
           (0.46775, 1.0, "延長 0.468–1.0 s"),
           (0.6, 1.0, "後半 0.6–1.0 s")]
SHOWN = (0, 2)                 # 図に平均線を重ねる区間（WINDOWS の添字）
RESTARTS = [0.46775]

# `t2` 指定時: t=1.0→2.0 の 2 回目の延長まで（翼面圧力を書き出した区間）
if len(sys.argv) > 1 and sys.argv[1] == "t2":
    OUT = Path("docs/figures/les_forces_t2.png")
    WINDOWS = [(0.2, 1.0, "0.2–1.0 s"), (1.0, 2.0, "延長 1.0–2.0 s"), (0.2, 2.0, "全体 0.2–2.0 s")]
    SHOWN = (0, 1)
    RESTARTS = [0.46775, 0.99861]

SERIES = "#2a78d6"     # categorical slot 1
INK2 = "#52514e"       # text-secondary（平均線・注記）
GRID = "#e4e3df"


def load_force_coeffs(case: Path) -> np.ndarray:
    """再開で分かれた forceCoeffs.dat を時刻順に結合。重複時刻は後の区間を優先。"""
    dirs = sorted((case / "postProcessing/forceCoeffs").iterdir(), key=lambda p: float(p.name))
    chunks = []
    for d in dirs:
        rows = []
        for line in (d / "forceCoeffs.dat").read_text().splitlines():
            if not line.strip() or line.startswith("#"):
                continue
            try:
                rows.append([float(x) for x in line.split()[:4]])   # Time Cm Cd Cl
            except ValueError:
                pass
        if rows:
            chunks.append(np.array(rows))
    # 後続区間の開始時刻以降を前の区間から切り落とす（再開時刻以降の書き出し重複を除く）
    out = []
    for i, c in enumerate(chunks):
        if i + 1 < len(chunks):
            c = c[c[:, 0] < chunks[i + 1][0, 0]]
        out.append(c)
    return np.vstack(out)


def main():
    a = load_force_coeffs(CASE)
    t, cd, cl = a[:, 0], a[:, 2], a[:, 3]
    print(f"samples={len(t)}  t={t[0]:.4f}→{t[-1]:.4f} s  ({t[-1] / T_FLOW:.1f} 流過時間)")

    stats = []
    for lo, hi, name in WINDOWS:
        m = (t >= lo) & (t <= hi)
        s = dict(name=name, lo=lo, hi=hi, cl=cl[m].mean(), cl_sd=cl[m].std(),
                 cd=cd[m].mean(), cd_sd=cd[m].std(), n=int(m.sum()))
        stats.append(s)
        print(f"{name:16s}  Cl={s['cl']:.3f}±{s['cl_sd']:.3f}  Cd={s['cd']:.4f}±{s['cd_sd']:.4f}  n={s['n']}")

    fig, axes = plt.subplots(2, 1, figsize=(10, 6.2), sharex=True)
    for ax, y, label, key in [(axes[0], cl, "Cl", "cl"), (axes[1], cd, "Cd", "cd")]:
        ax.plot(t, y, color=SERIES, lw=1.0)
        # 統計区間の平均（前回・延長後半のみ重ねる。延長全体は過渡を含むので表のみ）
        for s in (stats[i] for i in SHOWN):
            ax.hlines(s[key], s["lo"], s["hi"], colors=INK2, lw=2, linestyles="--")
            ax.annotate(f"{s[key]:.3f}", (s["lo"], s[key]), xytext=(2, 4),
                        textcoords="offset points", color=INK2, fontsize=9)
        for tr in RESTARTS:
            ax.axvline(tr, color=INK2, lw=1, alpha=0.6)
        ax.set_ylabel(label)
        ax.grid(color=GRID, lw=0.6)
        for side in ("top", "right"):
            ax.spines[side].set_visible(False)
    for tr in RESTARTS:
        axes[0].annotate(f"再開 t={tr:.3f} s", (tr, axes[0].get_ylim()[0]), xytext=(4, 6),
                         textcoords="offset points", color=INK2, fontsize=9)
    axes[1].set_xlabel("t [s]")

    sec = axes[0].secondary_xaxis("top", functions=(lambda x: x / T_FLOW, lambda x: x * T_FLOW))
    sec.set_xlabel("流過時間 t·U/c")
    axes[0].set_title("NACA0012 LES (WALE) α=14°, Re=2×10$^6$ — Cl・Cd 時間履歴（破線: 区間平均）", fontsize=11)

    fig.tight_layout()
    OUT.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUT, dpi=150)
    print(f"saved {OUT}")


if __name__ == "__main__":
    main()
