"""空力騒音: 壁面圧力からの Curle アナロジー、観測点圧力の FFT/SPL。

FW-H は標準 OpenFOAM(v13) に無いため、ここでは Curle(双極子近似) と FFT/SPL を提供する。
FW-H が必要な場合は aeroacoustics スキルの代替パス(libAcoustics/ESI版)を参照。
"""
from __future__ import annotations

import glob
import os

import numpy as np

P_REF = 20e-6   # 空気の基準音圧 [Pa]
C0 = 343.0      # 音速 [m/s]


# --------------------------------------------------------------------------- #
# 観測点圧力の読込（probes）
# --------------------------------------------------------------------------- #
def read_probes(case: str):
    """postProcessing/probes/<t>/p を読み (time, p[:, nprobe]) を返す。"""
    files = sorted(glob.glob(os.path.join(case, "postProcessing", "probes", "*", "p")))
    if not files:
        raise FileNotFoundError("probes の p 出力が見つかりません")
    rows = []
    with open(files[-1]) as f:
        for line in f:
            if line.startswith("#"):
                continue
            vals = [float(x) for x in line.replace("(", " ").replace(")", " ").split()]
            if vals:
                rows.append(vals)
    data = np.array(rows)
    return data[:, 0], data[:, 1:]


# --------------------------------------------------------------------------- #
# FFT / SPL
# --------------------------------------------------------------------------- #
def spl_spectrum(time: np.ndarray, p: np.ndarray, rho: float = 1.225):
    """圧力履歴(運動学的なら rho 倍して Pa に)を Welch PSD → SPL[dB] にする。

    戻り値: (freq, spl_db). p は 1 観測点の時系列。
    """
    from scipy.signal import welch

    dt = np.mean(np.diff(time))
    fs = 1.0 / dt
    p_pa = p * rho if np.max(np.abs(p)) < 1e3 else p   # 運動学的 p(m^2/s^2)→Pa 近似
    p_fluct = p_pa - p_pa.mean()
    f, psd = welch(p_fluct, fs=fs, nperseg=min(4096, len(p_fluct)))
    # PSD(Pa^2/Hz) → 各ビンの実効音圧 → SPL
    df = f[1] - f[0] if len(f) > 1 else 1.0
    p_rms_band = np.sqrt(psd * df)
    spl = 20 * np.log10(np.maximum(p_rms_band, 1e-30) / P_REF)
    return f, spl


def oaspl(time: np.ndarray, p: np.ndarray, rho: float = 1.225) -> float:
    """全帯域音圧レベル OASPL [dB]。"""
    p_pa = p * rho if np.max(np.abs(p)) < 1e3 else p
    p_rms = np.std(p_pa)
    return float(20 * np.log10(max(p_rms, 1e-30) / P_REF))


def strouhal(freq_peak: float, length: float, u_inf: float) -> float:
    """卓越周波数から Strouhal 数 St = f L / U。"""
    return freq_peak * length / u_inf


def plot_spl(case: str, u_inf: float, ref_len: float, out: str, probe: int = 0,
             rho: float = 1.225):
    import matplotlib.pyplot as plt

    t, p = read_probes(case)
    f, spl = spl_spectrum(t, p[:, probe], rho=rho)
    fpk = f[1 + int(np.argmax(spl[1:]))]
    st = strouhal(fpk, ref_len, u_inf)

    fig, ax = plt.subplots(figsize=(6, 4))
    ax.semilogx(f[1:], spl[1:])
    ax.axvline(fpk, color="r", ls="--", lw=1,
               label=f"peak {fpk:.1f} Hz (St={st:.3f})")
    ax.set_xlabel("Frequency [Hz]"); ax.set_ylabel("SPL [dB]")
    ax.set_title(f"SPL spectrum  (OASPL={oaspl(t, p[:, probe], rho):.1f} dB)")
    ax.grid(True, which="both", alpha=0.3); ax.legend()
    os.makedirs(os.path.dirname(out) or ".", exist_ok=True)
    fig.savefig(out, dpi=150, bbox_inches="tight")
    return out


# --------------------------------------------------------------------------- #
# Curle アナロジー（遠方場双極子, 低マッハ近似）
# --------------------------------------------------------------------------- #
def curle_far_field(time, surf_p, centers, normals, areas, observer, rho=1.225):
    """剛体表面圧力履歴から観測点の遠方場音圧 p'(t) を Curle 積分で推定。

    引数:
      time      : (nt,) 時刻
      surf_p    : (nt, nface) 各面の圧力(Pa)
      centers   : (nface,3) 面中心
      normals   : (nface,3) 外向き単位法線
      areas     : (nface,) 面積
      observer  : (3,) 観測点
    近似: コンパクト音源・低マッハ。p'(x,t) ≈ (1/4πc0) ∂/∂t ∮ [p n·r̂ /|r| ] dS (遅延時間込み)
    """
    r_vec = observer[None, :] - centers
    r = np.linalg.norm(r_vec, axis=1)
    r_hat = r_vec / r[:, None]
    cos = np.einsum("fj,fj->f", normals, r_hat)        # n·r̂
    # 遅延時間を最近傍時刻に丸める簡易版（厳密にはリサンプル）
    dt = np.mean(np.diff(time))
    delay = (r / C0)
    shift = np.round(delay / dt).astype(int)

    nt = len(time)
    p_obs = np.zeros(nt)
    integrand = surf_p * (cos * areas / (4 * np.pi * C0 * r))[None, :]
    # 時間微分（双極子は ∂p/∂t）
    dpdt = np.gradient(integrand, dt, axis=0)
    for fidx in range(centers.shape[0]):
        s = shift[fidx]
        if s < nt:
            p_obs[s:] += dpdt[: nt - s, fidx]
    return time, p_obs


# --------------------------------------------------------------------------- #
# コンパクト Curle（物体全体に働く力の時系列から, 1 点双極子）
# --------------------------------------------------------------------------- #
def compact_curle(time, force, observer, c0=C0, near_field=True):
    """物体が流体に及ぼす力 force(t) (nt,3)[N] から、原点に置いた点双極子の音圧 p'(t) [Pa]。

    p' = (1/4π) [ r̂·Ḟ/(c0 r) + r̂·F/r² ]_(τ = t - r/c0)   （遠方場項 + 近接場項、静止媒質）
    near_field=False なら遠方場項（放射される音）だけ。低周波（kr≪1）では近接場項が
    音にならない圧力変動として支配するので、騒音レベルの評価には遠方場項を使う。
    時間遅れは定数なので返す時刻を r/c0 だけずらす。
    """
    r_vec = np.asarray(observer, float)
    r = np.linalg.norm(r_vec)
    rh = r_vec / r
    dt = np.mean(np.diff(time))
    Fr = force @ rh
    p = np.gradient(Fr, dt) / (c0 * r)
    if near_field:
        p = p + Fr / r**2
    return time + r / c0, p / (4 * np.pi)


# --------------------------------------------------------------------------- #
# FW-H（Farassat 1A, 不透過面, 一様流中に静止した物体＝媒質静止系で一定速度 -U で動く物体）
# --------------------------------------------------------------------------- #
def fwh_delays(centers, observer, u_inf, c0=C0):
    """物体固定（風洞）系で、物体と観測点がともに静止・流れが u_inf のときの各パネルの伝播時間 Δ。

    媒質静止系では物体も観測点も速度 V=-u_inf で動く。相対位置 d=x-y は一定なので
    |d + V Δ| = c0 Δ（Garrick 三角形）の正根が各パネルで一定の遅れになる。
    戻り値: (Δ, r_vec=d+VΔ, r=c0Δ, M=V/c0)
    """
    V = -np.asarray(u_inf, float)
    d = np.asarray(observer, float)[None, :] - centers
    a = c0**2 - V @ V
    dv = d @ V
    delta = (dv + np.sqrt(dv**2 + a * np.einsum("ij,ij->i", d, d))) / a
    r_vec = d + delta[:, None] * V[None, :]
    return delta, r_vec, c0 * delta, V / c0


def fwh_loading(time, surf_p, centers, normals, areas, observer, u_inf, c0=C0, t_out=None,
                far_field_only=False):
    """Farassat 1A の荷重音（loading noise）。

    引数:
      time    : (nt,) 等間隔のソース時刻 [s]
      surf_p  : (nt, nf) 表面のゲージ圧（時間平均を引いたもの推奨）[Pa]
      centers, normals(物体から流体へ向く外向き単位法線), areas : パネル形状（物体固定系）
      observer: (3,) 観測点（物体固定系、物体とともに動く＝風洞のマイク）
      u_inf   : (3,) 一様流速度（物体固定系）[m/s]
    近似: 粘性応力を無視（L_i = p n_i）、物体は剛体で一定速度なので Ṁ=0。
    厚み音は剛体の一定速度並進では時間変化しない定数項になるので省略（時間平均を引けば 0）。
      4π p'_L = Σ A [ L̇_r/(c0 r (1-M_r)²) + (L_r - L_M)/(r² (1-M_r)²) + L_r (M_r - M²)/(r² (1-M_r)³) ]
    各パネルの遅れ Δ は一定なので、観測時刻 t の値はソース時刻 t-Δ の線形補間で求める。
    far_field_only=True なら 1/r の第 1 項（放射される音）だけ。コンパクト Curle の遠方場項と比べる用。
    戻り値: (t_out, p'(t_out))。t_out 既定は全パネルの信号がそろう区間。
    """
    time = np.asarray(time, float)
    dt = time[1] - time[0]
    delta, r_vec, r, M = fwh_delays(centers, observer, u_inf, c0)
    rh = r_vec / r[:, None]
    Mr = rh @ M
    M2 = M @ M
    nr = np.einsum("ij,ij->i", normals, rh)
    nM = normals @ M
    a_dot = areas * nr / (c0 * r * (1 - Mr) ** 2) / (4 * np.pi)
    a_p = areas * ((nr - nM) / (r**2 * (1 - Mr) ** 2) + nr * (Mr - M2) / (r**2 * (1 - Mr) ** 3)) / (4 * np.pi)
    if far_field_only:
        a_p = np.zeros_like(a_p)
    pdot = np.gradient(surf_p, dt, axis=0)
    if t_out is None:
        t_out = np.arange(time[0] + delta.max(), time[-1] + delta.min() + 1e-12, dt)
    p_obs = np.zeros(len(t_out))
    for f in range(centers.shape[0]):
        tau = t_out - delta[f]
        p_obs += a_dot[f] * np.interp(tau, time, pdot[:, f]) + a_p[f] * np.interp(tau, time, surf_p[:, f])
    return t_out, p_obs
