"""FW-H（Farassat 1A 荷重音）の検証。

小球の表面に p = 3/(4πa²) F(t)·n を与えると ∮ p n dS = F（流体に及ぼす力）なので、
球が小さければ点の力（双極子）と同じ音場になるはず。
  1) 静止媒質 (M=0) では点双極子の厳密解（compact_curle：遠方場＋近接場）と一致する
  2) 一様流中 (M=0.088) では、Garrick 三角形で遅れを取った Lowson の移動点力の式と一致する
"""
import numpy as np

from airfoil_cfd.acoustics import C0, compact_curle, fwh_delays, fwh_loading


def sphere(a, nth=40, nph=80):
    th = (np.arange(nth) + 0.5) * np.pi / nth
    ph = (np.arange(nph) + 0.5) * 2 * np.pi / nph
    T, P = np.meshgrid(th, ph, indexing="ij")
    n = np.stack([np.sin(T) * np.cos(P), np.sin(T) * np.sin(P), np.cos(T)], -1).reshape(-1, 3)
    area = (a**2 * np.sin(T) * (np.pi / nth) * (2 * np.pi / nph)).ravel()
    return a * n, n, area


def force_signal(t, f=40.0):
    F = np.zeros((len(t), 3))
    F[:, 2] = np.sin(2 * np.pi * f * t)          # 揚力方向
    F[:, 0] = 0.3 * np.sin(2 * np.pi * 2 * f * t + 0.4)   # 抗力方向（2 倍周波数）
    return F


def surface_pressure(F, normals, a):
    return 3.0 / (4 * np.pi * a**2) * (F @ normals.T)    # (nt, nf)


def test_static_medium_matches_point_dipole():
    a = 1e-3
    c, n, A = sphere(a)
    t = np.arange(0, 0.2, 2e-5)
    F = force_signal(t)
    p_s = surface_pressure(F, n, a)
    for obs in ([0, 0, 2.0], [1.4, 0, 1.4], [-0.5, 0.3, 0.6]):
        obs = np.array(obs)
        t_o, p_fwh = fwh_loading(t, p_s, c, n, A, obs, u_inf=[0, 0, 0])
        t_c, p_c = compact_curle(t, F, obs)
        p_ref = np.interp(t_o, t_c, p_c)
        m = (t_o > 0.02) & (t_o < 0.18)
        err = np.max(np.abs(p_fwh[m] - p_ref[m])) / np.max(np.abs(p_ref[m]))
        assert err < 1e-3, (obs, err)


def lowson_point_force(t, F, obs, u_inf):
    """一定速度で動く点の力＋ともに動く観測点（Farassat 1A を点に縮めた式、独立実装）。"""
    V = -np.asarray(u_inf, float)
    d = np.asarray(obs, float)
    a = C0**2 - V @ V
    delta = (d @ V + np.sqrt((d @ V) ** 2 + a * d @ d)) / a
    r_vec = d + V * delta
    r = np.linalg.norm(r_vec)
    rh = r_vec / r
    M = V / C0
    Mr, M2 = rh @ M, M @ M
    dt = t[1] - t[0]
    Fr, FM = F @ rh, F @ M
    dFr = np.gradient(Fr, dt)
    p = (dFr / (C0 * r * (1 - Mr) ** 2) + (Fr - FM) / (r**2 * (1 - Mr) ** 2)
         + Fr * (Mr - M2) / (r**2 * (1 - Mr) ** 3)) / (4 * np.pi)
    return t + delta, p


def test_uniform_flow_matches_moving_point_force_and_convective_amplification():
    a = 1e-3
    c, n, A = sphere(a)
    t = np.arange(0, 0.2, 2e-5)
    F = force_signal(t)
    p_s = surface_pressure(F, n, a)
    U = np.array([30.0, 0, 0])
    rms = {}
    for name, obs in (("upstream", [-2.0, 0, 0.3]), ("downstream", [2.0, 0, 0.3]), ("above", [0, 0, 2.0])):
        obs = np.array(obs)
        t_o, p_fwh = fwh_loading(t, p_s, c, n, A, obs, u_inf=U)
        t_l, p_l = lowson_point_force(t, F, obs, U)
        p_ref = np.interp(t_o, t_l, p_l)
        m = (t_o > 0.03) & (t_o < 0.18)
        err = np.max(np.abs(p_fwh[m] - p_ref[m])) / np.max(np.abs(p_ref[m]))
        assert err < 1e-3, (name, err)
        rms[name] = np.std(p_fwh[m])
    # 風洞系で流れに向かう側（上流）のマイクほど伝播時間が長く、音は強くなる（対流増幅）
    assert rms["upstream"] > rms["downstream"]


def test_delay_garrick_triangle():
    # 流れなしなら Δ = |d|/c0、上流の観測点ほど遅れが長い
    c = np.zeros((1, 3))
    d0, _, _, _ = fwh_delays(c, [0, 0, 1.0], [0, 0, 0])
    assert np.isclose(d0[0], 1.0 / C0)
    du, *_ = fwh_delays(c, [-1.0, 0, 0], [30, 0, 0])
    dd, *_ = fwh_delays(c, [1.0, 0, 0], [30, 0, 0])
    assert np.isclose(du[0], 1.0 / (C0 - 30)) and np.isclose(dd[0], 1.0 / (C0 + 30))
