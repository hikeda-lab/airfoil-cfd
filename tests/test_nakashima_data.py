"""中島ら (1996) ベンチマークの条件・表データの整合性チェック。"""
import numpy as np
import pytest

from airfoil_cfd.benchmark_data import load_conditions, read_table, value

NAME = "nakashima1996"


@pytest.fixture(scope="module")
def cond():
    return load_conditions(NAME)


def test_derived_numbers_consistent(cond):
    ex, fl, dv = cond["experiment"], cond["fluid"], cond["derived"]
    U, c, nu, c0 = value(ex["U_inf"]), value(ex["chord"]), value(fl["nu"]), value(fl["c0"])
    assert U * c / nu == pytest.approx(value(dv["Re_c"]), rel=1e-3)
    assert U / c0 == pytest.approx(value(dv["Ma"]), abs=1e-4)


def test_every_entry_has_status(cond):
    def walk(d, path=""):
        for k, v in d.items():
            if isinstance(v, dict) and "value" in v:
                assert v.get("status") in {"paper", "figure", "assumed", "derived", "unknown"}, path + k
            elif isinstance(v, dict):
                walk(v, path + k + ".")
    walk({k: cond[k] for k in ("experiment", "fluid", "derived", "targets")})


@pytest.mark.parametrize("eq", ["eq20", "eq21"])
def test_profiles_are_boundary_layers(cond, eq):
    P = cond["stability"]["profiles"][eq]["P_coeffs"]
    y = np.linspace(0, 30, 3001)
    U = 1 - np.exp(-np.polyval(P, y))
    assert U[0] == 0.0
    assert abs(U[-1] - 1) < 1e-6
    assert np.all((U >= -1e-12) & (U <= 1 + 1e-12))       # 逆流・オーバーシュートなし
    # y = Y/δ* で正規化しているなら ∫(1-U)dy ≈ 1 のはず（式の当てはめ精度の目安）
    assert np.trapezoid(1 - U, y) == pytest.approx(1.0, abs=0.1)


def test_tables_complete():
    t = read_table(NAME, "experimental_data/table1_2_lsa_850Hz.csv")
    f = read_table(NAME, "experimental_data/fig4_displacement_thickness.csv")
    assert len(t) == 6 and len(f) == 6
    assert {(r["x_mm"], r["side"]) for r in t} == {(r["x_mm"], r["side"]) for r in f}


def test_implied_edge_velocity_from_fig4(cond):
    """Table の Re_delta と図4の δ* から逆算した外縁速度 Ue = Re ν / δ* を確かめる（記録用）。

    概読値なので幅を広く取る。主流 15 m/s から大きく外れたら、表・図の読み違いを疑う。
    """
    nu = value(cond["fluid"]["nu"])
    t = {(r["x_mm"], r["side"]): r for r in read_table(NAME, "experimental_data/table1_2_lsa_850Hz.csv")}
    for r in read_table(NAME, "experimental_data/fig4_displacement_thickness.csv"):
        Ue = t[(r["x_mm"], r["side"])]["Re_delta"] * nu / (r["delta_star_mm"] * 1e-3)
        assert 12.0 < Ue < 17.0, (r, Ue)
