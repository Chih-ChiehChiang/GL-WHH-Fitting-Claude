import numpy as np
import pytest

from hc2.artefacts import temperature_overshoot
from hc2.blocks import Curve
from hc2.kinks import KinkSettings, detect
from hc2.synth import true_kink_T


def test_kinks_recovered(rt, truth):
    k = rt.kinks[(rt.kinks["channel"] == "Ch3") & (rt.kinks["type"] == "shoulder")]
    assert len(k) == len(truth.fields)
    for _, r in k.iterrows():
        H = round(r["H"], 3)
        assert r["x"] == pytest.approx(true_kink_T(H, truth), abs=0.02), H
        assert 0.01 * truth.rn_b < r["R"] < 0.5 * truth.rn_b


def test_no_false_kinks_on_single_transition(rt):
    assert rt.kinks[rt.kinks["channel"] == "Ch2"].empty


def test_kink_points_in_ht_table(rt):
    p = rt.points[(rt.points["criterion"] == "kink") & (rt.points["channel"] == "Ch3")]
    assert len(p) == len(rt.blocks.blocks)


def _curve(x, R, kind="RT"):
    n = len(x)
    return Curve(channel="C", kind=kind, setpoint=0.0, branch="cool", block=0, x=np.asarray(x), R=np.asarray(R),
                 rows=np.arange(n), hold=np.zeros(n, bool), fixed=np.zeros(n))


def test_upturn_detected():
    T = np.linspace(8, 2, 601)
    rng = np.random.default_rng(0)
    R = 100 * 0.5 * (1 + np.tanh((T - 5) / 0.1))
    R += 8 * np.exp(-((T - 3.0) / 0.4) ** 2)  # re-entrant bump below the transition
    R += rng.normal(0, 0.02, len(T))
    out = detect(_curve(T, R), 100.0, KinkSettings())
    up = [o for o in out if o["type"] == "upturn"]
    assert len(up) == 1
    assert 3.0 < up[0]["x"] < 4.6  # onset: R minimum above the bump
    assert up[0]["x_peak"] == pytest.approx(3.0, abs=0.1)


def test_manual_kink_edits(synth_dir):
    from hc2.pipeline import analyse_file
    from hc2.session import Settings

    s = Settings()
    a = analyse_file(synth_dir / "synthetic_RT.csv", s, do_fits=False)
    kid = a.kinks[a.kinks["channel"] == "Ch3"]["kink_id"].iloc[0]
    cid = a.curves["Ch2"][0].id
    s.kinks.deleted = [kid]
    s.kinks.added = [{"channel": "Ch2", "curve_id": cid, "x": 5.5}]
    b = analyse_file(synth_dir / "synthetic_RT.csv", s, do_fits=False)
    assert kid not in set(b.kinks["kink_id"])
    m = b.kinks[b.kinks["manual"]]
    assert len(m) == 1 and m.iloc[0]["x"] == 5.5


def test_excitation_switch_flagged(rt):
    a = rt.artefacts
    sw = a[(a["channel"] == "Ch3") & (a["type"] == "excitation change")]
    assert len(sw) == len(rt.blocks.blocks)
    # the switch sits at the same R (0.2 Rn) in every curve
    assert np.allclose(sw["R"], 10.0, atol=1.5)  # midpoint of two points ~2 Ohm apart
    assert a[a["channel"] == "Ch2"].empty


def test_temperature_overshoot():
    T = np.concatenate([np.linspace(8, 5, 31), [5.1, 5.15], np.linspace(5.0, 2, 31)])
    out = temperature_overshoot(_curve(T, T))
    assert len(out) == 1 and "2 points" in out[0]["detail"]
