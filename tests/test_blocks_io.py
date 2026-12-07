import numpy as np
import pandas as pd

from hc2.blocks import BlockSettings, build_curves, detect_blocks, monotonic_segments
from hc2.io import load_ppms
from hc2.pipeline import analyse_file
from hc2.session import Settings


def test_monotonic_segments():
    x = np.concatenate([np.linspace(0, 5, 51), np.linspace(5, -5, 101)[1:], np.linspace(-5, 0, 51)[1:]])
    segs = monotonic_segments(x, 0.2)
    assert [s[2] for s in segs] == [1, -1, 1]
    assert x[segs[0][1]] == 5 and x[segs[1][1]] == -5


def test_rt_detection(rt, truth):
    assert rt.kind == "RT"
    assert rt.blocks.step == 0.5
    assert rt.blocks.count_ok
    assert rt.blocks.setpoints == truth.fields
    assert rt.blocks.n_transit == 4 * (len(truth.fields) - 1)
    # 40-point hold at base temperature (+ cooling points already within the hold tolerance)
    assert all(40 <= b.hold.sum() <= 45 for b in rt.blocks.blocks)
    assert set(rt.data.channels) == {"Ch2", "Ch3"}
    assert all(c.branch == "cool" for c in rt.curves["Ch2"])


def test_rh_detection_and_branches(rh, truth):
    assert rh.kind == "RH"
    assert rh.blocks.count_ok
    assert rh.blocks.setpoints == truth.temps
    branches = {c.branch for c in rh.curves["Ch2"]}
    assert branches == {"up+", "down+", "down-", "up-"}
    # normal -> SC order: |H| decreasing along every curve
    for c in rh.curves["Ch2"]:
        assert c.x[0] > c.x[-1]


def test_symmetrize_removes_odd_term(synth_dir, truth):
    data = load_ppms(synth_dir / "synthetic_RH.csv")
    s = BlockSettings(symmetrize=True)
    br = detect_blocks(data, s)
    curves = build_curves(data, br, s)
    names = {c.branch for c in curves["Ch2"]}
    assert names == {"sym-inc", "sym-dec"}
    c = curves["Ch2"][0]
    # the odd-in-H term (1 %/T at 8 T) cancels: Rn back to 100 Ohm
    assert abs(c.R[0] - truth.rn_a) < 0.2


def test_dat_equals_csv(synth_dir, tmp_path):
    from hc2 import synth

    df = synth.make_rt()
    synth.write_csv(df, tmp_path / "a.csv")
    synth.write_dat(df, tmp_path / "a.dat")
    a, b = load_ppms(tmp_path / "a.csv"), load_ppms(tmp_path / "a.dat")
    pd.testing.assert_frame_equal(a.df, b.df)
    assert any("[Data]" in n for n in b.notes)


def test_column_matching_is_case_insensitive(tmp_path):
    p = tmp_path / "x.csv"
    T = np.linspace(8, 2, 50)
    pd.DataFrame({"temperature (K)": T, "MAGNETIC FIELD (Oe)": 1000.0, "bridge 1 resistance (ohms)": T}).to_csv(
        p, index=False)
    d = load_ppms(p)
    assert list(d.channels) == ["Ch1"]
    assert np.allclose(d.df["H"], 0.1)


def test_channel_rename(synth_dir):
    s = Settings(channel_names={"Ch2": "film A"})
    a = analyse_file(synth_dir / "synthetic_RT.csv", s)
    assert a.channel_name("Ch2") == "film A"
    assert set(a.criteria.loc[a.criteria["channel"] == "Ch2", "channel_name"]) == {"film A"}
