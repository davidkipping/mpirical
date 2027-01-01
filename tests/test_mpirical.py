import numpy as np
import pytest

import mpirical
from mpirical import OutOfRangeError


def test_typical_star():
    r = mpirical.estimate(100.0, 0.05, 6.50, 0.02, seed=1)      # M_K = 6.5
    assert 0.34 < r.mass.median < 0.42
    assert 0.34 < r.radius.median < 0.40
    assert 0.02 < r.mass.frac < 0.06
    assert r.samples["mass"].size == 100_000
    assert np.isclose(r.density_cgs.median, 1.4097 * r.density.median, rtol=1e-3)


def test_reproducible():
    a = mpirical.estimate(50.0, 0.05, 8.5, 0.02, seed=3)
    b = mpirical.estimate(50.0, 0.05, 8.5, 0.02, seed=3)
    assert a.mass.mean == b.mass.mean


@pytest.mark.parametrize("args", [
    (100.0, 0.05, 3.5, 0.02),     # M_K 3.5: too bright
    (100.0, 0.05, 10.8, 0.02),    # M_K 10.8: too faint
    (10.0, 2.0, 8.0, 0.02),       # parallax S/N 5
    (100.0, 0.05, 6.5, 0.2),      # Ks error too large
    (-5.0, 0.05, 6.5, 0.02),      # negative parallax
    (100.0, 0.0, 6.5, 0.02),      # zero error
    (100.0, float("nan"), 6.5, 0.02),
])
def test_refused(args):
    with pytest.raises(OutOfRangeError):
        mpirical.estimate(*args)


def test_refused_near_edge():
    # median M_K 10.49 is inside, but with a 0.08 mag error about 45% of the samples fall beyond 10.5
    with pytest.raises(OutOfRangeError):
        mpirical.estimate(100.0, 0.05, 10.49, 0.08)


def test_edges_accepted():
    mpirical.estimate(100.0, 0.01, 4.06, 0.02, seed=0)
    mpirical.estimate(100.0, 0.01, 10.44, 0.02, seed=0)


def test_table(tmp_path):
    f = tmp_path / "in.csv"
    f.write_text("name,parallax,parallax_err,ks,ks_err\nA,100,0.05,6.5,0.02\nB,100,0.05,11.0,0.02\n")
    o = tmp_path / "out.csv"
    assert mpirical.estimate_table(f, o, n_samples=20_000) == 1
    txt = o.read_text().splitlines()
    assert txt[1].startswith("A,") and ",ok," in txt[1]
    assert "refused" in txt[2]


def test_relation():
    r = mpirical.relation([5.0, 7.0, 9.0])
    assert np.all(np.diff(r["mass"]) < 0) and np.all(np.diff(r["radius"]) < 0)
    with pytest.raises(OutOfRangeError):
        mpirical.relation([11.0])
    for bad in ([np.nan], [5.0, np.nan], [np.inf], []):
        with pytest.raises(OutOfRangeError):
            mpirical.relation(bad)


def test_table_bad_rows_are_refused_not_fatal(tmp_path):
    f = tmp_path / "in.csv"
    f.write_text("name,parallax,parallax_err,ks,ks_err\nA,100,0.05,6.5,0.02\nC,100,0.05,6.5\nD,100,abc,6.5,0.02\n"
                 "E,100,0.05,6.5,0.02,extra\n")
    o = tmp_path / "out.csv"
    assert mpirical.estimate_table(f, o, n_samples=20_000) == 2
    import csv
    rows = list(csv.DictReader(open(o)))
    assert [r["status"][:7] for r in rows] == ["ok", "refused", "refused", "ok"]


def test_table_clashing_column_kept(tmp_path):
    f = tmp_path / "in.csv"
    f.write_text("name,mass,parallax,parallax_err,ks,ks_err\nA,0.31,100,0.05,6.5,0.02\n")
    o = tmp_path / "out.csv"
    mpirical.estimate_table(f, o, n_samples=20_000)
    import csv
    hdr = next(csv.reader(open(o)))
    assert hdr.count("mass") == 1 and "input_mass" in hdr
    row = next(csv.DictReader(open(o)))
    assert row["input_mass"] == "0.31" and row["mass"] != "0.31"


@pytest.mark.parametrize("n", [0, -1, 50, 2.5, True])
def test_bad_sample_count(n):
    with pytest.raises(ValueError):
        mpirical.estimate(100.0, 0.05, 6.5, 0.02, n_samples=n)


def test_non_numeric_input_is_out_of_range():
    with pytest.raises(OutOfRangeError):
        mpirical.estimate("abc", 0.05, 6.5, 0.02)
    with pytest.raises(OutOfRangeError):
        mpirical.estimate(None, 0.05, 6.5, 0.02)
    r = mpirical.estimate("100", "0.05", "6.5", "0.02", seed=1)    # numeric strings are accepted
    assert 0.34 < r.mass.median < 0.42


def test_table_spaced_header_and_bom(tmp_path):
    for name, text in (("spaced.csv", "name, parallax, parallax_err, ks, ks_err\nA, 100, 0.05, 6.5, 0.02\n"),
                       ("bom.csv", "\ufeffparallax,parallax_err,ks,ks_err\n100,0.05,6.5,0.02\n")):
        f = tmp_path / name
        f.write_text(text, encoding="utf-8")
        o = tmp_path / ("out_" + name)
        assert mpirical.estimate_table(f, o, n_samples=20_000) == 0


def test_cli_errors(tmp_path, capsys):
    from mpirical.cli import main
    assert main(["--table", str(tmp_path / "nope.csv"), str(tmp_path / "o.csv")]) == 1
    with pytest.raises(SystemExit):
        main(["-n", "0", "100", "0.05", "6.5", "0.02"])


def test_bad_seed(tmp_path):
    for s in (-1, 2.5, True):
        with pytest.raises(ValueError):
            mpirical.estimate(100.0, 0.05, 6.5, 0.02, seed=s)
    f = tmp_path / "in.csv"
    f.write_text("parallax,parallax_err,ks,ks_err\n100,0.05,6.5,0.02\n")
    with pytest.raises(ValueError):
        mpirical.estimate_table(f, tmp_path / "o.csv", n_samples=1000, seed=-1)
    from mpirical.cli import main
    with pytest.raises(SystemExit):
        main(["100", "0.05", "6.5", "0.02", "--seed", "-1"])


def test_table_duplicate_header(tmp_path):
    f = tmp_path / "in.csv"
    f.write_text("name,name,parallax,parallax_err,ks,ks_err\na,x,100,0.05,6.5,0.02\n")
    with pytest.raises(ValueError, match="repeats"):
        mpirical.estimate_table(f, tmp_path / "o.csv", n_samples=1000)


def test_edge_decision_is_deterministic():
    # plx 100 +- 0.01 mas, Ks error 0.02: M_K 10.46 has P(outside) = 2.3% (accepted), 10.462 has 2.9% (refused)
    for seed in range(5):
        for n in (100, 1000, 100_000):
            mpirical.estimate(100.0, 0.01, 10.46, 0.02, seed=seed, n_samples=n)
            with pytest.raises(OutOfRangeError):
                mpirical.estimate(100.0, 0.01, 10.462, 0.02, seed=seed, n_samples=n)
    from mpirical.core import fraction_outside
    assert abs(fraction_outside(100.0, 0.01, 10.46, 0.02) - 0.02275) < 2e-4


def test_seed_types():
    mpirical.estimate(100.0, 0.05, 6.5, 0.02, seed=np.int64(3), n_samples=1000)
    with pytest.raises(ValueError):
        mpirical.estimate(100.0, 0.05, 6.5, 0.02, seed=1.0)


def test_draws_file_checks(tmp_path):
    from mpirical.core import _load_draws
    import importlib.resources as res
    txt = res.files("mpirical").joinpath("data/mpirical_draws.csv").read_text().splitlines()
    body = [ln for ln in txt if not ln.startswith("#")]
    spaced = tmp_path / "spaced.csv"
    spaced.write_text("\n".join([body[0].replace(",", ", ")] + body[1:50]))
    D = _load_draws(str(spaced))
    assert D["a"].shape[1] == 8 and D["r"].shape[1] == 6
    r1 = mpirical.estimate(100.0, 0.05, 6.5, 0.02, seed=1, draws_file=str(spaced))
    assert 0.34 < r1.mass.median < 0.42
    cols = body[0].split(",")
    bad = tmp_path / "gap.csv"
    keep = [i for i, c in enumerate(cols) if c != "a3"]
    bad.write_text("\n".join(",".join(row.split(",")[i] for i in keep) for row in body[:50]))
    with pytest.raises(ValueError, match="no gaps"):
        _load_draws(str(bad))


@pytest.mark.parametrize("args,truth", [((100, 10, 10.115, 0.001), 0.026199), ((100, 10, 10.19, 0.001), 0.062452),
                                        ((100, 1, 10.45, 0.05), None)])
def test_fraction_outside_accurate(args, truth):
    # reference values from a 400001-point integral over the parallax; the last case is checked against sampling
    from mpirical.core import fraction_outside
    got = fraction_outside(*args)
    if truth is None:
        rng = np.random.default_rng(0)
        p = args[0] + args[1] * rng.standard_normal(2_000_000)
        mk = args[2] + args[3] * rng.standard_normal(p.size) + 5 * np.log10(p / 100)
        truth = np.mean((mk < mpirical.MK_MIN) | (mk > mpirical.MK_MAX))
    assert abs(got - truth) < 1e-3


def test_table_internal_error_is_not_a_refusal(tmp_path, monkeypatch):
    import mpirical.table as t
    inp = tmp_path / "in.csv"
    inp.write_text("parallax,parallax_err,ks,ks_err\n100,0.1,6.5,0.02\n")
    def boom(*a, **k):
        raise ValueError("broken installation")
    monkeypatch.setattr(t, "estimate", boom)
    with pytest.raises(ValueError, match="broken installation"):
        t.estimate_table(inp, tmp_path / "out.csv")
