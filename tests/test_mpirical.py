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


# ------------------------------------------------------------------------------------ skew-normal (--rhodist)
def test_log_ndtr():
    import math
    from mpirical.skewnorm import log_ndtr
    x = np.linspace(-6, 6, 241)
    ref = np.log([0.5 * math.erfc(-v / math.sqrt(2)) for v in x])
    assert np.max(np.abs(log_ndtr(x) - ref)) < 1e-6
    # far tail: log Phi(x) ~ -x^2/2 - log(-x) - log sqrt(2 pi) - 1/x^2
    x = -30.0
    assert abs(float(log_ndtr(x)) - (-x * x / 2 - math.log(-x) - 0.5 * math.log(2 * math.pi) - 1 / x ** 2)) < 1e-4


@pytest.mark.parametrize("shape", [0.0, 2.0, -4.0])
def test_skewnormal_fit_recovers_parameters(shape):
    from mpirical.skewnorm import SkewNormal, fit
    true = SkewNormal(4.0, 0.08, shape)
    f = fit(true.sample(200_000, rng=3))
    if shape != 0.0:   # near shape 0, loc and shape are poorly identified on their own (the distribution is not)
        assert abs(f.loc - true.loc) < 0.005 and abs(f.scale / true.scale - 1) < 0.03
    assert abs(f.mean - true.mean) < 1e-3 and abs(f.std / true.std - 1) < 0.01 and abs(f.skew - true.skew) < 0.03
    assert f.fit_error < 0.002


def test_skewnormal_matches_scipy():
    stats = pytest.importorskip("scipy.stats")
    from mpirical.skewnorm import SkewNormal, fit
    x = np.linspace(3.5, 4.5, 101)
    sn = SkewNormal(4.0, 0.07, 3.0)
    assert np.max(np.abs(sn.logpdf(x) - stats.skewnorm(3.0, 4.0, 0.07).logpdf(x))) < 1e-6
    y = stats.skewnorm(-2.0, 4.0, 0.05).rvs(50_000, random_state=2)
    a, loc, scale = stats.skewnorm.fit(y)
    f = fit(y)
    assert abs(f.shape - a) < 0.02 and abs(f.loc - loc) < 1e-4 and abs(f.scale - scale) < 1e-4


def test_rhodist_in_estimate():
    r0 = mpirical.estimate(100.0, 0.1, 6.5, 0.02, seed=4)
    assert r0.rhodist is None
    r = mpirical.estimate(100.0, 0.1, 6.5, 0.02, seed=4, rhodist=True)
    x = r.samples["log10_density_si"]
    assert np.allclose(x, np.log10(r.samples["density_cgs"] * 1000.0))
    sn = r.rhodist
    assert sn.fit_error < 0.01
    assert abs(sn.mean - x.mean()) < 0.002 and abs(sn.std / x.std() - 1) < 0.02
    assert "Skew-normal prior" in str(r)


def test_rhodist_cli_and_table(tmp_path, capsys):
    from mpirical.cli import main
    assert main(["100", "0.1", "6.5", "0.02", "--seed", "1", "--rhodist"]) == 0
    assert "log10(density / kg m^-3)" in capsys.readouterr().out
    inp = tmp_path / "in.csv"
    inp.write_text("name,parallax,parallax_err,ks,ks_err\nA,100,0.1,6.5,0.02\nB,100,0.1,20,0.02\n")
    import csv
    main(["--table", str(inp), str(tmp_path / "plain.csv")])
    assert "log10rho_si_loc" not in open(tmp_path / "plain.csv").readline()
    main(["--table", str(inp), str(tmp_path / "out.csv"), "--rhodist", "-n", "20000"])
    rows = list(csv.DictReader(open(tmp_path / "out.csv")))
    assert 3.9 < float(rows[0]["log10rho_si_loc"]) < 4.2 and float(rows[0]["log10rho_si_scale"]) > 0
    assert rows[1]["status"].startswith("refused") and rows[1]["log10rho_si_loc"] == ""


@pytest.mark.parametrize("shape", [0.0, -0.9, 3.0, -15.0])
def test_skewnormal_cdf_ppf(shape):
    from mpirical.skewnorm import SkewNormal
    sn = SkewNormal(4.0, 0.05, shape)
    u = np.array([1e-6, 0.025, 0.16, 0.5, 0.84, 0.975, 1 - 1e-6])
    assert np.max(np.abs(sn.cdf(sn.ppf(u)) - u)) < 1e-6          # ppf inverts cdf
    x = sn.sample(200_000, rng=7)
    assert np.max(np.abs(np.percentile(x, 100 * u[1:-1]) - sn.ppf(u[1:-1]))) < 0.02 * sn.scale   # sampling noise ~0.006 scale
    assert isinstance(sn.ppf(0.3), float) and isinstance(sn.logpdf(4.0), float) and isinstance(sn.cdf(4.0), float)
    assert sn.ppf(np.array([0.2, 0.7])).shape == (2,)


def test_skewnormal_cdf_ppf_match_scipy():
    stats = pytest.importorskip("scipy.stats")
    from mpirical.skewnorm import SkewNormal
    for a in (0.0, -0.9, 2.0, -8.0):
        sn, ref = SkewNormal(4.0, 0.05, a), stats.skewnorm(a, 4.0, 0.05)
        x, u = np.linspace(3.7, 4.3, 601), np.linspace(1e-4, 1 - 1e-4, 999)
        assert np.max(np.abs(sn.cdf(x) - ref.cdf(x))) < 1e-6
        assert np.max(np.abs(sn.ppf(u) - ref.ppf(u))) < 1e-5 * 0.05 * 10


def test_rhodist_as_multinest_prior_transform():
    # pymultinest passes a ctypes array and expects it filled in place
    import ctypes
    r = mpirical.estimate(100.0, 0.1, 6.5, 0.02, seed=1, rhodist=True)
    prior = r.rhodist
    out = []
    for u in np.linspace(0.001, 0.999, 999):
        cube = (ctypes.c_double * 1)(u)
        cube[0] = prior.ppf(cube[0])
        out.append(cube[0])
    out = np.array(out)
    assert np.all(np.diff(out) > 0)
    assert abs(np.median(out) - np.median(r.samples["log10_density_si"])) < 0.002
