"""Run a historical G2 book, check every PV, then render the local receipt."""

import csv
import hashlib
import json
import math
import os
import platform
import shutil
import statistics
import subprocess
import tempfile
import time
from concurrent.futures import ThreadPoolExecutor
from datetime import UTC, datetime
from pathlib import Path

import numpy as np
import scipy
from scipy.integrate import quad
from scipy.optimize import brentq
from scipy.special import ndtr

DATA = Path("data/gsw.csv")
SHA = "a7c03b311dd936d73bfc32d760a9c0c5f3edd1c4dda69c036ac6497ba09d89e8"
PARAMS = [0.08, 0.4, 0.012, 0.009, -0.55]
STRIKE = 0.03
CLI = "target/release/irmodels"


def output(*args):
    return subprocess.check_output(args, text=True).strip()


def history():
    assert hashlib.sha256(DATA.read_bytes()).hexdigest() == SHA
    with DATA.open() as stream:
        rows = list(csv.DictReader(stream))
    dates = np.array([r["Date"] for r in rows])
    assert len(rows) == 17093 and (dates[1:] > dates[:-1]).all()
    yields = np.genfromtxt(DATA, delimiter=",", skip_header=1, usecols=range(1, 11))
    mask = np.isfinite(yields).all(axis=1)
    assert mask.sum() == 13806
    return dates[mask], yields[mask], np.exp(-yields[mask] * np.arange(1, 11) / 100)


def loading(k, t):
    return -np.expm1(-k * t) / k


def factors(expiry, strike=STRIKE):
    k = np.array(PARAMS[:2])
    vol = np.array(PARAMS[2:4])
    cov = np.outer(vol, vol) * loading(np.add.outer(k, k), expiry)
    cov[0, 1] *= PARAMS[4]
    cov[1, 0] = cov[0, 1]
    tenors = np.arange(1, 11 - expiry)
    v, u = (loading(k, tenors[:, None]) @ np.linalg.cholesky(cov)).T
    cash = np.full(len(tenors), strike)
    cash[-1] += 1
    return u, v, cash * np.exp(-0.5 * (u**2 + v**2))


def density(x):
    return np.exp(-0.5 * x**2) / math.sqrt(2 * math.pi)


def independent(df, expiry, strike=STRIKE):
    # No lookup tables. Integrate the conditional expectation by adaptive quadrature.
    u, v, cash = factors(expiry, strike)
    d = df[expiry - 1]

    def integrand(x):
        a = df[expiry:] * cash * np.exp(-u * x)
        y = brentq(lambda z: a @ np.exp(-v * z) - d, -100, 100)
        pv = d * ndtr(-y) - (a * np.exp(v**2 / 2)) @ ndtr(-y - v)
        return density(x) * pv

    return quad(integrand, -10, 10, epsabs=1e-13, epsrel=1e-12)[0]


X = np.arange(-7.75, 8, 0.5)[:, None]
WX = density(X[:, 0]) * 0.5
Y, DY = np.linspace(-10, 10, 1025, retstep=True)
MASS, PDF = ndtr(-Y), density(Y)


def table(expiry):
    u, v, cash = factors(expiry)
    bonds = np.exp(-Y[:, None] * v)
    tails = ndtr(-Y[:, None] - v) * np.exp(0.5 * v**2)
    return expiry, cash * np.exp(-X * u), bonds, tails, u, v


def numpy_kernel(job):
    (k, factors_x, bonds, tails, u, v), df, out = job
    for start in range(0, len(df), 4096):
        block = df[start : start + 4096]
        d = block[:, k - 1, None]
        cash = factors_x * block[:, None, k:]

        def dot(matrix, idx, cash=cash):
            return np.einsum("ijk,ijk->ij", cash, matrix[idx])

        def bisect(rows, discounts):
            lo = np.zeros(len(rows), dtype=np.int32)
            for exponent in reversed(range(10)):
                mid = lo + (1 << exponent)
                pv = np.einsum("ij,ij->i", rows, bonds[mid])
                lo = np.where(pv > discounts, mid, lo)
            return lo

        center = cash[:, 16]
        idx = bisect(center, d[:, 0])
        weighted = center * bonds[idx]
        sx = np.einsum("ij,j->i", weighted, u)
        sy = np.einsum("ij,j->i", weighted, v)
        base = idx + (weighted.sum(axis=1) - d[:, 0]) / (sy * DY)
        guess = base[:, None] - (sx / (sy * DY))[:, None] * (X[:, 0] - X[16, 0])
        lo = np.clip(guess, 0, 1023).astype(np.int32)
        p = d - dot(bonds, lo)
        q = d - dot(bonds, lo + 1)
        miss = np.nonzero(((q < 0) & (lo < 1023)) | ((p > 0) & (lo > 0)))
        if miss[0].size:
            fix = cash[miss]
            disc = d[miss[0], 0]
            index = bisect(fix, disc)
            lo[miss] = index
            p[miss] = disc - np.einsum("ij,ij->i", fix, bonds[index])
            q[miss] = disc - np.einsum("ij,ij->i", fix, bonds[index + 1])
        hi = lo + 1
        z = np.clip(-p / (q - p), 0, 1)
        l = d * MASS[lo] - dot(tails, lo)
        r = d * MASS[hi] - dot(tails, hi)
        pv = l + (r - l) * z**2 * (3 - 2 * z)
        pv += DY * z * (1 - z) * (z * q * PDF[hi] - (1 - z) * p * PDF[lo])
        out[start : start + len(block)] = np.maximum(np.einsum("ij,j->i", pv, WX), 0)


def summarize(times, sums, values):
    if len(times) != 9 or min(times) <= 0 or len(set(sums)) != 1:
        raise ValueError("invalid or unstable samples")
    if values.size != 124254 or not np.isfinite(values).all() or values.min() < 0:
        raise ValueError("invalid book")
    checksum = math.fsum(values.flat)
    if abs(sums[0] - checksum) > 1e-8:
        raise ValueError("kernel output mismatch")
    return {
        "samples_ns": times,
        "median_ms": statistics.median(times) / 1e6,
        "checksum": checksum,
        "output_sha256": hashlib.sha256(values.tobytes()).hexdigest(),
    }


def measure(df):
    jobs = [(table(k), df, np.empty(len(df))) for k in range(1, 10)]
    times, sums = [], []
    for _ in range(10):
        start = time.perf_counter_ns()
        with ThreadPoolExecutor(max_workers=9) as pool:
            list(pool.map(numpy_kernel, jobs))
        times.append(time.perf_counter_ns() - start)
        values = np.stack([job[-1] for job in jobs])
        sums.append(float(values.sum()))
    return summarize(times[1:], sums[1:], values), values


def native(binary, name):
    samples = [line.split() for line in output(binary).splitlines()]
    ns, totals = zip(*samples)
    values = np.fromfile(f"target/{name}.bin", dtype="<f8").reshape(9, -1)
    return summarize(list(map(int, ns)), list(map(float, totals)), values), values


def cli(
    date, expiry, mode="european", params=PARAMS, path=DATA, strike=STRIKE, side="payer"
):
    dates = ",".join(map(str, range(expiry, 11)))
    return float(
        output(
            CLI, "--date", date, path, *map(str, params), side, str(strike), dates, mode
        )
    )


def direct_book(df):
    # Independent, untimed Gauss-Hermite rule. Evaluate bond exponentials and
    # normal tails directly at Newton roots, with no tabulation or warm start.
    x, weights = np.polynomial.hermite_e.hermegauss(24)
    weights /= math.sqrt(2 * math.pi)
    values = np.empty((9, len(df)))
    for k in range(1, 10):
        u, v, cash = factors(k)
        for start in range(0, len(df), 1024):
            block = df[start : start + 1024]
            a = block[:, None, k:] * cash * np.exp(-x[:, None] * u)
            d = block[:, k - 1, None]
            y = np.zeros_like(a[:, :, 0])
            for _ in range(12):
                z = a * np.exp(-y[:, :, None] * v)
                diff = z.sum(axis=2) - d
                if np.max(np.abs(diff)) < 2e-14:
                    break
                y += diff / np.einsum("ijk,k->ij", z, v)
            else:
                raise ValueError("independent exercise root failed")
            tails = ndtr(-y[:, :, None] - v) * np.exp(0.5 * v**2)
            pv = d * ndtr(-y) - np.einsum("ijk,ijk->ij", a, tails)
            values[k - 1, start : start + len(block)] = np.einsum(
                "ij,j->i", pv, weights
            )
    return values


def validate(dates, yields, df, book):
    direct = direct_book(df)
    full_error = float(np.max(np.abs(direct - book)))
    assert full_error <= 1e-10, full_error
    errors = []
    for i in (0, yields[:, -1].argmin(), yields[:, -1].argmax(), len(df) - 1):
        for k in range(1, 10):
            exact = independent(df[i], k)
            errors.append(abs(exact - book[k - 1, i]))
    assert max(errors) < 1e-10, max(errors)
    date = dates[-1]
    exact = independent(df[-1], 5)
    european, adi = cli(date, 5), cli(date, 5, "0")
    assert abs(european - exact) < 1e-12 and abs(adi - exact) < 5e-5
    with tempfile.TemporaryDirectory() as tmp:
        path = Path(tmp) / "curve.json"
        row = {f"SVENY{i + 1:02d}": v for i, v in enumerate(yields[-1])}
        path.write_text(json.dumps([dict(row, Date=str(date))]))
        assert cli(date, 5, path=path) == european
    i = yields[:, -1].argmin()
    strike = -0.005
    signed = independent(df[i], 5, strike)
    payer = cli(dates[i], 5, strike=strike)
    receiver = cli(dates[i], 5, strike=strike, side="receiver")
    assert abs(payer - signed) < 1e-12
    assert (
        abs(payer - receiver - (df[i, 4] - df[i, -1] - strike * df[i, 5:].sum()))
        < 1e-12
    )
    for params in ([0, 0, 0, 0, 0], [0.1, 0.1, 0.01, 0.01, -1]):
        fwd = df[-1, 4] - df[-1, -1] - STRIKE * df[-1, 5:].sum()
        for mode in ("european", "0"):
            assert abs(cli(date, 5, mode, params) - max(fwd, 0)) < 1e-13
    return {
        "date": date,
        "expiry": 5,
        "scipy": exact,
        "rust_conditional": european,
        "rust_adi": adi,
        "batch": book[4, -1],
        "independent_cases": len(errors),
        "max_batch_error": max(errors),
        "full_book_max_error": full_error,
    }


def empirical(dates, yields, df):
    findings = []
    for i in (0, yields[:, -1].argmin(), yields[:, -1].argmax(), len(df) - 1):
        swap = (df[i, 4] - df[i, 9]) / df[i, 5:].sum()
        discount = [math.exp(-x * j / 100) for j, x in enumerate(yields[i], 1)]
        assert abs(swap - (discount[4] - discount[-1]) / sum(discount[5:])) < 1e-14
        findings.append(
            {
                "date": dates[i],
                "zero_1y_pct": yields[i, 0],
                "zero_10y_pct": yields[i, -1],
                "forward_5y5y_pct": 100 * swap,
            }
        )
    return findings


def risk(dates, df):
    # Annualize the sample covariance of daily shifted log-forward changes.
    recent = df[dates >= "2026-01-01"]
    forwards = np.column_stack([np.ones(len(recent)), recent[:, :-1]]) / recent - 1
    changes = np.diff(np.log(forwards + 0.02), axis=0)
    cov = np.cov(changes.T) * 252
    eigen, vectors = np.linalg.eigh(cov)
    vectors = vectors[:, -2:][:, ::-1]
    vectors *= np.sign(vectors[0])
    loads = vectors * np.sqrt(eigen[:-3:-1])
    raw = subprocess.check_output(
        ["target/release/kernel", "--diagnostics"],
        text=True,
        input=json.dumps(loads.tolist()),
    )
    risk = json.loads(raw)
    risk.update(
        forward_loadings=loads.tolist(),
        pca_dates=len(recent),
        pca_variance_share=eigen[-2:].sum() / eigen.sum(),
    )
    paths = np.fromfile("target/paired.bin", dtype="<f8").reshape(-1, 2)
    n = len(paths)
    assert n == risk["outer"] and np.all(paths[:, 1] >= paths[:, 0])
    pairs = np.column_stack([paths, paths[:, 1] - paths[:, 0]])
    stats = risk["cheyette"]
    assert (
        stats["lower"] - 5 * stats["lower_se"]
        <= risk["adi"]
        <= stats["upper"] + 5 * stats["upper_se"]
    )
    assert risk["cms"]["lower"] == risk["cms"]["upper"]
    for key in ("rfr_note", "lmm_note"):
        assert 0 < risk[key]["lower"] <= risk[key]["upper"]
    residuals = pairs - pairs.mean(axis=0)
    ss = (residuals**2).sum(axis=0)
    grouped = residuals.reshape(-1, 64, 3).sum(axis=1)
    g = len(grouped)
    cluster_se = np.std(grouped, axis=0, ddof=1) * math.sqrt(g) / n
    hac = ss.copy()
    for lag in range(1, 5):
        hac += 2 * (1 - lag / 5) * np.sum(residuals[:-lag] * residuals[lag:], axis=0)
    # For equal-size clusters CRV1, CRV2 and CRV3 coincide for a mean.
    conventional = pairs.std(axis=0, ddof=1) / math.sqrt(n)
    expected = {
        "HC0": np.sqrt(ss) / n,
        "HC1": conventional,
        "HC2": conventional,
        "HC3": np.sqrt(ss) / (n - 1),
        "CRV1": cluster_se,
        "CRV2": cluster_se,
        "CRV3": cluster_se,
        "HAC4": np.sqrt(hac) / n,
    }
    for key, value in expected.items():
        np.testing.assert_allclose(risk["errors"][key], value, rtol=1e-10, atol=1e-15)
    np.testing.assert_allclose(risk["errors"]["bootstrap"], conventional, rtol=0.25)
    np.testing.assert_allclose(
        conventional, [stats[x] for x in ("lower_se", "upper_se", "gap_se")]
    )
    return risk


def render(result):
    lines = [
        "| Observation | Date | 1Y zero (%) | 10Y zero (%) | 5Y × 5Y par (%) |",
        "| --- | --- | ---: | ---: | ---: |",
    ]
    labels = ("First complete", "Lowest 10Y", "Highest 10Y", "Last complete")
    for label, x in zip(labels, result["empirical"]):
        lines.append(
            f"| {label} | {x['date']} | {x['zero_1y_pct']:.4f} | "
            f"{x['zero_10y_pct']:.4f} | {x['forward_5y5y_pct']:.4f} |"
        )
    lines += [
        "",
        f"### Historical repricing on {result['cpu']}",
        "",
        "| Engine | Median ms | Time / Rust | PV sum | Absolute sum difference | Max absolute PV difference |",
        "| --- | ---: | ---: | ---: | ---: | ---: |",
    ]
    for label, key in (
        ("Rust", "rust"),
        ("Clang C", "clang"),
        ("NumPy / SciPy", "numpy"),
    ):
        x = result["runs"][key]
        lines.append(
            f"| {label} | {x['median_ms']:.4f} | {x['rust_speedup']:.2f}× | "
            f"{x['checksum']:.17g} | {x['checksum_diff']:.3g} | {x['max_abs_diff']:.3g} |"
        )
    check = result["independent_prices"]
    lines += [
        "",
        (
            f"Across {check['independent_cases']} independent SciPy integrations the largest "
            f"batch error was {check['max_batch_error']:.3g} per unit notional. "
            f"Direct Gauss-Hermite integration over the entire book gave a maximum "
            f"difference of {check['full_book_max_error']:.3g}. "
            f"On {check['date']} the 5Y × 5Y payer was {check['scipy']:.10f} by SciPy, "
            f"{check['rust_conditional']:.10f} by Rust conditional integration and "
            f"{check['rust_adi']:.10f} by ADI."
        ),
    ]
    sim = result["simulation"]
    lines += [
        "",
        "### Simulation on the last complete curve",
        "",
        (
            f"The two retained factors explain {sim['pca_variance_share']:.2%} of sample variance "
            f"across {sim['pca_dates'] - 1} daily changes in shifted log forwards."
        ),
        "",
        "| Scenario | Lower PV | Upper PV | Paired gap SE |",
        "| --- | ---: | ---: | ---: |",
    ]
    for key, label in (
        ("cheyette", "Gaussian Cheyette Bermudan"),
        ("cms", "FMM CMS spread"),
        ("rfr_note", "FMM callable range"),
        ("lmm_note", "LMM callable range"),
    ):
        b = sim[key]
        lines.append(
            f"| {label} | {b['lower']:.7f} | {b['upper']:.7f} | {b['gap_se']:.7f} |"
        )
    lines += ["", f"The corresponding G2++ Bermudan ADI price is {sim['adi']:.7f}."]
    return "\n".join(lines)


def main():
    if not __debug__:
        raise RuntimeError("verification requires Python assertions")
    dates, yields, df = history()
    rust, book = native("target/release/kernel", "rust")
    clang, c_values = native("target/reference", "clang")
    numpy, n_values = measure(df)
    checks = validate(dates, yields, df, book)
    simulation = risk(dates, df)
    runs = {"rust": rust, "clang": clang, "numpy": numpy}
    for (key, run), values in zip(runs.items(), (book, c_values, n_values)):
        run["max_abs_diff"] = float(np.max(np.abs(book - values)))
        run["checksum_diff"] = abs(run["checksum"] - rust["checksum"])
        run["rust_speedup"] = run["median_ms"] / rust["median_ms"]
        print(key, run)
        assert max(run["max_abs_diff"], run["checksum_diff"]) <= 1e-10
    cpu = platform.processor()
    if platform.system() == "Darwin":
        cpu = output("sysctl", "-n", "machdep.cpu.brand_string")
    native_flag = (
        "-mcpu=native"
        if platform.machine() in ("arm64", "aarch64")
        else "-march=native"
    )
    result = {
        "utc": datetime.now(UTC).isoformat(),
        "cpu": cpu,
        "host": platform.platform(),
        "logical_cpus": os.cpu_count(),
        "python": platform.python_version(),
        "numpy": np.__version__,
        "scipy": scipy.__version__,
        "Rscript": shutil.which("Rscript"),
        "rustc": output("rustc", "-V"),
        "clang": output("clang", "--version").splitlines()[0],
        "flags": f"cargo --release -C target-cpu=native, clang -O3 {native_flag} -pthread -std=c11",
        "warmup": 1,
        "workers": 9,
        "data": str(DATA),
        "sha256": SHA,
        "complete_dates": len(df),
        "prices": book.size,
        "first": dates[0],
        "last": dates[-1],
        "parameters": PARAMS,
        "strike": STRIKE,
        "workload": "Annual G2 payer expiries 1 through 9, maturity 10, 32 x 1024 conditional table",
        "empirical": empirical(dates, yields, df),
        "independent_prices": checks,
        "simulation": simulation,
        "runs": runs,
    }
    receipt = Path("benchmarks/results.json")
    receipt.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")
    readme = Path("README.md")
    before, table_text = readme.read_text().split("<!-- measurements -->")
    _, after = table_text.split("<!-- end measurements -->")
    readme.write_text(
        before
        + "<!-- measurements -->\n"
        + render(json.loads(receipt.read_text()))
        + "\n<!-- end measurements -->"
        + after
    )


if __name__ == "__main__":
    main()
