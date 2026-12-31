"""Independent G2 quadrature and local three-language payoff benchmark."""
import json
import math
import platform
import statistics
import subprocess
import tempfile
import time
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import scipy
from scipy.integrate import quad
from scipy.optimize import brentq
from scipy.special import ndtr
from scipy.stats import norm


def output(*args):
    return subprocess.check_output(args, text=True).strip()


def loading(k, t):
    return -np.expm1(-k * t) / k


# Mathematical verification case, annual fixed leg, flat continuously compounded curve.
tenors = np.arange(1, 31, dtype=float)
k = np.array([0.08, 0.4])
vol = np.array([0.012, 0.009])
cov = np.outer(vol, vol) * loading(np.add.outer(k, k), 5)
cov[0, 1] *= -0.55
cov[1, 0] = cov[0, 1]
u, v = (loading(k, tenors[:, None]) @ np.linalg.cholesky(cov)).T
cash = np.full(30, 0.03)
cash[-1] += 1
w = cash * np.exp(-0.03 * tenors - 0.5 * (u**2 + v**2))
discount = math.exp(-0.15)


def conditional(x):
    a = w * np.exp(-u * x)
    y = brentq(lambda z: a @ np.exp(-v * z) - 1, -200, 200)
    return norm.pdf(x) * (ndtr(-y) - (a * np.exp(v**2 / 2)) @ ndtr(-y - v))


def verify_cli():
    exact = discount * quad(conditional, -10, 10, epsabs=1e-13, epsrel=1e-12)[0]
    with tempfile.NamedTemporaryFile(mode="w") as curve:
        curve.write(f"0 1\n35 {math.exp(-1.05)}\n")
        curve.flush()
        args = ["target/release/irmodels", curve.name, ".08", ".4", ".012",
                ".009", "-.55", "payer", ".03", ",".join(map(str, range(5, 36)))]
        european = float(output(*args, "european"))
        adi = float(output(*args, "0"))
    if not (abs(european - exact) < 1e-12 and abs(adi - exact) < 5e-5):
        raise ValueError((exact, european, adi))
    return dict(scipy=exact, rust_conditional=european, rust_adi=adi)


dx = 16 / 512
x = (np.arange(512) + 0.5) * dx - 8
weights = np.outer(norm.pdf(x) * dx, norm.pdf(x) * dx)
pv = np.empty_like(weights)
scratch = np.empty_like(weights)


def kernel():
    pv.fill(0)
    for a, b, c in zip(u, v, w):
        np.multiply.outer(c * np.exp(-a * x), np.exp(-b * x), out=scratch)
        pv[:] += scratch
    np.subtract(1, pv, out=pv)
    np.maximum(pv, 0, out=pv)
    pv[:] *= discount
    pv[:] *= weights
    return float(pv.sum())


def measure():
    kernel()
    for _ in range(9):
        start = time.perf_counter_ns()
        value = kernel()
        yield time.perf_counter_ns() - start, value


def native(binary):
    for line in output(binary).splitlines():
        ns, value = line.split()
        yield int(ns), float(value)


def summarize(samples):
    times, values = zip(*samples)
    if len(times) != 9 or min(times) <= 0 or len(set(values)) != 1:
        raise ValueError("invalid or unstable samples")
    return dict(samples_ns=times, median_ns=statistics.median(times),
                raw=values[0], checksum_1e12=round(values[0] * 10**12))


def main():
    prices = verify_cli()
    runs = dict(rust=summarize(native("target/release/kernel")),
                clang=summarize(native("target/reference")),
                numpy=summarize(measure()))
    for item in runs.values():
        if (item["checksum_1e12"] != runs["rust"]["checksum_1e12"]
                or abs(item["raw"] - runs["rust"]["raw"]) > 1e-13
                or abs(item["raw"] - prices["scipy"]) > 1e-5):
            raise ValueError(runs)
        item["rust_speedup"] = item["median_ns"] / runs["rust"]["median_ns"]
    cpu = platform.processor()
    if platform.system() == "Darwin":
        cpu = output("sysctl", "-n", "machdep.cpu.brand_string")
    result = dict(utc=datetime.now(timezone.utc).isoformat(), cpu=cpu,
                  host=platform.platform(), python=platform.python_version(),
                  numpy=np.__version__, scipy=scipy.__version__,
                  rustc=output("rustc", "-V"), clang=output("clang", "--version").splitlines()[0],
                  flags="cargo --release, clang -O3 -std=c11", warmup=1,
                  workload="G2 payer 5y x 30y, 512 by 512 midpoint grid, 30 annual flows",
                  independent_prices=prices, runs=runs)
    Path("benchmarks/results.json").write_text(json.dumps(result, indent=2) + "\n")
    readme = Path("README.md")
    before, table = readme.read_text().split("<!-- measurements -->")
    _, after = table.split("<!-- end measurements -->")
    rows = [f"Measured on {cpu}.", "", "| Implementation | Median (ms) | Time / Rust |",
            "| --- | ---: | ---: |"]
    for label, key in (("Rust", "rust"), ("Clang C", "clang"), ("NumPy", "numpy")):
        item = runs[key]
        rows.append(f"| {label} | {item['median_ns']/1e6:.3f} | {item['rust_speedup']:.3f}× |")
    readme.write_text(before + "<!-- measurements -->\n" + "\n".join(rows)
                      + "\n<!-- end measurements -->" + after)
    for name, item in runs.items():
        print(f"{name} {item['median_ns']/1e6:.3f} ms {item['rust_speedup']:.3f}x "
              f"checksum {item['checksum_1e12']}")


if __name__ == "__main__":
    main()
