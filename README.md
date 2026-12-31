# irmodels-rs

Single-curve interest-rate derivatives in Rust. Price physically settled Bermudan swaptions by two-dimensional G2++ ADI, fit co-terminal European premiums, or estimate exercise bounds under Cheyette and forward market dynamics.

## Run

Use stable Rust with Cargo. These examples price a 5Y × 5Y European payer and a Bermudan payer exercisable at years two through five. Both use the [committed Federal Reserve extract](data/MANIFEST.md).

```sh
cargo build --locked --release --bin irmodels
target/release/irmodels --date 2026-12-18 data/gsw.csv .08 .4 .012 .009 -.55 payer .03 5,6,7,8,9,10 european
target/release/irmodels --date 2026-12-18 data/gsw.csv .08 .4 .012 .009 -.55 payer .05 2,3,4,5,6,7,8,9,10 0,1,2,3
```

After the curve path, pass `a b sigma eta rho`, `payer` or `receiver`, decimal strike, dates in years including maturity, and either `european` or zero-based exercise indices. Accruals are differences in year fractions. Prices are per unit notional.

- With `--date`, supply CSV or a JSON array of records containing `Date` (YYYY-MM-DD) and `SVENY01` through `SVENY10`. These ten annual zero yields are **percent**, continuously compounded. JSON null, empty strings, NA, NaN strings and dots mark incomplete curves. The reader rejects malformed dates, duplicate dates and invalid discounts. A missing tenor disqualifies that date.
- Without `--date`, supply whitespace-separated years and discount factors starting with `0 1`. Both input paths use log-linear discounts, extending the end segment outside the supplied range.

## Library

Add `irmodels-core` as a path dependency from `crates/irmodels-core`. The same model grid drives coupons and exercise.

```rust
use irmodels_core::{Result, market::Fmm, mc::{Bounds, Config},
                    products::{price, Product}};

fn bermudan(model: &Fmm, config: Config, exercise: &[usize],
            end: usize, strike: f64) -> Result<Bounds> {
    price(model, Product::Bermudan { exercise, end, strike, payer: true }, config)
}
```

Construct `Fmm::new` with a curve, times starting at zero, one loading vector per interval, a `Sabr` specification and substeps per interval. `Cheyette::new` accepts two mean reversions, two volatilities, correlation, two local skews, volatility of volatility and substeps after the curve and times. Both implement `Model`.

- `Product::CmsSpread` pays the positive part of the first par rate less the second and the strike, at fixing.
- `Product::CallableRange` pays the annual coupon times the period fraction when the fixing is in `[low, high)`. The issuer can redeem at par after a coupon. Include maturity as the last call. FMM uses the realized compounded rate. LMM and Cheyette use the start-of-period fixing.
- `mc::Config` controls training, outer paths, inner paths per decision and seed. Bounds and standard errors are from the holder's perspective.

## Numerical methods

**G2++.** The short rate is a curve-fitting shift plus two correlated OU factors. For mean reversion $k$, the bond loading is $B_k(t)=(1-e^{-kt})/k$, with limit $t$ at zero. The [G2 bond convention](https://github.com/lballabio/QuantLib/blob/master/ql/models/shortrate/twofactormodels/g2.cpp) uses integrated short-rate variance. The Bermudan solver works in centered factors under the last exercise bond measure. Two Douglas half-steps damp each exercise kink before Craig–Sneyd splitting with a central mixed derivative and prefactored tridiagonal solves.

**Calibration.** Supply `calibration::calibrate` with one payment schedule and weighted `Quote` premiums indexed by their first date. Each expiry-forward bond is a normalized exponential of two independent normals. A bracketed exercise root and conditional Gaussian CDF reduce pricing to one-dimensional quadrature. Levenberg–Marquardt fits log-positive parameters and Fisher-transformed correlation. The free mask follows `a, b, sigma, eta, rho`. Each damped step solves an augmented least-squares system by pivoted Householder QR. Inspect `rank` of the undamped Jacobian alongside `converged`, weighted RMSE and weighted residuals. A small premium error can coexist with weak parameter identification. The conditional pricer handles expiry today, zero volatility, single payments and signed coupons. For a negative strike the terminal redemption must dominate the earlier negative coupons along a monotone conditioning direction, or the contract must exercise deterministically.

**Forward market model.** Following the [Lyashenko–Mercurio forward-rate framework](https://www.risk.net/media/download/1046981/download), the diffusion vector is $D_i=α γ_i(F_i+s)^β λ_i$. Terminal-measure drift is $-D_i \cdot \sum_{j>i} \delta_j D_j/(1+\delta_j F_j)$. Linear decay $γ_i$ during accrual uses a Brownian bridge term. Shifted log-Euler uses a common lognormal volatility multiplier with factor leverage. `fixing_in_advance()` freezes each forward at reset.

**Cheyette.** Bond prices are initial forward discounts times $\exp(-B^T x-B^T Y B/2)$. The covariance state evolves by $dY=(ΣΣ^T-KY-YK)dt$. Under the terminal measure, the shifted factor $x+YB(t,T_N)$ follows an OU transition with volatility frozen each substep. Each factor's local scale is the positive part of one plus skew times the sum of factors, multiplied by an independent lognormal volatility process.

**Exercise.** Longstaff–Schwartz uses standardized quadratic predictors and column-pivoted Householder QR. Independent evaluation paths estimate the policy value. [Andersen–Broadie](https://www.columbia.edu/~mnb2/broadie/Assets/primal_dual_ms_2004.pdf) inner rollouts estimate continuation at each decision for the dual martingale. The bounds hold in expectation for the discretized problem. Sampling errors condition on the fitted policy and exclude time discretization error.

`products::diagnostics` retains the paired lower and upper path values and the regression ranks. `standard_errors` returns lower, upper and gap errors. HC0–HC3 apply to an intercept-only estimate, so HC1 and HC2 coincide. CRV1 uses the cluster count correction, CRV2 adjusts for cluster leverage, and CRV3 uses delete-cluster differences from the full estimate. Supply meaningful cluster IDs. Bartlett HAC uses the supplied path order. The seeded bootstrap resamples outer pairs together. None of these methods refits the stopping policy.

## Treasury history and valuation

The [Federal Reserve Board series](https://www.federalreserve.gov/data/nominal-yield-curve.htm) consists of fitted nominal Treasury zero yields. Of 17,093 dates, 13,806 have all ten annual tenors. The forward par rate is 100 times the difference between year-five and year-ten discounts divided by the sum of discounts for years six through ten. Extrema refer to the complete sample.

<!-- measurements -->
| Observation | Date | 1Y zero (%) | 10Y zero (%) | 5Y × 5Y par (%) |
| --- | --- | ---: | ---: | ---: |
| First complete | 1971-08-16 | 5.7319 | 6.2951 | 6.5664 |
| Lowest 10Y | 2020-08-04 | 0.1335 | 0.5202 | 0.8200 |
| Highest 10Y | 1981-09-25 | 15.5129 | 14.9398 | 15.8979 |
| Last complete | 2026-12-18 | 4.7105 | 5.0185 | 5.3737 |

### Historical repricing on Apple M5 Max

| Engine | Median ms | Time / Rust | PV sum | Absolute sum difference | Max absolute PV difference |
| --- | ---: | ---: | ---: | ---: | ---: |
| Rust | 2.5163 | 1.00× | 13277.680396641346 | 0 | 0 |
| Clang C | 2.5830 | 1.03× | 13277.680396641346 | 0 | 1.67e-16 |
| NumPy / SciPy | 50.6449 | 20.13× | 13277.680396641346 | 0 | 4.44e-16 |

Across 36 independent SciPy integrations the largest batch error was 9.18e-12 per unit notional. Direct Gauss-Hermite integration over the entire book gave a maximum difference of 3.09e-11. On 2026-12-18 the 5Y × 5Y payer was 0.0824772788 by SciPy, 0.0824772788 by Rust conditional integration and 0.0824762281 by ADI.

### Simulation on the last complete curve

The two retained factors explain 90.53% of sample variance across 241 daily changes in shifted log forwards.

| Scenario | Lower PV | Upper PV | Paired gap SE |
| --- | ---: | ---: | ---: |
| Gaussian Cheyette Bermudan | 0.0419891 | 0.0440596 | 0.0000576 |
| FMM CMS spread | 0.0028415 | 0.0028415 | 0.0000000 |
| FMM callable range | 0.9067916 | 0.9089488 | 0.0000652 |
| LMM callable range | 0.9102305 | 0.9136249 | 0.0000847 |

The corresponding G2++ Bermudan ADI price is 0.0425908.
<!-- end measurements -->

### What the comparison measures

Each engine reprices nine annual payer swaptions per complete curve, 124,254 prices in all. Expiries run from year one to nine and every swap ends at year ten. Strike is 3%. G2++ parameters are the example values above. The observations are Treasury curves. All derivative prices are model scenarios.

`batch::PayerTable` integrates one Gaussian direction with 32 midpoint nodes over [−8, 8]. The other uses exact normal tail moments tabulated on 1,024 intervals over [−10, 10]. A derivative of the central exercise boundary predicts the next bracket. The engines check it and use bisection on misses, then interpolate the truncated portfolio value with cubic Hermite polynomials. Rust and C warm-start across dates. NumPy solves the central roots in vectorized batches. All use nine workers. Native implementations partition by date and NumPy by expiry.

The [measurement record](benchmarks/results.json) contains nine in-process samples after one warmup. Timing includes worker creation, valuation and writing the price arrays. File I/O, compilation, program launch, table construction, checksums, ADI, calibration and simulation are outside the timer. Rust uses native CPU code generation, fat LTO and one codegen unit. Clang uses `-O3 -mcpu=native` on this Arm host. Rscript was absent from PATH. Time / Rust divides each median by the Rust median. Small native differences are sensitive to scheduling. These are independent implementations of this pricing kernel, with no timing claim for QuantLib or vendor systems.

The untimed simulation uses 4,096 training paths, 8,192 outer paths, eight conditional rollouts and seed 537. Gaussian Cheyette uses the example G2 parameters and the second CLI contract. The market models use the two leading principal components of 2026 daily changes in log annual forwards shifted by 0.02. Sample covariance is annualized by 252. The historical loadings are a scenario assumption. Beta is one, volatility of volatility is 0.15, leverage is zero and there are four substeps per year. The spread pays the positive part of the eight-year less three-year par rate at year two. The note pays 5% annually for fixings in [4%, 6%) with par calls at years two through five. The spread has one decision, so its gap is zero even though the price has sampling error.

## Local verification

Run `./scripts/verify.sh` with Rust, rustfmt, Clippy, Clang, Python, NumPy and SciPy. The script prefers the staged scientific environment and can resolve Python dependencies with uv. It checks tracked files, runs the release suite and regenerates the receipt and tables. It compares every PV and the accurately summed book checksum within 1e−10. It also checks direct 24-node Gauss-Hermite prices across the book, adaptive SciPy integration on four curves, signed strikes, deterministic limits, JSON ingestion and paired standard errors. All verification runs locally.

## Limits

This is a single-curve model library. There is no holiday calendar, overnight observation shift, multi-curve basis, Markov-functional smile engine or live market feed. FMM evolves period-level compounded rates with up to 32 factors. Premium calibration requires user-supplied option quotes. Treasury data cannot establish an implied volatility surface. The fast table requires positive projected loadings and annual payer schedules ending within ten years. Use the conditional pricer for other schedules. Check grid convergence near extreme correlations and vary substeps and simulation budgets before relying on results. No live desk portfolio or vendor reconciliation is included.
