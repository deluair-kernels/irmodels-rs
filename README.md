# irmodels-rs

Single-curve interest-rate derivatives in Rust. Price physically settled Bermudan swaptions by two-dimensional G2++ ADI, fit co-terminal European premiums, or estimate exercise bounds under Cheyette and forward market dynamics. The Cargo workspace has no external Rust dependencies.

## Run

Use a current stable Rust toolchain. Supply a whitespace-delimited curve with one year fraction and discount factor per line, starting at `0 1`. Discount factors are log-linearly interpolated and extrapolated using the end segments. Rates are decimal, accruals are differences in year fractions, and prices are per unit notional.

```sh
cargo build --release --bin irmodels
target/release/irmodels curve.txt 0.08 0.4 0.012 0.009 -0.55 payer 0.03 1,2,3,4,5 0,1,2
```

After the curve path, pass `a b sigma eta rho`, `payer` or `receiver`, strike, swap dates including maturity, then zero-based exercise indices. The command illustrates a swap ending in year five with exercise in years one through three. Use `european` as the last argument for conditional integration at the first date. Parameters here and in the benchmark are numerical examples, not market quotes.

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

**Calibration.** Supply `calibration::calibrate` with one payment schedule and weighted `Quote` premiums indexed by their first date. Each expiry-forward bond is a normalized exponential of two independent normals. A bracketed exercise root and conditional Gaussian CDF reduce pricing to one-dimensional quadrature. Levenberg–Marquardt fits log-positive parameters and Fisher-transformed correlation. The free mask follows `a, b, sigma, eta, rho`. Inspect `converged` and weighted RMSE. A single strip can weakly identify five parameters.

**Forward market model.** Following the [Lyashenko–Mercurio forward-rate framework](https://www.risk.net/media/download/1046981/download), the diffusion vector is $D_i=α γ_i(F_i+s)^β λ_i$. Terminal-measure drift is $-D_i \cdot \sum_{j>i} \delta_j D_j/(1+\delta_j F_j)$. Linear decay $γ_i$ during accrual uses a Brownian bridge term. Shifted log-Euler uses a common lognormal volatility multiplier with factor leverage. `fixing_in_advance()` freezes each forward at reset.

**Cheyette.** Bond prices are initial forward discounts times $\exp(-B^T x-B^T Y B/2)$. The covariance state evolves by $dY=(ΣΣ^T-KY-YK)dt$. Under the terminal measure, the shifted factor $x+YB(t,T_N)$ follows an OU transition with volatility frozen each substep. Each factor's local scale is the positive part of one plus skew times the sum of factors, multiplied by an independent lognormal volatility process.

**Exercise.** Longstaff–Schwartz uses standardized quadratic predictors and column-pivoted Householder QR. Independent evaluation paths estimate the policy value. [Andersen–Broadie](https://www.columbia.edu/~mnb2/broadie/Assets/primal_dual_ms_2004.pdf) inner rollouts estimate continuation at each decision for the dual martingale. The bounds hold in expectation for the discretized problem. Sampling errors condition on the fitted policy and exclude time discretization error.

## Local verification

Run `scripts/verify.sh` with Cargo, rustfmt, Clippy, Clang and uv. An active virtual environment with NumPy and SciPy is reused when available. Verification runs release tests, prices the same swaption by SciPy adaptive quadrature and both Rust engines, checks the three tensor kernels and regenerates [benchmarks/results.json](benchmarks/results.json) and the table below. Hosted workflows and tracked runner files fail the gate.

The benchmark integrates a five-year payer option on a 30-year annual swap over a 512 × 512 midpoint grid. Each implementation accumulates separable bond contributions. Rust fuses four updates, C uses a row buffer, and NumPy uses vectorized outer products. Medians cover nine in-process runs after warmup, excluding setup, compilation and process launch. These timings apply only to tensor integration.

<!-- measurements -->
Measured on Apple M5 Max.

| Implementation | Median (ms) | Time / Rust |
| --- | ---: | ---: |
| Rust | 0.733 | 1.000× |
| Clang C | 0.927 | 1.265× |
| NumPy | 3.911 | 5.335× |
<!-- end measurements -->

The [measurement record](benchmarks/results.json) includes individual samples, host, versions and unrounded values. Each checksum is the price rounded to units of 10⁻¹². Raw prices must also agree within 10⁻¹³.

## Scope

The caller supplies year fractions, curve, loadings and conventions. There is no calendar, overnight observation-shift, multi-curve basis or market-data adapter. FMM models period-level compounded rates on the tenor grid with up to 32 factors. Calibration targets G2++ premiums with nonnegative strikes and nondegenerate factors. Check ADI grid widths and resolution near extreme correlations, and refine simulation substeps and inner budgets before relying on prices. The tests use analytic identities and controlled numerical cases. No live desk portfolio has been validated.
