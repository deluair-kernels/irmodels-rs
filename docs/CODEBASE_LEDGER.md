# Codebase ledger

## Architecture and conventions

- `irmodels-core/src/lib.rs` owns log-linear discounts, SplitMix64, the model interface and the stopping contract. Times are years and model rates are decimals. The terminal deflator is initial divided by current numeraire.
- `history.rs` reads dated CSV or JSON records. SVENY yields are continuously compounded percentages. The [data manifest](../data/MANIFEST.md) identifies the snapshot. Retain incomplete observations and exclude them from the ten-year book.
- `g2.rs` implements affine bonds and damped Craig–Sneyd ADI. `calibration.rs` implements expiry-forward conditional valuation, tensor integration and weighted co-terminal fitting. `batch.rs` caches annual payer quadrature tables. Its previous-date boundary is a search hint only.
- `market.rs` evolves Cheyette covariance and shifted factors or displaced forwards. A reverse suffix sum supplies terminal drift. FMM retains realized rates and LMM freezes resets.
- `products.rs` carries deflated paid coupons through nested restarts and reverses issuer bounds for the holder. `mc.rs` separates policy training from evaluation and computes the dual correction with conditional policy rollouts.
- `irmodels-cli/src/main.rs` selects an observed curve or reads a discount file. `src/bin/kernel.rs` benchmarks historical pricing and separately exports simulation diagnostics. C and Python references live under `benchmarks/`. Only the local verification script regenerates the [measurement record](../benchmarks/results.json) and README tables through the Python driver.

## Resolved and verified locally, 2026-12-30 (New York)

- The previous synthetic flat-curve timing has been replaced by nine co-terminal prices on each of 13,806 complete curves. The 3,287 incomplete rows remain visible in the extract. The extract reproduces the selected staged fields without interpolation.
- ADI now collapses equal mean reversions, including cancellation. European pricing handles deterministic and single-payment limits and signed coupons. Calibration solves an augmented system with pivoted QR, avoiding normal equations. Final rank excludes damping rows.
- Forward and swap calculations reduce subtraction near par. A Bermudan policy cannot terminate early at zero payoff. Issuer diagnostics reverse both paired observations. HC0–HC3, CRV1–CRV3, Bartlett HAC and paired bootstrap estimate outer-mean uncertainty conditional on training.
- The release suite covers variance, covariance, terminal repricing, arrears freezing, rank deficiency, exact stopping, payer-receiver parity, ADI, Gaussian Monte Carlo, co-terminal recovery, CMS and range redemption. The local gate also checks the input hash, CSV/JSON pricing, signed strikes, zero factors, exact cancellation, individual prices, compensated sums and independent integration.
- Direct 24-node Gauss-Hermite quadrature checks all 124,254 prices. Adaptive SciPy quadrature checks each expiry at the first, lowest ten-year, highest ten-year and last complete curves. The simulation receipt includes the historical forward loadings, paired errors and ranks. Equal-sized groups of 64 paths exercise the cluster formulas. They have no market interpretation.
- The host has no Rscript on PATH. Native timings include worker creation. Time stamps in the receipt use UTC, which can be the following calendar date.

## Open validation limits, 2026-12-30

- High for market deployment. The data supply fitted Treasury yields only. There is no observed swaption premium strip, overnight calendar, basis curve or vendor portfolio reconciliation. Historical forward PCA does not identify risk-neutral volatility.
- Medium for numerical use. Extreme correlations, signed coupons with near-degenerate conditioning, weak joint parameter identification and ADI grid convergence require case-specific checks. The batch error threshold applies to this book. Monte Carlo standard errors exclude fitted-policy uncertainty and time-step bias.
