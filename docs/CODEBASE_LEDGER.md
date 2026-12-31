# Codebase ledger

## Architecture

- `irmodels-core/src/lib.rs` owns log-discount interpolation, SplitMix64 and paired normal draws, model stepping and the stopping contract. Times are years. The terminal bond deflator is initial divided by current numeraire.
- `g2.rs` implements affine bonds and damped Craig–Sneyd ADI. `calibration.rs` implements expiry-forward conditional valuation, tensor integration and weighted G2++ fitting.
- `market.rs` evolves Cheyette covariance and shifted factors or displaced forward rates. A reverse suffix sum supplies terminal drift. The FMM state retains realized rates.
- `products.rs` carries deflated paid coupons through nested restarts and reverses issuer bounds for the holder. `mc.rs` separates training from evaluation and uses conditional policy rollouts for the dual correction.
- `irmodels-cli/src/main.rs` reads a user curve. `src/bin/kernel.rs` times the tensor kernel. The C and NumPy implementations live under `benchmarks/`.

## Verified locally, 2026-12-30 (New York)

- Release tests cover integrated variance, zero volatility, bond-option limits, exercise monotonicity, covariance, terminal-measure repricing, arrears variance and freezing, regression rank and exact stopping examples.
- Integration tests check payer-receiver parity, ADI and Gaussian Monte Carlo against conditional prices, Bermudan bounds with sampling allowance, two-volatility premium recovery, deterministic CMS and issuer redemption, and the one-period RFR median against a frozen LMM fixing.
- `scripts/verify.sh` passed with 8 unit and 4 integration tests. [Numerical receipt](../benchmarks/results.json) records the independent SciPy, Rust conditional and ADI prices, nine samples per kernel and fixed-point checksums. The UTC timestamp can fall on the next calendar day.
- Remaining validation limits include extreme-correlation convergence, joint parameter identifiability and external portfolio reconciliation. All release checks are local.
