//! Single-curve contracts on the model event grid, per unit notional.
use crate::{
    mc::{bounds, Bounds, Config},
    Model, Result, Rng, Stopping,
};

#[derive(Clone, Copy)]
pub enum Product<'a> {
    Bermudan {
        exercise: &'a [usize],
        end: usize,
        strike: f64,
        payer: bool,
    },
    /// Option on the first par rate less the second. Pay at fixing.
    CmsSpread {
        fixing: usize,
        first_end: usize,
        second_end: usize,
        strike: f64,
    },
    /// Observe each model fixing in [low, high). Pay each coupon in arrears.
    /// Include maturity as the last call. Redemption is at par after coupon.
    CallableRange {
        calls: &'a [usize],
        low: f64,
        high: f64,
        coupon: f64,
    },
}

struct Deal<'a, M> {
    m: &'a M,
    product: Product<'a>,
}
impl<M: Model> Deal<'_, M> {
    fn date(&self, j: usize) -> usize {
        match self.product {
            Product::Bermudan { exercise, .. } => exercise[j],
            Product::CmsSpread { fixing, .. } => fixing,
            Product::CallableRange { calls, .. } => calls[j],
        }
    }
}
impl<M: Model> Stopping for Deal<'_, M> {
    fn stages(&self) -> usize {
        match self.product {
            Product::Bermudan { exercise, .. } => exercise.len(),
            Product::CmsSpread { .. } => 1,
            Product::CallableRange { calls, .. } => calls.len(),
        }
    }
    fn initial(&self) -> Vec<f64> {
        let mut s = self.m.initial();
        s.push(0.);
        s
    }
    fn advance(&self, j: usize, state: &mut [f64], rng: &mut Rng) {
        let (paid, s) = state.split_last_mut().unwrap();
        for i in (if j == 0 { 0 } else { self.date(j - 1) })..self.date(j) {
            if let Product::CallableRange {
                low, high, coupon, ..
            } = self.product
            {
                let r = self.m.step_fixing(i, s, rng);
                if !r.is_finite() {
                    *paid = f64::NAN
                } else if low <= r && r < high {
                    let dt = self.m.times()[i + 1] - self.m.times()[i];
                    *paid += coupon * dt * self.m.deflator(i + 1, s);
                }
            } else {
                self.m.step(i, s, rng)
            }
        }
    }
    fn reward(&self, j: usize, state: &[f64]) -> f64 {
        let (paid, s) = state.split_last().unwrap();
        let i = self.date(j);
        let d = self.m.deflator(i, s);
        let value = match self.product {
            Product::Bermudan {
                end, strike, payer, ..
            } => {
                let (r, a) = self.m.swap(i, end, s);
                (if payer { r - strike } else { strike - r }) * a
            }
            Product::CmsSpread {
                first_end,
                second_end,
                strike,
                ..
            } => self.m.swap(i, first_end, s).0 - self.m.swap(i, second_end, s).0 - strike,
            Product::CallableRange { .. } => return -paid - d,
        };
        if !value.is_finite() {
            return f64::NAN;
        }
        d * value.max(0.)
    }
    fn can_exercise(&self, reward: f64) -> bool {
        !matches!(self.product, Product::Bermudan { .. }) || reward > 0.
    }
    fn features(&self, j: usize, state: &[f64]) -> [f64; 3] {
        let (paid, s) = state.split_last().unwrap();
        let i = self.date(j);
        match self.product {
            Product::Bermudan { end, .. } => {
                let (rate, a) = self.m.swap(i, end, s);
                [rate, self.m.swap(i, i + 1, s).0, a * self.m.deflator(i, s)]
            }
            Product::CallableRange { calls, .. } if j + 1 < calls.len() => [
                self.m.swap(i, *calls.last().unwrap(), s).0,
                self.m.swap(i, i + 1, s).0,
                *paid + self.m.deflator(i, s),
            ],
            _ => [0.; 3],
        }
    }
}

fn validate(m: &impl Model, product: Product<'_>) -> Result<()> {
    let n = m.times().len();
    let valid = |dates: &[usize]| {
        !dates.is_empty() && dates.windows(2).all(|d| d[0] < d[1]) && dates[dates.len() - 1] < n
    };
    let ok = match product {
        Product::Bermudan {
            exercise,
            end,
            strike,
            ..
        } => valid(exercise) && exercise[exercise.len() - 1] < end && end < n && strike.is_finite(),
        Product::CmsSpread {
            fixing,
            first_end,
            second_end,
            strike,
        } => {
            fixing < first_end.min(second_end)
                && first_end.max(second_end) < n
                && strike.is_finite()
        }
        Product::CallableRange {
            calls,
            low,
            high,
            coupon,
        } => {
            valid(calls)
                && calls[0] > 0
                && low.is_finite()
                && high.is_finite()
                && low < high
                && coupon.is_finite()
        }
    };
    if !ok {
        return Err("invalid product terms");
    }
    Ok(())
}

fn holder(b: Bounds) -> Bounds {
    Bounds {
        lower: -b.upper,
        upper: -b.lower,
        lower_se: b.upper_se,
        upper_se: b.lower_se,
        gap_se: b.gap_se,
    }
}

/// Bounds from the holder's perspective. The issuer minimizes redemption cost.
pub fn price(m: &impl Model, product: Product<'_>, config: Config) -> Result<Bounds> {
    validate(m, product)?;
    let b = bounds(&Deal { m, product }, config)?;
    Ok(if matches!(product, Product::CallableRange { .. }) {
        holder(b)
    } else {
        b
    })
}

/// Retain paired outer payoffs and each decision's fitted regression rank.
pub fn diagnostics(
    m: &impl Model,
    product: Product<'_>,
    config: Config,
) -> Result<crate::mc::Diagnostics> {
    validate(m, product)?;
    let mut report = crate::mc::diagnostics(&Deal { m, product }, config)?;
    if matches!(product, Product::CallableRange { .. }) {
        report.bounds = holder(report.bounds);
        for pair in &mut report.paths {
            *pair = [-pair[1], -pair[0]];
        }
    }
    Ok(report)
}
