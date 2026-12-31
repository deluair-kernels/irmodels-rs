//! Single-curve contracts on the model event grid, per unit notional.
use crate::{
    mc::{bounds, Bounds, Config},
    Model, Result, Rng, Stopping,
};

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
    /// Observe the one-period forward at reset. Pay each coupon in arrears.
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
    fn swap(&self, i: usize, end: usize, s: &[f64]) -> (f64, f64) {
        let times = self.m.times();
        let mut a = 0.;
        let mut p = 1.;
        for j in i + 1..=end {
            p = self.m.bond(i, j, s);
            a += (times[j] - times[j - 1]) * p;
        }
        ((1. - p) / a, a)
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
            let mut payment = 0.;
            if let Product::CallableRange {
                low, high, coupon, ..
            } = self.product
            {
                let dt = self.m.times()[i + 1] - self.m.times()[i];
                let r = (1. / self.m.bond(i, i + 1, s) - 1.) / dt;
                if !r.is_finite() {
                    payment = f64::NAN
                } else if low <= r && r < high {
                    payment = coupon * dt;
                }
            }
            self.m.step(i, s, rng);
            if payment != 0. {
                *paid += payment * self.m.deflator(i + 1, s);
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
                let (r, a) = self.swap(i, end, s);
                (if payer { r - strike } else { strike - r }) * a
            }
            Product::CmsSpread {
                first_end,
                second_end,
                strike,
                ..
            } => self.swap(i, first_end, s).0 - self.swap(i, second_end, s).0 - strike,
            Product::CallableRange { .. } => return -paid - d,
        };
        if !value.is_finite() {
            return f64::NAN;
        }
        d * value.max(0.)
    }
    fn features(&self, j: usize, state: &[f64]) -> [f64; 3] {
        let (paid, s) = state.split_last().unwrap();
        let i = self.date(j);
        match self.product {
            Product::Bermudan { end, .. } => {
                let (rate, a) = self.swap(i, end, s);
                [rate, self.swap(i, i + 1, s).0, a * self.m.deflator(i, s)]
            }
            Product::CallableRange { calls, .. } if j + 1 < calls.len() => [
                self.swap(i, *calls.last().unwrap(), s).0,
                self.swap(i, i + 1, s).0,
                *paid + self.m.deflator(i, s),
            ],
            _ => [0.; 3],
        }
    }
}

/// Bounds from the holder's perspective. The issuer minimizes redemption cost.
pub fn price(m: &impl Model, product: Product<'_>, config: Config) -> Result<Bounds> {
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
    let callable = matches!(product, Product::CallableRange { .. });
    let b = bounds(&Deal { m, product }, config)?;
    if callable {
        Ok(Bounds {
            lower: -b.upper,
            upper: -b.lower,
            lower_se: b.upper_se,
            upper_se: b.lower_se,
            gap_se: b.gap_se,
        })
    } else {
        Ok(b)
    }
}
