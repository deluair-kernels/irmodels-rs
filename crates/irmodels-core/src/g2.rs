//! Two correlated Gaussian OU factors with a deterministic initial curve shift.
//! Times and accrual fractions share one year basis. Rates use decimal units.

use crate::{Curve, Result};

#[derive(Clone, Copy, Debug)]
pub struct G2 {
    pub a: f64,
    pub b: f64,
    pub sigma: f64,
    pub eta: f64,
    pub rho: f64,
}

#[derive(Clone, Copy, Debug)]
pub struct Grid {
    /// Odd node count per factor, including the origin.
    pub points: usize,
    pub steps_per_year: usize,
    /// Half-width in marginal standard deviations at the last exercise.
    pub stddevs: f64,
}

impl Default for Grid {
    fn default() -> Self {
        Self {
            points: 121,
            steps_per_year: 48,
            stddevs: 6.0,
        }
    }
}

pub(crate) fn loading(a: f64, t: f64) -> f64 {
    if a == 0.0 {
        t
    } else {
        -(-a * t).exp_m1() / a
    }
}

// Return integrals of (1-exp(-a s)) and s(1-exp(-a s)) from zero to t.
fn moments(a: f64, t: f64) -> (f64, f64) {
    let z = a * t;
    if z < 0.5 {
        let (mut d, mut h, mut term) = (0.0, 0.0, z);
        for k in 1..=16 {
            d += term / (k + 1) as f64;
            h += term / (k + 2) as f64;
            term *= -z / (k + 1) as f64;
        }
        (t * d, t * t * h)
    } else {
        (
            t - loading(a, t),
            0.5 * t * t - (loading(a, t) - t * (-z).exp()) / a,
        )
    }
}

// Integral of B(a,s) B(b,s) by integration by parts.
fn integrated(a: f64, b: f64, t: f64) -> f64 {
    if a + b == 0.0 {
        return t * t * t / 3.0;
    }
    let (da, ha) = moments(a, t);
    let (db, hb) = moments(b, t);
    (ha + hb - da * db) / (a + b)
}

impl G2 {
    pub fn validate(&self) -> Result<()> {
        if [self.a, self.b, self.sigma, self.eta]
            .iter()
            .any(|&v| !v.is_finite() || v < 0.0)
            || !(-1.0..=1.0).contains(&self.rho)
        {
            return Err("invalid G2 parameters");
        }
        Ok(())
    }

    pub(crate) fn reduced(self) -> Self {
        if self.a != self.b {
            return self;
        }
        let independent = self.eta * ((1. - self.rho) * (1. + self.rho)).sqrt();
        Self {
            sigma: (self.sigma + self.rho * self.eta).hypot(independent),
            eta: 0.,
            rho: 0.,
            ..self
        }
    }

    /// Variance of the time integral of the short rate from zero to t.
    pub fn variance(&self, t: f64) -> f64 {
        if self.a == self.b {
            return self.reduced().sigma.powi(2) * integrated(self.a, self.a, t);
        }
        self.sigma * self.sigma * integrated(self.a, self.a, t)
            + self.eta * self.eta * integrated(self.b, self.b, t)
            + 2.0 * self.rho * self.sigma * self.eta * integrated(self.a, self.b, t)
    }

    /// Discount bond at risk-neutral OU state (x,y). Requires 0 <= t <= maturity.
    pub fn bond(&self, curve: &Curve, t: f64, maturity: f64, x: f64, y: f64) -> f64 {
        let tau = maturity - t;
        curve.df(maturity) / curve.df(t)
            * (0.5 * (self.variance(tau) - self.variance(maturity) + self.variance(t))
                - loading(self.a, tau) * x
                - loading(self.b, tau) * y)
                .exp()
    }

    /// Physically settled swaption per unit notional. Exercise indices identify
    /// reset dates in the increasing schedule, which includes final maturity.
    /// At each exercise the underlying starts immediately and ends at maturity.
    pub fn bermudan(
        &self,
        curve: &Curve,
        dates: &[f64],
        exercise: &[usize],
        strike: f64,
        payer: bool,
        grid: Grid,
    ) -> Result<f64> {
        self.validate()?;
        if self.a == self.b && self.eta != 0. {
            return self
                .reduced()
                .bermudan(curve, dates, exercise, strike, payer, grid);
        }
        let n = grid.points;
        let last = *exercise.last().ok_or("no exercise dates")?;
        if dates.len() < 2
            || last >= dates.len() - 1
            || !strike.is_finite()
            || dates.iter().any(|&t| !t.is_finite() || t < 0.0)
            || dates.windows(2).any(|w| w[0] >= w[1])
            || exercise.windows(2).any(|w| w[0] >= w[1])
        {
            return Err("invalid swaption schedule or strike");
        }
        if !(5..=4097).contains(&n)
            || n.is_multiple_of(2)
            || grid.steps_per_year == 0
            || !grid.stddevs.is_finite()
            || grid.stddevs <= 0.0
        {
            return Err("invalid ADI grid");
        }

        let h = dates[last];
        let ph = curve.df(h);
        if !(ph.is_finite() && ph > 0.)
            || dates
                .iter()
                .any(|&t| !(curve.df(t) > 0. && curve.df(t).is_finite()))
        {
            return Err("invalid discount on ADI schedule");
        }
        let sign = if payer { 1.0 } else { -1.0 };
        let mid = n / 2;
        let dx = self.sigma * loading(2.0 * self.a, h).sqrt() * grid.stddevs / mid as f64;
        let dy = self.eta * loading(2.0 * self.b, h).sqrt() * grid.stddevs / mid as f64;
        let mut values = vec![0.0_f64; n * n];
        let mut payoff = vec![0.0; n * n];
        let mut temp = vec![0.0; n * n];
        let mut rhs = vec![0.0; n * n];
        let mut xs = vec![0.0; n];
        let mut ys = vec![0.0; n];
        for k in (0..exercise.len()).rev() {
            let start = exercise[k];
            let t = dates[start];
            let vx = self.sigma * self.sigma * loading(2.0 * self.a, t);
            let vy = self.eta * self.eta * loading(2.0 * self.b, t);
            let cov = self.rho * self.sigma * self.eta * loading(self.a + self.b, t);
            payoff.fill(0.0);
            // Under the h-forward measure, centered states are homogeneous OU.
            // P(t,S)/P(t,h) is lognormal with mean P(0,S)/P(0,h).
            for j in start..dates.len() {
                let s = dates[j];
                let coupon = if j == start {
                    1.0
                } else {
                    -strike * (s - dates[j - 1]) - if j == dates.len() - 1 { 1.0 } else { 0.0 }
                };
                let bx = loading(self.a, s - t) - loading(self.a, h - t);
                let by = loading(self.b, s - t) - loading(self.b, h - t);
                let var = bx * bx * vx + by * by * vy + 2.0 * bx * by * cov;
                let coeff = sign * coupon * curve.df(s) / ph * (-0.5 * var).exp();
                for i in 0..n {
                    let offset = mid as f64 - i as f64;
                    xs[i] = (bx * dx * offset).exp();
                    ys[i] = coeff * (by * dy * offset).exp();
                }
                for (row, &y) in payoff.chunks_exact_mut(n).zip(&ys) {
                    for (p, &x) in row.iter_mut().zip(&xs) {
                        *p += x * y;
                    }
                }
            }
            for (v, &p) in values.iter_mut().zip(&payoff) {
                if !p.is_finite() || !v.is_finite() {
                    return Err("nonfinite exercise payoff");
                }
                *v = f64::max(*v, p);
            }
            let interval = t - if k == 0 { 0.0 } else { dates[exercise[k - 1]] };
            if interval == 0.0 {
                continue;
            }
            let count = (interval * grid.steps_per_year as f64).ceil();
            if count > 1e7 {
                return Err("excessive ADI step count");
            }
            let dt = interval / count;
            let x = Axis::new(n, self.a, self.sigma, dx, dt);
            let y = Axis::new(n, self.b, self.eta, dy, dt);
            let cross = if dx == 0.0 || dy == 0.0 {
                0.0
            } else {
                dt * self.rho * self.sigma * self.eta / (4.0 * dx * dy)
            };
            // Two first-order Douglas half-steps damp the exercise kink.
            // Their implicit matrices coincide with the Craig-Sneyd matrices.
            for step in 0..=count as usize {
                let damp = step < 2;
                let scale = if damp { 0.5 } else { 1.0 };
                for j in 0..n {
                    let row = j * n;
                    let prev = row.saturating_sub(n);
                    let next = (row + n).min(n * n - n);
                    let (lo, hi) = y.weights[j];
                    for i in 0..n {
                        let p = row + i;
                        let v = values[p];
                        let (l, r) = x.weights[i];
                        rhs[p] = scale
                            * (l * (values[row + i.saturating_sub(1)] - v)
                                + r * (values[row + (i + 1).min(n - 1)] - v)
                                + lo * (values[prev + i] - v)
                                + hi * (values[next + i] - v));
                    }
                }
                mixed(&mut rhs, &values, n, scale * cross);
                temp.copy_from_slice(&rhs);
                x.solve_rows(&mut temp);
                y.solve_columns(&mut temp);
                if !damp {
                    mixed(&mut rhs, &temp, n, 0.5 * cross);
                    x.solve_rows(&mut rhs);
                    y.solve_columns(&mut rhs);
                }
                let increment = if damp { &temp } else { &rhs };
                for (v, &d) in values.iter_mut().zip(increment) {
                    *v += d;
                }
            }
            if values.iter().any(|v| !v.is_finite()) {
                return Err("nonfinite ADI state");
            }
        }
        let price = ph * values[mid * n + mid];
        if price.is_finite() && price >= 0.0 {
            Ok(price)
        } else {
            Err("invalid price, refine ADI grid")
        }
    }
}

fn mixed(out: &mut [f64], u: &[f64], n: usize, scale: f64) {
    for j in 1..n - 1 {
        for i in 1..n - 1 {
            let p = j * n + i;
            out[p] += scale * ((u[p + n + 1] - u[p + n - 1]) - (u[p - n + 1] - u[p - n - 1]));
        }
    }
}

struct Axis {
    weights: Vec<(f64, f64)>,
    factors: Vec<(f64, f64, f64)>,
}

impl Axis {
    fn new(n: usize, a: f64, sigma: f64, dx: f64, dt: f64) -> Self {
        let diff = if dx == 0.0 {
            0.0
        } else {
            0.5 * dt * (sigma / dx).powi(2)
        };
        let mut weights = Vec::with_capacity(n);
        let mut factors = Vec::with_capacity(n);
        let mut upper = 0.0;
        for i in 0..n {
            let drift = dt * a * ((n / 2) as f64 - i as f64);
            // Add minimum upwinding for nonnegative off-diagonals.
            // At the endpoints retain only the inward OU drift.
            let d = if i == 0 || i == n - 1 { 0.0 } else { diff };
            let d = d.max(0.5 * drift.abs());
            let l = d - 0.5 * drift;
            let r = d + 0.5 * drift;
            weights.push((l, r));
            let inv = 1.0 / (1.0 + 0.5 * (l + r) - 0.5 * l * upper);
            upper = 0.5 * r * inv;
            factors.push((0.5 * l, inv, upper));
        }
        Self { weights, factors }
    }

    fn solve_rows(&self, u: &mut [f64]) {
        for row in u.chunks_exact_mut(self.factors.len()) {
            let mut prev = 0.0;
            for (v, &(l, inv, _)) in row.iter_mut().zip(&self.factors) {
                *v = (*v + l * prev) * inv;
                prev = *v;
            }
            let mut next = 0.0;
            for (v, &(_, _, r)) in row.iter_mut().zip(&self.factors).rev() {
                *v += r * next;
                next = *v;
            }
        }
    }

    fn solve_columns(&self, u: &mut [f64]) {
        let n = self.factors.len();
        for v in &mut u[..n] {
            *v *= self.factors[0].1;
        }
        for j in 1..n {
            let (l, inv, _) = self.factors[j];
            let (before, after) = u.split_at_mut(j * n);
            for (v, &prev) in after[..n].iter_mut().zip(&before[before.len() - n..]) {
                *v = (*v + l * prev) * inv;
            }
        }
        for j in (0..n - 1).rev() {
            let r = self.factors[j].2;
            let (before, after) = u.split_at_mut((j + 1) * n);
            for (v, &next) in before[j * n..].iter_mut().zip(&after[..n]) {
                *v += r * next;
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    const MODEL: G2 = G2 {
        a: 0.08,
        b: 0.45,
        sigma: 0.015,
        eta: 0.012,
        rho: -0.65,
    };
    fn curve() -> Curve {
        Curve::new(&[(0., 1.), (2., 0.94), (5., 0.81)]).unwrap()
    }

    #[test]
    fn variance_matches_midpoint_integral() {
        for model in [
            MODEL,
            G2 {
                a: 0.0,
                b: 1e-8,
                ..MODEL
            },
            G2 {
                a: 0.0,
                b: 2.0,
                ..MODEL
            },
        ] {
            let t = 5.0;
            let dt = t / 100000.0;
            let expected = (0..100000)
                .map(|i| {
                    let u = (i as f64 + 0.5) * dt;
                    let x = model.sigma * loading(model.a, u);
                    let y = model.eta * loading(model.b, u);
                    dt * (x * x + y * y + 2.0 * model.rho * x * y)
                })
                .sum::<f64>();
            assert!((model.variance(t) - expected).abs() < 1e-12);
            assert_eq!(model.bond(&curve(), 0.0, t, 0.0, 0.0), curve().df(t));
            assert_eq!(model.bond(&curve(), t, t, 0.03, -0.04), 1.0);
        }
    }

    #[test]
    fn atm_single_coupon_matches_bond_put() {
        let c = curve();
        let (t, s) = (2., 5.);
        let strike = (c.df(t) / c.df(s) - 1.) / (s - t);
        let x = MODEL.sigma * loading(MODEL.a, s - t);
        let y = MODEL.eta * loading(MODEL.b, s - t);
        let var = x * x * loading(2. * MODEL.a, t)
            + y * y * loading(2. * MODEL.b, t)
            + 2. * MODEL.rho * x * y * loading(MODEL.a + MODEL.b, t);
        // P(0,t) times standard normal mass between +/- sqrt(var)/2.
        let half = 0.5 * var.sqrt();
        let dx = half / 1000.;
        let exact = 2. * c.df(t) * dx / (2. * std::f64::consts::PI).sqrt()
            * (0..1000)
                .map(|i| (-0.5 * ((i as f64 + 0.5) * dx).powi(2)).exp())
                .sum::<f64>();
        for payer in [true, false] {
            let price = MODEL
                .bermudan(&c, &[t, s], &[0], strike, payer, Grid::default())
                .unwrap();
            assert!((price - exact).abs() < 2e-5, "{price} vs {exact}");
        }
    }

    #[test]
    fn deterministic_and_early_exercise() {
        let c = curve();
        let dates = [1., 2., 3., 4., 5.];
        let grid = Grid {
            points: 61,
            steps_per_year: 24,
            ..Grid::default()
        };
        let price = |model: G2, exercise: &[usize]| {
            model
                .bermudan(&c, &dates, exercise, 0.045, true, grid)
                .unwrap()
        };
        let berm = price(MODEL, &[0, 1, 2, 3]);
        for i in 0..4 {
            assert!(berm > price(MODEL, &[i]));
        }
        let deterministic = price(
            G2 {
                sigma: 0.,
                eta: 0.,
                ..MODEL
            },
            &[0, 1, 2, 3],
        );
        let expected = (0..4)
            .map(|i| {
                c.df(dates[i])
                    - c.df(5.)
                    - 0.045 * dates[i + 1..].iter().map(|&t| c.df(t)).sum::<f64>()
            })
            .fold(0., f64::max);
        assert!((expected - deterministic).abs() < 1e-14);
        assert!(MODEL
            .bermudan(&c, &dates, &[1, 0], 0.045, true, grid)
            .is_err());
    }
}
