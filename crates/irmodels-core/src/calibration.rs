//! Expiry-forward Gaussian integration and weighted co-terminal calibration.
use crate::{g2::G2, Curve, Result};

fn b(a: f64, t: f64) -> f64 {
    if a == 0. {
        t
    } else {
        -(-a * t).exp_m1() / a
    }
}

/// Normal CDF by integrating the density after factoring out exp(-x²/2).
fn phi(x: f64) -> f64 {
    if x.abs() >= 8.5 {
        return if x > 0. { 1. } else { 0. };
    }
    let mut term = x;
    let mut sum = x;
    for i in 1..150 {
        term *= x * x / (2 * i + 1) as f64;
        sum += term;
        if term.abs() < 1e-17 {
            break;
        }
    }
    (0.5 + sum * (-0.5 * x * x).exp() / (2. * std::f64::consts::PI).sqrt()).clamp(0., 1.)
}

#[derive(Clone, Copy)]
struct Flow {
    w: f64,
    u: f64,
    v: f64,
}

/// Expiry-forward discount bond portfolio. Inputs to payoff are independent standard normals.
pub struct European {
    flows: Vec<Flow>,
    discount: f64,
    sign: f64,
}
impl European {
    pub fn new(m: G2, c: &Curve, dates: &[f64], strike: f64, payer: bool) -> Result<Self> {
        m.validate()?;
        if dates.len() < 2
            || !(dates[0] > 0. && strike >= 0. && strike.is_finite())
            || dates.windows(2).any(|d| !d[1].is_finite() || d[1] <= d[0])
        {
            return Err("expected increasing positive dates and nonnegative strike");
        }
        let t = dates[0];
        let discount = c.df(t);
        let sx = m.sigma * b(2. * m.a, t).sqrt();
        let sy = m.eta * b(2. * m.b, t).sqrt();
        let proj = m.rho * m.sigma * m.eta * b(m.a + m.b, t) / sx;
        let residual = (sy * sy - proj * proj).max(0.).sqrt();
        let mut flows = Vec::with_capacity(dates.len() - 1);
        for (i, d) in dates.windows(2).enumerate() {
            let tenor = d[1] - t;
            let u = sx * b(m.a, tenor) + proj * b(m.b, tenor);
            let v = residual * b(m.b, tenor);
            let amount = strike * (d[1] - d[0]) + f64::from(i + 2 == dates.len());
            let w = amount * c.df(d[1]) / discount * (-0.5 * (u * u + v * v)).exp();
            if !w.is_finite() || !(v > 0. && v.is_finite()) {
                return Err("degenerate bond loading");
            }
            if w > 0. {
                flows.push(Flow { w, u, v });
            }
        }
        if flows.is_empty() {
            return Err("bond underflow");
        }
        Ok(Self {
            flows,
            discount,
            sign: if payer { 1. } else { -1. },
        })
    }
    /// Discounted pathwise payoff, also usable for tensor quadrature.
    #[inline]
    pub fn payoff(&self, x: f64, y: f64) -> f64 {
        let mut pv = 0.;
        for f in &self.flows {
            pv += f.w * (-f.u * x - f.v * y).exp();
        }
        self.discount * (self.sign * (1. - pv)).max(0.)
    }
    pub fn price(&self) -> Result<f64> {
        let mut work = vec![0.; self.flows.len()];
        let mut total = 0.;
        // Conditional exercise is monotone in the independent residual.
        for i in -96..=96 {
            let x = i as f64 / 12.;
            for (w, f) in work.iter_mut().zip(&self.flows) {
                *w = f.w * (-f.u * x).exp();
            }
            let value = |y: f64| {
                work.iter()
                    .zip(&self.flows)
                    .map(|(w, f)| w * (-f.v * y).exp())
                    .sum::<f64>()
            };
            let (mut lo, mut hi) = (-10., 10.);
            if value(lo) <= 1. {
                hi = lo
            } else if value(hi) >= 1. {
                lo = hi
            } else {
                let mut y = 0.;
                for _ in 0..55 {
                    let (mut p, mut slope) = (0., 0.);
                    for (w, f) in work.iter().zip(&self.flows) {
                        let z = w * (-f.v * y).exp();
                        p += z;
                        slope += z * f.v;
                    }
                    if (p - 1.).abs() < 2e-15 {
                        lo = y;
                        hi = y;
                        break;
                    }
                    if p > 1. {
                        lo = y
                    } else {
                        hi = y
                    }
                    let next = y + (p - 1.) / slope;
                    y = if next > lo && next < hi {
                        next
                    } else {
                        (lo + hi) * 0.5
                    };
                }
            }
            let y = (lo + hi) * 0.5;
            let mut pv = phi(-self.sign * y);
            for (w, f) in work.iter().zip(&self.flows) {
                pv -= w * (0.5 * f.v * f.v).exp() * phi(-self.sign * (y + f.v));
            }
            total += self.sign * pv * (-0.5 * x * x).exp();
        }
        let price = total * self.discount / (12. * (2. * std::f64::consts::PI).sqrt());
        if !price.is_finite() {
            return Err("nonfinite European price");
        }
        Ok(price.max(0.))
    }
}

#[derive(Clone, Copy)]
pub struct Quote {
    pub start: usize,
    pub strike: f64,
    pub payer: bool,
    pub premium: f64,
    pub weight: f64,
}
#[derive(Debug)]
pub struct Fit {
    pub model: G2,
    pub weighted_rmse: f64,
    pub iterations: usize,
    pub converged: bool,
}
fn decode(x: [f64; 5]) -> G2 {
    G2 {
        a: x[0].exp(),
        b: x[1].exp(),
        sigma: x[2].exp(),
        eta: x[3].exp(),
        rho: x[4].tanh(),
    }
}
fn solve(mut a: [[f64; 6]; 5]) -> [f64; 5] {
    for i in 0..5 {
        let k = (i..5)
            .max_by(|&j, &k| a[j][i].abs().total_cmp(&a[k][i].abs()))
            .unwrap();
        a.swap(i, k);
        let d = a[i][i];
        for v in &mut a[i][i..] {
            *v /= d;
        }
        let pivot = a[i];
        for (k, row) in a.iter_mut().enumerate() {
            if k != i {
                let w = row[i];
                for (v, p) in row.iter_mut().zip(pivot) {
                    *v -= w * p;
                }
            }
        }
    }
    std::array::from_fn(|i| a[i][5])
}
/// Levenberg-Marquardt in log and Fisher coordinates. Free mask order a,b,sigma,eta,rho.
pub fn calibrate(
    curve: &Curve,
    dates: &[f64],
    quotes: &[Quote],
    initial: G2,
    free: [bool; 5],
    limit: usize,
    tolerance: f64,
) -> Result<Fit> {
    initial.validate()?;
    let n = free.iter().filter(|&&v| v).count();
    let weight = quotes.iter().map(|q| q.weight).sum::<f64>();
    if !(initial.a > 0.
        && initial.b > 0.
        && tolerance > 0.
        && tolerance.is_finite()
        && weight.is_finite())
        || n == 0
        || quotes.len() < n
        || quotes.iter().any(|q| {
            q.start >= dates.len() || !(q.weight > 0. && q.premium >= 0. && q.premium.is_finite())
        })
    {
        return Err("invalid calibration inputs");
    }
    let mut x = [
        initial.a.ln(),
        initial.b.ln(),
        initial.sigma.ln(),
        initial.eta.ln(),
        initial.rho.atanh(),
    ];
    let residual = |x| -> Result<Vec<f64>> {
        let m = decode(x);
        quotes
            .iter()
            .map(|q| {
                Ok(
                    (European::new(m, curve, &dates[q.start..], q.strike, q.payer)?.price()?
                        - q.premium)
                        * (q.weight / weight).sqrt(),
                )
            })
            .collect()
    };
    let norm = |r: &[f64]| r.iter().map(|x| x * x).sum::<f64>().sqrt();
    let mut r = residual(x)?;
    let mut damping = 1e-3;
    let mut iterations = 0;
    while iterations < limit && norm(&r) > tolerance {
        iterations += 1;
        let mut jac = vec![[0.; 5]; r.len()];
        for j in 0..5 {
            if free[j] {
                let mut z = x;
                z[j] += 1e-5;
                let up = residual(z)?;
                z[j] -= 2e-5;
                let down = residual(z)?;
                for i in 0..r.len() {
                    jac[i][j] = (up[i] - down[i]) / 2e-5;
                }
            }
        }
        let mut a = [[0.; 6]; 5];
        for (row, e) in jac.iter().zip(&r) {
            for i in 0..5 {
                for j in 0..5 {
                    a[i][j] += row[i] * row[j];
                }
                a[i][5] -= row[i] * e;
            }
        }
        for (i, row) in a.iter_mut().enumerate() {
            row[i] += damping * row[i].max(1e-14);
        }
        let dx = solve(a);
        let trial = std::array::from_fn(|i| x[i] + dx[i].clamp(-1., 1.));
        if let Ok(next) = residual(trial) {
            if norm(&next) < norm(&r) {
                x = trial;
                r = next;
                damping = (damping / 3.).max(1e-12);
                continue;
            }
        }
        damping *= 10.;
        if damping > 1e12 {
            break;
        }
    }
    Ok(Fit {
        model: decode(x),
        weighted_rmse: norm(&r),
        iterations,
        converged: norm(&r) <= tolerance,
    })
}
