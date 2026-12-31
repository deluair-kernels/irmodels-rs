//! Reusable conditional G2 quadrature for historical repricing of annual payer swaps.
use crate::{calibration::phi, g2::G2, Result};

const NX: usize = 32;
const NY: usize = 1024;
const DY: f64 = 20. / NY as f64;
fn density(x: f64) -> f64 {
    (-0.5 * x * x).exp() / (2. * std::f64::consts::PI).sqrt()
}

struct Tail<const N: usize> {
    mass: f64,
    density: f64,
    bonds: [f64; N],
}

/// N annual payments from expiry + 1 through expiry + N.
/// Reuse the Gaussian tables across all dates with the same model and strike.
pub struct PayerTable<const N: usize> {
    expiry: usize,
    u: [f64; N],
    v: [f64; N],
    outer: Vec<(f64, [f64; N])>,
    bonds: Vec<[f64; N]>,
    tails: Vec<Tail<N>>,
}

#[inline(always)]
fn payoff<const N: usize>(mut value: f64, cash: &[f64; N], bonds: &[f64; N]) -> f64 {
    for j in 0..N {
        value = (-cash[j]).mul_add(bonds[j], value);
    }
    value
}

// Two independent FMA chains per endpoint shorten the dependency on long legs.
#[inline(always)]
fn endpoints<const N: usize>(
    mut p: f64,
    mut q: f64,
    cash: &[f64; N],
    a: &[f64; N],
    b: &[f64; N],
) -> (f64, f64) {
    let (mut odd_p, mut odd_q) = (0., 0.);
    for (n, c) in cash.iter().enumerate() {
        if n % 2 == 0 {
            p = (-c).mul_add(a[n], p);
            q = (-c).mul_add(b[n], q);
        } else {
            odd_p = c.mul_add(a[n], odd_p);
            odd_q = c.mul_add(b[n], odd_q);
        }
    }
    (p - odd_p, q - odd_q)
}

impl<const N: usize> PayerTable<N> {
    pub fn new(model: G2, expiry: usize, strike: f64) -> Result<Self> {
        model.validate()?;
        if N == 0
            || expiry == 0
            || expiry.checked_add(N).is_none_or(|end| end > 10)
            || !(strike >= 0. && strike.is_finite())
        {
            return Err("expected annual payer ending within ten years");
        }
        let t = expiry as f64;
        let b = crate::g2::loading;
        let sx = model.sigma * b(2. * model.a, t).sqrt();
        let sy = model.eta * b(2. * model.b, t).sqrt();
        let proj = if sx == 0. {
            0.
        } else {
            model.rho * model.sigma * model.eta * b(model.a + model.b, t) / sx
        };
        let residual = (sy * sy - proj * proj).max(0.).sqrt();
        let u: [f64; N] = std::array::from_fn(|j| residual * b(model.b, (j + 1) as f64));
        let v: [f64; N] = std::array::from_fn(|j| {
            sx * b(model.a, (j + 1) as f64) + proj * b(model.b, (j + 1) as f64)
        });
        if v.iter().any(|&x| !(0. < x && x <= 1.)) || u.iter().any(|&x| !(0. ..=1.).contains(&x)) {
            return Err("batch requires moderate positive projected loadings");
        }
        let mut outer = Vec::with_capacity(NX);
        for i in 0..NX {
            let x = (i as f64 + 0.5) * 0.5 - 8.;
            outer.push((
                density(x) * 0.5,
                std::array::from_fn(|j| {
                    (strike + f64::from(j + 1 == N))
                        * (-u[j] * x - 0.5 * (u[j] * u[j] + v[j] * v[j])).exp()
                }),
            ));
        }
        let mut bonds = Vec::with_capacity(NY + 1);
        let mut tails = Vec::with_capacity(NY + 1);
        for i in 0..=NY {
            let y = i as f64 * DY - 10.;
            bonds.push(v.map(|z| (-z * y).exp()));
            tails.push(Tail {
                mass: phi(-y),
                density: density(y),
                bonds: v.map(|z| (0.5 * z * z).exp() * phi(-y - z)),
            });
        }
        Ok(Self {
            expiry,
            u,
            v,
            outer,
            bonds,
            tails,
        })
    }

    /// Discounts in ascending maturity order, starting at year one.
    pub fn prices(&self, curves: &[[f64; 10]], out: &mut [f64]) -> Result<()> {
        if out.len() != curves.len() {
            return Err("wrong price buffer length");
        }
        let k = self.expiry;
        let bonds = &self.bonds[..=NY];
        let tails = &self.tails[..=NY];
        let outer = &self.outer[..NX];
        let mut idx = NY / 2;
        for (df, price) in curves.iter().zip(out) {
            if df[k - 1..k + N].iter().any(|&d| !(d > 0. && d.is_finite())) {
                return Err("invalid discount in batch");
            }
            let d = df[k - 1];
            let dfs = &df[k..k + N];
            let coefficients =
                |idx: usize| -> [f64; N] { std::array::from_fn(|j| outer[idx].1[j] * dfs[j]) };
            // Differentiate the central exercise boundary sum(c_j exp(-u_j x-v_j y)) = d to predict nearby roots.
            let center = NX / 2;
            let c = coefficients(center);
            // Warm-start from the previous curve, then verify every bracket.
            let (mut residual, mut dx, mut dy) = (-d, 0., 0.);
            for (j, amount) in c.iter().enumerate() {
                let w = amount * bonds[idx][j];
                residual += w;
                dx += w * self.u[j];
                dy += w * self.v[j];
            }
            let base = idx as f64 + residual / (dy * DY);
            idx = ((base + 0.5) as usize).min(NY - 1);
            let slope = 0.5 * dx / (dy * DY);
            let mut total = 0.;
            for (i, (weight, _)) in outer.iter().enumerate() {
                let cash = coefficients(i);
                let guess = (-slope).mul_add(i as f64 - center as f64, base);
                let mut j = (guess as usize).min(NY - 1);
                let (mut p, mut q) = endpoints(d, d, &cash, &bonds[j], &bonds[j + 1]);
                if q < 0. && j + 1 < NY {
                    j += 1;
                    p = q;
                    q = payoff(d, &cash, &bonds[j + 1]);
                } else if p > 0. && j > 0 {
                    j -= 1;
                    q = p;
                    p = payoff(d, &cash, &bonds[j]);
                }
                if (q < 0. && j + 1 < NY) || (p > 0. && j > 0) {
                    j = bonds
                        .partition_point(|b| payoff(d, &cash, b) < 0.)
                        .saturating_sub(1)
                        .min(NY - 1);
                    p = payoff(d, &cash, &bonds[j]);
                    q = payoff(d, &cash, &bonds[j + 1]);
                }
                let a = &tails[j];
                let b = &tails[j + 1];
                let t = if p >= 0. {
                    0.
                } else if q <= 0. {
                    1.
                } else {
                    -p / (q - p)
                };
                // Hermite derivative at the boundary is minus payoff times density.
                let (l, r) = endpoints(d * a.mass, d * b.mass, &cash, &a.bonds, &b.bonds);
                let cubic = t * t * (3. - 2. * t);
                let correction = (t * q).mul_add(b.density, -(1. - t) * p * a.density);
                let value = (DY * t * (1. - t)).mul_add(correction, (r - l).mul_add(cubic, l));
                total = weight.mul_add(value, total);
            }
            if !total.is_finite() {
                return Err("nonfinite batch price");
            }
            *price = total.max(0.);
        }
        Ok(())
    }
}
