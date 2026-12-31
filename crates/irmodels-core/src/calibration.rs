//! Expiry-forward Gaussian integration and weighted co-terminal calibration.
use crate::{g2::G2, Curve, Result};

fn b(a: f64, t: f64) -> f64 {
    if a == 0. {
        t
    } else {
        -(-a * t).exp_m1() / a
    }
}

pub(crate) fn phi(x: f64) -> f64 {
    0.5 * libm::erfc(-x * std::f64::consts::FRAC_1_SQRT_2)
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
        let m = m.reduced();
        if dates.len() < 2
            || !(dates[0] >= 0. && strike.is_finite())
            || dates.windows(2).any(|d| !d[1].is_finite() || d[1] <= d[0])
        {
            return Err("expected increasing nonnegative dates and finite strike");
        }
        let t = dates[0];
        let discount = c.df(t);
        if !(discount > 0. && discount.is_finite()) {
            return Err("invalid expiry discount");
        }
        let sx = m.sigma * b(2. * m.a, t).sqrt();
        let sy = m.eta * b(2. * m.b, t).sqrt();
        let proj = if sx == 0. {
            0.
        } else {
            m.rho * m.sigma * m.eta * b(m.a + m.b, t) / sx
        };
        let residual = (sy * sy - proj * proj).max(0.).sqrt();
        let mut flows = Vec::with_capacity(dates.len() - 1);
        for (i, d) in dates.windows(2).enumerate() {
            let tenor = d[1] - t;
            let u = sx * b(m.a, tenor) + proj * b(m.b, tenor);
            let v = residual * b(m.b, tenor);
            let amount = strike * (d[1] - d[0]) + f64::from(i + 2 == dates.len());
            if amount == 0. {
                continue;
            }
            let w = amount * c.df(d[1]) / discount * (-0.5 * (u * u + v * v)).exp();
            if !(w != 0. && w.is_finite() && u.is_finite() && v.is_finite()) {
                return Err("degenerate bond loading");
            }
            flows.push(Flow { w, u, v });
        }

        Ok(Self {
            flows,
            discount,
            sign: if payer { 1. } else { -1. },
        })
    }
    /// Tensor integration using identical (normal node, probability weight)
    /// rules on both axes. Reuse (cash flow count + 1) * node count doubles.
    pub fn tensor_price(&self, nodes: &[(f64, f64)], work: &mut [f64]) -> Result<f64> {
        let n = nodes.len();
        if n == 0
            || work.len() / n <= self.flows.len()
            || nodes
                .iter()
                .any(|&(x, w)| !x.is_finite() || !w.is_finite() || w < 0.)
        {
            return Err("invalid quadrature workspace");
        }
        let (row, ys) = work.split_at_mut(n);
        for (f, values) in self.flows.iter().zip(ys.chunks_exact_mut(n)) {
            for (out, &(y, _)) in values.iter_mut().zip(nodes) {
                *out = (-f.v * y).exp();
            }
        }
        if ys[..n * self.flows.len()].iter().any(|v| !v.is_finite()) {
            return Err("nonfinite tensor loading");
        }
        let mut sum = 0.;
        for &(x, wx) in nodes {
            row.fill(0.);
            // Fuse four rank-one updates per pass over the output row.
            let (groups, tail) = self.flows.as_chunks::<4>();
            for (group, block) in groups.iter().zip(ys.chunks_exact(4 * n)) {
                let [a, b, c, d] = group.map(|f| f.w * (-f.u * x).exp());
                let (u, rest) = block.split_at(n);
                let (v, rest) = rest.split_at(n);
                let (w, z) = rest.split_at(n);
                for j in 0..n {
                    row[j] = d.mul_add(
                        z[j],
                        c.mul_add(w[j], b.mul_add(v[j], a.mul_add(u[j], row[j]))),
                    );
                }
            }
            for (f, values) in tail.iter().zip(ys[groups.len() * 4 * n..].chunks_exact(n)) {
                let a = f.w * (-f.u * x).exp();
                for (p, &v) in row.iter_mut().zip(values) {
                    *p = a.mul_add(v, *p);
                }
            }
            for (&p, &(_, wy)) in row.iter().zip(nodes) {
                if !p.is_finite() {
                    return Err("nonfinite tensor payoff");
                }
                sum += wx * wy * (self.sign * (1. - p)).max(0.);
            }
        }
        let value = self.discount * sum;
        if value.is_finite() {
            Ok(value)
        } else {
            Err("nonfinite tensor price")
        }
    }
    pub fn price(&self) -> Result<f64> {
        // If the final redemption is nonpositive the payer always exercises.
        if self.flows.iter().all(|f| f.w < 0.) {
            let value = self
                .flows
                .iter()
                .map(|f| f.w * (0.5 * (f.u * f.u + f.v * f.v)).exp())
                .sum::<f64>();
            let price = self.discount * (1. - value);
            if !price.is_finite() {
                return Err("nonfinite redemption");
            }
            return Ok(if self.sign > 0. { price } else { 0. });
        }
        let f = self.flows[0];
        if self.flows.iter().all(|f| f.u == 0. && f.v == 0.) {
            let pv = self.flows.iter().map(|z| z.w).sum::<f64>();
            if !pv.is_finite() {
                return Err("nonfinite cash flows");
            }
            return Ok(self.discount * (self.sign * (1. - pv)).max(0.));
        }
        if self.flows.len() == 1 {
            let s = f.u.hypot(f.v);
            let h = f.w.ln() / s;
            let forward = f.w * (0.5 * s * s).exp();
            let pv = self.discount
                * self.sign
                * (phi(-self.sign * h) - forward * phi(-self.sign * (h + s)));
            if !pv.is_finite() {
                return Err("nonfinite bond option");
            }
            return Ok(pv.max(0.));
        }
        // Align the conditioning direction with the bisector of the shortest
        // and longest bond loadings. Their angle is monotone in maturity.
        let angle = |f: &Flow| f.u.atan2(f.v);
        let (sin, cos) =
            (0.5 * (angle(&self.flows[0]) + angle(self.flows.last().unwrap()))).sin_cos();
        let mut rotated: Vec<_> = self
            .flows
            .iter()
            .map(|f| Flow {
                w: f.w,
                u: cos * f.u - sin * f.v,
                v: sin * f.u + cos * f.v,
            })
            .collect();
        // Signed coupons still have a single exercise boundary when the
        // positive redemption has the largest loading. Divide by its exponential
        // to see the remaining terms are monotone. The original residual axis
        // has increasing loadings even if the rotated axis does not.
        if f.w < 0.
            && rotated
                .iter()
                .any(|g| g.v < 0. || g.v > rotated.last().unwrap().v)
        {
            rotated.copy_from_slice(&self.flows);
        }
        if f.w < 0. && rotated.last().unwrap().v <= 0. {
            return Err("signed coupons need a nondegenerate conditioning direction");
        }
        let mut work = vec![0.; self.flows.len()];
        let mut total = 0.;
        // Conditional exercise is monotone in the independent residual.
        for i in -96..=96 {
            let x = i as f64 / 12.;
            for (w, f) in work.iter_mut().zip(&rotated) {
                *w = f.w * (-f.u * x).exp();
            }
            let value = |y: f64| {
                work.iter()
                    .zip(&rotated)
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
                    for (w, f) in work.iter().zip(&rotated) {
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
                    y = if slope > 0. && next > lo && next < hi {
                        next
                    } else {
                        (lo + hi) * 0.5
                    };
                }
            }
            let y = (lo + hi) * 0.5;
            let mut pv = phi(-self.sign * y);
            for (w, f) in work.iter().zip(&rotated) {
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
    /// Rank of the undamped weighted Jacobian at the fitted parameters.
    pub rank: usize,
    /// Pricing errors multiplied by the square root of normalized quote weights.
    pub residuals: Vec<f64>,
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
        && initial.sigma > 0.
        && initial.eta > 0.
        && initial.rho.abs() < 1.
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
    let norm = |r: &[f64]| r.iter().fold(0_f64, |v, x| v.hypot(*x));
    let mut r = residual(x)?;
    let mut damping = 1e-3_f64;
    let mut iterations = 0;
    let mut jac = vec![[0.; 5]; r.len() + 5];
    let mut rhs = vec![0.; r.len() + 5];
    let mut system = jac.clone();
    let mut refresh = true;
    loop {
        if refresh {
            jac.fill([0.; 5]);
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
            refresh = false;
        }
        let error = norm(&r);
        if !error.is_finite() || jac.iter().flatten().any(|v| !v.is_finite()) {
            return Err("nonfinite calibration system");
        }
        if iterations >= limit || error <= tolerance || damping > 1e12 {
            break;
        }
        iterations += 1;
        for j in 0..5 {
            if free[j] {
                let scale = jac[..r.len()].iter().fold(0_f64, |s, row| s.hypot(row[j]));
                jac[r.len() + j][j] = damping.sqrt() * scale.max(1e-7);
            }
        }
        rhs.fill(0.);
        for (v, e) in rhs.iter_mut().zip(&r) {
            *v = -*e;
        }
        system.copy_from_slice(&jac);
        let (dx, _) = crate::mc::solve(&mut system, &mut rhs);
        let trial = std::array::from_fn(|i| x[i] + dx[i].clamp(-1., 1.));
        if let Ok(next) = residual(trial) {
            if norm(&next) < norm(&r) {
                x = trial;
                r = next;
                refresh = true;
                damping = (damping / 3.).max(1e-12);
                continue;
            }
        }
        damping *= 10.;
    }
    let (_, rank) = crate::mc::solve(&mut jac[..r.len()], &mut rhs[..r.len()]);
    Ok(Fit {
        rank,
        residuals: r.clone(),
        model: decode(x),
        weighted_rmse: norm(&r),
        iterations,
        converged: norm(&r) <= tolerance,
    })
}
