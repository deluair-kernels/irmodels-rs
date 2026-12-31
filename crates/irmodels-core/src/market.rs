//! Single-curve RFR and quasi-Gaussian models under the last bond measure.
use crate::{Curve, Model, Result, Rng};

fn discounts(curve: &Curve, times: &[f64], steps: usize) -> Result<Vec<f64>> {
    if steps == 0
        || times.len() < 2
        || times[0] != 0.
        || times.windows(2).any(|w| w[1] <= w[0] || !w[1].is_finite())
    {
        return Err("expected positive substeps and increasing times from zero");
    }
    let d: Vec<_> = times.iter().map(|&t| curve.df(t)).collect();
    if d.iter().any(|p| *p <= 0. || !p.is_finite()) {
        return Err("invalid discount factor");
    }
    Ok(d)
}

/// Common lognormal volatility multiplier, initially one. Leverage is the
/// vector of correlations to the independent Brownian factors.
#[derive(Clone, Debug)]
pub struct Sabr {
    pub beta: f64,
    pub shift: f64,
    pub nu: f64,
    pub leverage: Vec<f64>,
}

const MAX_FACTORS: usize = 32;

/// Extended forwards reset in arrears. State entries before i are realized
/// compounded rates, entries i..n are live, and entry n is the multiplier.
pub struct Fmm {
    times: Vec<f64>,
    delta: Vec<f64>,
    terminal: f64,
    initial: Vec<f64>,
    loading: Vec<f64>,
    norm2: Vec<f64>,
    sabr: Sabr,
    residual: f64,
    in_advance: bool,
    steps: usize,
}
impl Fmm {
    /// Switch from in-arrears FMM to displaced SABR-LMM. Each rate freezes
    /// at the start of its accrual period instead of the end.
    pub fn fixing_in_advance(mut self) -> Self {
        self.in_advance = true;
        self
    }

    /// One row per accrual period, one column per Brownian factor (1 to 32).
    /// The shifted rate has an absorbing boundary at zero.
    pub fn new(
        curve: &Curve,
        times: &[f64],
        loadings: &[Vec<f64>],
        sabr: Sabr,
        substeps: usize,
    ) -> Result<Self> {
        let df = discounts(curve, times, substeps)?;
        let dim = sabr.leverage.len();
        let len2 = sabr.leverage.iter().map(|v| v * v).sum::<f64>();
        if !(1..=MAX_FACTORS).contains(&dim)
            || loadings.len() != times.len() - 1
            || loadings.iter().any(|l| l.len() != dim)
            || !(0.0..=1.0).contains(&len2)
            || !(0.0..=1.0).contains(&sabr.beta)
            || !sabr.shift.is_finite()
            || !(sabr.nu.is_finite() && sabr.nu >= 0.)
        {
            return Err("invalid SABR parameters or factor dimensions");
        }
        let norm2: Vec<f64> = loadings
            .iter()
            .map(|l| l.iter().map(|v| v * v).sum())
            .collect();
        if norm2.iter().any(|x| !x.is_finite()) {
            return Err("invalid factor loadings");
        }
        let delta: Vec<_> = times.windows(2).map(|w| w[1] - w[0]).collect();
        let mut initial = Vec::with_capacity(times.len());
        for (i, &d) in delta.iter().enumerate() {
            let f = (df[i] - df[i + 1]) / df[i + 1] / d;
            if d * sabr.shift >= 1. || f + sabr.shift <= 0. || !(f + sabr.shift).is_finite() {
                return Err(
                    "shift must keep initial shifted rates and all accrual factors positive",
                );
            }
            initial.push(f);
        }
        initial.push(1.);
        Ok(Self {
            times: times.to_vec(),
            delta,
            terminal: df[df.len() - 1],
            initial,
            loading: loadings.concat(),
            norm2,
            sabr,
            residual: (1. - len2).sqrt(),
            in_advance: false,
            steps: substeps,
        })
    }
}
impl Model for Fmm {
    fn times(&self) -> &[f64] {
        &self.times
    }
    fn initial(&self) -> Vec<f64> {
        self.initial.clone()
    }
    fn step_fixing(&self, i: usize, state: &mut [f64], rng: &mut Rng) -> f64 {
        self.step(i, state, rng);
        state[i]
    }
    fn bond(&self, i: usize, j: usize, state: &[f64]) -> f64 {
        1. / self.delta[i..j]
            .iter()
            .zip(&state[i..j])
            .fold(1., |p, (d, f)| p * (1. + d * f))
    }
    fn swap(&self, i: usize, end: usize, s: &[f64]) -> (f64, f64) {
        let mut annuity = 0.;
        let mut inverse = 1.;
        let mut floating = 0.;
        for (&delta, &rate) in self.delta[i..end].iter().zip(&s[i..end]) {
            inverse *= 1. + delta * rate;
            let pv = delta / inverse;
            annuity += pv;
            floating += rate * pv;
        }
        (floating / annuity, annuity)
    }
    fn deflator(&self, i: usize, state: &[f64]) -> f64 {
        self.terminal / self.bond(i, self.delta.len(), state)
    }
    fn step(&self, i: usize, state: &mut [f64], rng: &mut Rng) {
        let n = self.delta.len();
        let dim = self.sabr.leverage.len();
        let dt = self.delta[i] / self.steps as f64;
        let root = dt.sqrt();
        // Integrate the linear decay against dW exactly. Conditional on ΔW,
        // the remaining Brownian bridge has variance dt/(12*steps²).
        let bridge = 1. / (12f64.sqrt() * self.steps as f64);
        let mut z = [0.; MAX_FACTORS];
        for h in 0..self.steps {
            let mut a_noise = 0.;
            for (x, &r) in z.iter_mut().zip(&self.sabr.leverage) {
                *x = rng.normal();
                a_noise += *x * r;
            }
            // Terminal-measure drift uses the sum of all later absolute
            // diffusions weighted by delta / (1 + delta * F). Accumulate
            // from pre-step rates before overwriting them in reverse order.
            let mut suffix = [0.; MAX_FACTORS];
            let alpha = state[n];
            for j in (i + usize::from(self.in_advance)..n).rev() {
                let old = state[j];
                let shifted = old + self.sabr.shift;
                if shifted == 0. || self.norm2[j] == 0. {
                    continue;
                }
                let scale = if self.sabr.beta == 1. {
                    alpha
                } else {
                    alpha * shifted.powf(self.sabr.beta - 1.)
                };
                let mut noise = 0.;
                let mut drift = 0.;
                let weight = self.delta[j] * shifted * scale / (1. + self.delta[j] * old);
                for (k, &v) in self.loading[j * dim..(j + 1) * dim].iter().enumerate() {
                    noise += v * z[k];
                    drift += v * suffix[k];
                    suffix[k] += v * weight;
                }
                let (gamma, extra, shock) = if j == i {
                    let g = 1. - (h as f64 + 0.5) / self.steps as f64;
                    (
                        g,
                        bridge * bridge,
                        g * noise + bridge * self.norm2[j].sqrt() * rng.normal(),
                    )
                } else {
                    (1., 0., noise)
                };
                let exponent = scale
                    * (root * shock
                        - dt * gamma * drift
                        - 0.5 * dt * scale * self.norm2[j] * (gamma * gamma + extra));
                state[j] = shifted * exponent.exp() - self.sabr.shift;
            }
            if self.sabr.nu != 0. {
                let vol = self.sabr.nu * root;
                state[n] *= (vol * (a_noise + self.residual * rng.normal() - 0.5 * vol)).exp();
            }
        }
    }
}

fn b(k: f64, t: f64) -> f64 {
    if k == 0. {
        t
    } else {
        -(-k * t).exp_m1() / k
    }
}

struct Transition {
    decay: [f64; 2],
    covariance: [f64; 3],
    chol: [f64; 3],
    vol: f64,
}

/// Two-factor Cheyette. State is [x1,x2,y11,y12,y22,alpha].
pub struct Cheyette {
    times: Vec<f64>,
    df: Vec<f64>,
    k: [f64; 2],
    skew: [f64; 2],
    steps: usize,
    transitions: Vec<Transition>,
}
impl Cheyette {
    /// Local factor scale is alpha * sigma_i * max(1 + skew_i * sum(x), 0).
    /// Independent lognormal alpha has annualized volatility nu.
    #[allow(clippy::too_many_arguments)]
    pub fn new(
        curve: &Curve,
        times: &[f64],
        reversion: [f64; 2],
        sigma: [f64; 2],
        rho: f64,
        skew: [f64; 2],
        nu: f64,
        substeps: usize,
    ) -> Result<Self> {
        let df = discounts(curve, times, substeps)?;
        if reversion
            .iter()
            .chain(&sigma)
            .chain([&nu])
            .any(|v| !v.is_finite() || *v < 0.)
            || skew.iter().any(|v| !v.is_finite())
            || !(-1.0..=1.0).contains(&rho)
        {
            return Err("invalid Cheyette parameters");
        }
        let [a, c] = reversion;
        let [u, v] = sigma;
        let mut transitions = Vec::with_capacity(times.len() - 1);
        for pair in times.windows(2) {
            let dt = (pair[1] - pair[0]) / substeps as f64;
            let h = u * u * b(2. * a, dt);
            let m = rho * u * v * b(a + c, dt);
            let l = v * v * b(2. * c, dt);
            if !h.is_finite() || !m.is_finite() || !l.is_finite() {
                return Err("invalid Cheyette covariance");
            }
            let lower = if h == 0. { 0. } else { m / h.sqrt() };
            transitions.push(Transition {
                decay: [(-a * dt).exp(), (-c * dt).exp()],
                covariance: [h, m, l],
                chol: [h.sqrt(), lower, (l - lower * lower).max(0.).sqrt()],
                vol: nu * dt.sqrt(),
            })
        }
        Ok(Self {
            times: times.to_vec(),
            df,
            k: reversion,
            skew,
            steps: substeps,
            transitions,
        })
    }
}
impl Model for Cheyette {
    fn times(&self) -> &[f64] {
        &self.times
    }
    fn initial(&self) -> Vec<f64> {
        vec![0., 0., 0., 0., 0., 1.]
    }
    fn bond(&self, i: usize, j: usize, s: &[f64]) -> f64 {
        let t = self.times[j] - self.times[i];
        let u = b(self.k[0], t);
        let v = b(self.k[1], t);
        self.df[j] / self.df[i]
            * (-u * s[0] - v * s[1] - 0.5 * (u * u * s[2] + 2. * u * v * s[3] + v * v * s[4])).exp()
    }
    fn deflator(&self, i: usize, state: &[f64]) -> f64 {
        let n = self.df.len() - 1;
        self.df[n] / self.bond(i, n, state)
    }
    fn step(&self, i: usize, s: &mut [f64], rng: &mut Rng) {
        let tr = &self.transitions[i];
        let [d, e] = tr.decay;
        let [h, m, l] = tr.covariance;
        let [p, q, r] = tr.chol;
        let end = self.times[self.times.len() - 1] - self.times[i + 1];
        let dt = (self.times[i + 1] - self.times[i]) / self.steps as f64;
        // Under the terminal measure z = x + y B(t,T_N) is driftless
        // apart from mean reversion. Freeze volatility, then integrate the
        // OU transition and its covariance exactly on this subinterval.
        let start = self.times[self.times.len() - 1] - self.times[i];
        let u = b(self.k[0], start);
        let v = b(self.k[1], start);
        let mut z = s[0] + s[2] * u + s[3] * v;
        let mut w = s[1] + s[3] * u + s[4] * v;
        for j in (0..self.steps).rev() {
            let x = s[0] + s[1];
            let f = s[5] * (1. + self.skew[0] * x).max(0.);
            let g = s[5] * (1. + self.skew[1] * x).max(0.);
            let shock = rng.normal();
            z = d * z + f * p * shock;
            w = e * w + g * (q * shock + r * rng.normal());
            s[2] = d * d * s[2] + f * f * h;
            s[3] = d * e * s[3] + f * g * m;
            s[4] = e * e * s[4] + g * g * l;
            let rem = end + j as f64 * dt;
            let u = b(self.k[0], rem);
            let v = b(self.k[1], rem);
            s[0] = z - s[2] * u - s[3] * v;
            s[1] = w - s[3] * u - s[4] * v;
            if tr.vol != 0. {
                s[5] *= (tr.vol * (rng.normal() - 0.5 * tr.vol)).exp()
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    const TIMES: [f64; 4] = [0., 0.5, 1., 2.];
    fn curve() -> Curve {
        Curve::new(&[(0., 1.), (1., 0.97), (2., 0.92)]).unwrap()
    }

    fn check_curve(m: &impl Model) {
        let mut rng = Rng::new(22117);
        let init = m.initial();
        for (j, &t) in TIMES.iter().enumerate() {
            assert!((m.bond(0, j, &init) - curve().df(t)).abs() < 1e-14);
        }
        let mut s = init.clone();
        let mut sum = [0.; 3];
        let mut sq = [0.; 3];
        const N: usize = 32768;
        for _ in 0..N {
            s.copy_from_slice(&init);
            for i in 1..TIMES.len() {
                m.step(i - 1, &mut s, &mut rng);
                let d = m.deflator(i, &s);
                assert!((m.bond(i, 3, &s) * d - 0.92).abs() < 1e-14);
                let err = d - curve().df(TIMES[i]);
                sum[i - 1] += err;
                sq[i - 1] += err * err;
            }
        }
        for j in 0..3 {
            assert!(sum[j].abs() <= 5. * sq[j].sqrt() + 1e-9)
        }
    }

    #[test]
    fn terminal_measure_repricing() {
        let f = Fmm::new(
            &curve(),
            &TIMES,
            &[vec![0.1, 0.], vec![0.09, 0.04], vec![0.08, 0.05]],
            Sabr {
                beta: 0.8,
                shift: 0.02,
                nu: 0.2,
                leverage: vec![-0.3, 0.1],
            },
            8,
        )
        .unwrap();
        check_curve(&f);
        let lmm = f.fixing_in_advance();
        check_curve(&lmm);
        let mut s = lmm.initial();
        let reset = s[0];
        lmm.step(0, &mut s, &mut Rng::new(9));
        assert_eq!(s[0], reset);
        let c = Cheyette::new(
            &curve(),
            &TIMES,
            [0., 0.2],
            [0.01, 0.02],
            -0.6,
            [1., -2.],
            0.2,
            4,
        )
        .unwrap();
        check_curve(&c)
    }

    #[test]
    fn in_arrears_variance_and_freezing() {
        let f = Fmm::new(
            &curve(),
            &TIMES,
            &[vec![0.3], vec![0.], vec![0.]],
            Sabr {
                beta: 1.,
                shift: 0.01,
                nu: 0.,
                leverage: vec![0.],
            },
            1,
        )
        .unwrap();
        let mut rng = Rng::new(71);
        let mut second = 0.;
        let mut state = f.initial();
        let initial = state[0];
        // Integral over [0,delta] of (1 - t/delta)^2 = delta/3.
        let var = 0.3 * 0.3 * 0.5 / 3.;
        const N: usize = 65536;
        for _ in 0..N {
            state[0] = initial;
            f.step(0, &mut state, &mut rng);
            let realized = state[0];
            second += (((realized + 0.01) / (initial + 0.01)).ln() + 0.5 * var).powi(2);
            f.step(1, &mut state, &mut rng);
            assert_eq!(state[0], realized);
        }
        assert!((second / (N as f64 * var) - 1.).abs() < 5. * (2. / N as f64).sqrt())
    }

    #[test]
    fn gaussian_covariance_matches_integral() {
        let c = Cheyette::new(
            &curve(),
            &TIMES,
            [0., 0.2],
            [0.01, 0.02],
            -0.6,
            [0., 0.],
            0.,
            7,
        )
        .unwrap();
        let mut state = c.initial();
        let mut rng = Rng::new(3);
        for i in 0..3 {
            c.step(i, &mut state, &mut rng)
        }
        assert!((state[2] - 0.0002).abs() < 1e-16);
        assert!((state[3] + 0.00012 * (1. - (-0.4_f64).exp()) / 0.2).abs() < 1e-16);
        assert!((state[4] - 0.0004 * (1. - (-0.8_f64).exp()) / 0.4).abs() < 1e-16);
    }
}
