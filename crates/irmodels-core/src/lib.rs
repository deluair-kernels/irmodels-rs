#![forbid(unsafe_code)]
pub type Result<T> = std::result::Result<T, &'static str>;

#[derive(Clone, Debug)]
pub struct Curve {
    nodes: Vec<(f64, f64)>,
}
impl Curve {
    pub fn new(nodes: &[(f64, f64)]) -> Result<Self> {
        if nodes.len() < 2
            || nodes[0] != (0., 1.)
            || nodes.windows(2).any(|p| {
                !(p[1].0.is_finite() && p[1].0 > p[0].0 && p[1].1.is_finite() && p[1].1 > 0.)
            })
        {
            return Err("invalid discount curve");
        }
        Ok(Self {
            nodes: nodes.iter().map(|&(t, d)| (t, d.ln())).collect(),
        })
    }
    pub fn df(&self, t: f64) -> f64 {
        let i = self
            .nodes
            .partition_point(|x| x.0 < t)
            .clamp(1, self.nodes.len() - 1);
        let (a, x) = self.nodes[i - 1];
        let (b, y) = self.nodes[i];
        (x + (t - a) / (b - a) * (y - x)).exp()
    }
}

/// SplitMix64 with paired Box-Muller normal draws.
pub struct Rng {
    state: u64,
    spare: Option<f64>,
}
impl Rng {
    pub fn new(seed: u64) -> Self {
        Self {
            state: seed,
            spare: None,
        }
    }
    fn uniform(&mut self) -> f64 {
        self.state = self.state.wrapping_add(0x9e3779b97f4a7c15);
        let mut x = self.state;
        x = (x ^ (x >> 30)).wrapping_mul(0xbf58476d1ce4e5b9);
        x = (x ^ (x >> 27)).wrapping_mul(0x94d049bb133111eb);
        (((x ^ (x >> 31)) >> 12) as f64 + 0.5) * 2f64.powi(-52)
    }
    pub fn normal(&mut self) -> f64 {
        if let Some(z) = self.spare.take() {
            return z;
        }
        let r = (-2. * self.uniform().ln()).sqrt();
        let (s, c) = (std::f64::consts::TAU * self.uniform()).sin_cos();
        self.spare = Some(r * s);
        r * c
    }
}

/// Event times start at zero. Step i evolves from i to i+1.
pub trait Model {
    fn times(&self) -> &[f64];
    fn initial(&self) -> Vec<f64>;
    fn step(&self, i: usize, state: &mut [f64], rng: &mut Rng);
    /// Advance one period and return its index fixing. Default is a reset in advance.
    fn step_fixing(&self, i: usize, state: &mut [f64], rng: &mut Rng) -> f64 {
        let fixing =
            (1. / self.bond(i, i + 1, state) - 1.) / (self.times()[i + 1] - self.times()[i]);
        self.step(i, state, rng);
        fixing
    }
    fn bond(&self, i: usize, j: usize, state: &[f64]) -> f64;
    /// Par rate and annuity for the grid coupons from i to end.
    fn swap(&self, i: usize, end: usize, s: &[f64]) -> (f64, f64) {
        let times = self.times();
        let mut a = 0.;
        let mut p = 1.;
        for j in i + 1..=end {
            p = self.bond(i, j, s);
            a += (times[j] - times[j - 1]) * p;
        }
        ((1. - p) / a, a)
    }
    /// Initial numeraire divided by the current numeraire.
    fn deflator(&self, i: usize, state: &[f64]) -> f64;
}

/// All rewards in time-zero numeraire units. Advance to the requested stage.
pub trait Stopping {
    fn stages(&self) -> usize;
    fn initial(&self) -> Vec<f64>;
    fn advance(&self, stage: usize, state: &mut [f64], rng: &mut Rng);
    fn reward(&self, stage: usize, state: &[f64]) -> f64;
    /// Whether the fitted policy may exercise before the final decision.
    fn can_exercise(&self, _reward: f64) -> bool {
        true
    }
    fn features(&self, stage: usize, state: &[f64]) -> [f64; 3];
}

pub mod batch;
pub mod calibration;
pub mod g2;
pub mod history;
pub mod market;
pub mod mc;
pub mod products;
