//! Out-of-sample Longstaff-Schwartz policy and nested Andersen-Broadie dual.
use crate::{Result, Rng, Stopping};

/// Path counts for policy training, independent evaluation, and conditional
/// policy rollouts per evaluation node, respectively.
#[derive(Clone, Copy, Debug)]
pub struct Config {
    pub training: usize,
    pub outer: usize,
    pub inner: usize,
    pub seed: u64,
}

/// The bounds hold in expectation for the simulated stopping problem.
/// Standard errors condition on the fitted policy. The gap is paired.
#[derive(Clone, Copy, Debug)]
pub struct Bounds {
    pub lower: f64,
    pub upper: f64,
    pub lower_se: f64,
    pub upper_se: f64,
    pub gap_se: f64,
}

const TERMS: usize = 10;
type Row = [f64; TERMS];

#[derive(Default, Clone, Copy)]
struct Policy {
    center: [f64; 3],
    scale: [f64; 3],
    beta: Row,
}

#[derive(Default, Clone, Copy)]
struct Node {
    x: [f64; 3],
    reward: f64,
}

impl Node {
    fn read<P: Stopping>(p: &P, i: usize, state: &[f64]) -> Result<Self> {
        let reward = p.reward(i, state);
        let x = if i + 1 == p.stages() {
            [0.; 3]
        } else {
            p.features(i, state)
        };
        if !reward.is_finite()
            || !x.iter().all(|v| v.is_finite())
            || !state.iter().all(|v| v.is_finite())
        {
            return Err("non-finite simulation node");
        }
        Ok(Self { x, reward })
    }
}

impl Policy {
    #[inline]
    fn row(&self, x: [f64; 3]) -> Row {
        let [a, b, c]: [f64; 3] = std::array::from_fn(|i| (x[i] - self.center[i]) * self.scale[i]);
        [1., a, b, c, a * a, a * b, a * c, b * b, b * c, c * c]
    }

    fn stop(&self, node: Node) -> Result<bool> {
        let c = self
            .row(node.x)
            .iter()
            .zip(self.beta)
            .map(|(a, b)| a * b)
            .sum::<f64>();
        if !c.is_finite() {
            return Err("non-finite continuation estimate");
        }
        Ok(node.reward >= c)
    }

    fn fit(nodes: &[Node], cash: &[f64], design: &mut [Row], rhs: &mut [f64]) -> Self {
        let mut p = Self::default();
        for (k, n) in nodes.iter().enumerate() {
            for j in 0..3 {
                let d = n.x[j] - p.center[j];
                p.center[j] += d / (k + 1) as f64;
                p.scale[j] += d * (n.x[j] - p.center[j]);
            }
        }
        for v in &mut p.scale {
            if *v > 0. {
                *v = (nodes.len() as f64 / *v).sqrt();
            }
        }
        for (row, n) in design.iter_mut().zip(nodes) {
            *row = p.row(n.x);
        }
        rhs.copy_from_slice(cash);
        p.beta = solve(design, rhs);
        p
    }
}

// Column-pivoted Householder QR. Drop dependent terms, common for
// deterministic fixings, without squaring the condition number.
fn solve(a: &mut [Row], y: &mut [f64]) -> Row {
    let mut order: [usize; TERMS] = std::array::from_fn(|i| i);
    let mut rank = 0;
    let mut threshold = 0.;
    for k in 0..TERMS.min(a.len()) {
        let mut norms = [0.; TERMS];
        for row in &a[k..] {
            for j in k..TERMS {
                norms[j] += row[j] * row[j];
            }
        }
        let mut pivot = k;
        for j in k + 1..TERMS {
            if norms[j] > norms[pivot] {
                pivot = j;
            }
        }
        let norm = norms[pivot].sqrt();
        if k == 0 {
            threshold = norm * f64::EPSILON * a.len().max(TERMS) as f64;
        }
        if norm <= threshold {
            break;
        }
        order.swap(k, pivot);
        for row in &mut *a {
            row.swap(k, pivot);
        }
        let diagonal = -norm.copysign(a[k][k]);
        a[k][k] -= diagonal;
        let denom = -diagonal * a[k][k];
        let mut dots = [0.; TERMS];
        let mut dy = 0.;
        for (row, b) in a[k..].iter().zip(&y[k..]) {
            for j in k + 1..TERMS {
                dots[j] += row[k] * row[j];
            }
            dy += row[k] * b;
        }
        for (row, b) in a[k..].iter_mut().zip(&mut y[k..]) {
            let w = row[k] / denom;
            for j in k + 1..TERMS {
                row[j] -= w * dots[j];
            }
            *b -= w * dy;
        }
        a[k][k] = diagonal;
        rank += 1;
    }
    let mut beta = [0.; TERMS];
    for k in (0..rank).rev() {
        let mut b = y[k];
        for j in k + 1..rank {
            b -= a[k][j] * beta[order[j]];
        }
        beta[order[k]] = b / a[k][k];
    }
    beta
}

fn train<P: Stopping>(p: &P, n: usize, start: &[f64], rng: &mut Rng) -> Result<Vec<Policy>> {
    let last = p.stages() - 1;
    let mut policy = vec![Policy::default(); last];
    if last == 0 {
        return Ok(policy);
    }
    let mut states = vec![Node::default(); n.checked_mul(last).ok_or("path count overflow")?];
    let mut cash = vec![0.; n];
    let mut s = start.to_vec();
    for k in 0..n {
        s.copy_from_slice(start);
        for i in 0..last {
            p.advance(i, &mut s, rng);
            states[i * n + k] = Node::read(p, i, &s)?;
        }
        p.advance(last, &mut s, rng);
        cash[k] = Node::read(p, last, &s)?.reward;
    }
    let mut a = vec![[0.; TERMS]; n];
    let mut b = vec![0.; n];
    for (fit, nodes) in policy.iter_mut().zip(states.chunks_exact(n)).rev() {
        *fit = Policy::fit(nodes, &cash, &mut a, &mut b);
        for (payment, node) in cash.iter_mut().zip(nodes) {
            if fit.stop(*node)? {
                *payment = node.reward;
            }
        }
    }
    Ok(policy)
}

fn rollout<P: Stopping>(
    p: &P,
    policy: &[Policy],
    from: usize,
    state: &mut [f64],
    rng: &mut Rng,
) -> Result<f64> {
    for (j, rule) in policy.iter().enumerate().skip(from) {
        p.advance(j, state, rng);
        let node = Node::read(p, j, state)?;
        if rule.stop(node)? {
            return Ok(node.reward);
        }
    }
    p.advance(policy.len(), state, rng);
    Ok(Node::read(p, policy.len(), state)?.reward)
}

#[derive(Default)]
struct Moments {
    mean: f64,
    m2: f64,
}

impl Moments {
    fn add(&mut self, v: f64, n: usize) -> Result<()> {
        let d = v - self.mean;
        self.mean += d / n as f64;
        self.m2 += d * (v - self.mean);
        if !self.m2.is_finite() {
            return Err("non-finite Monte Carlo estimate");
        }
        Ok(())
    }

    fn se(&self, n: usize) -> f64 {
        (self.m2 / (n - 1) as f64 / n as f64).sqrt()
    }
}

/// Train a quadratic policy on all training paths, then estimate paired bounds.
/// State must include all path history needed to restart at a decision node.
/// Each reward is in time-zero numeraire units including prior payments.
/// The final stage settles unconditionally, including any lapse alternative.
pub fn bounds<P: Stopping>(p: &P, config: Config) -> Result<Bounds> {
    let Config {
        training,
        outer,
        inner,
        seed,
    } = config;
    if p.stages() == 0 || training == 0 || outer < 2 || inner == 0 {
        return Err("need stages, training and inner paths, and at least two outer paths");
    }
    let start = p.initial();
    let mut rng = Rng::new(seed);
    // Offset by half the SplitMix64 period to keep outer paths independent of inner budgets.
    let mut nested = Rng::new(seed ^ (1 << 63));
    let policy = train(p, training, &start, &mut rng)?;
    let mut state = start.clone();
    let mut branch = start.clone();
    let mut lower = Moments::default();
    let mut upper = Moments::default();
    let mut gap = Moments::default();
    for k in 1..=outer {
        state.copy_from_slice(&start);
        let mut first = None;
        let mut compensator = 0.;
        let mut best = f64::NEG_INFINITY;
        // Policy value V_i equals H_i on exercise and C_i on continuation.
        // V_i + sum_{j<i}(V_j-C_j) is a martingale. Conditional rollouts
        // estimate C_i without bias, so taking the max preserves the bound.
        for (i, rule) in policy.iter().enumerate() {
            p.advance(i, &mut state, &mut rng);
            let node = Node::read(p, i, &state)?;
            let mut continuation = 0.;
            for r in 1..=inner {
                branch.copy_from_slice(&state);
                let v = rollout(p, &policy, i + 1, &mut branch, &mut nested)?;
                continuation += (v - continuation) / r as f64;
            }
            let excess = node.reward - continuation;
            if !excess.is_finite() {
                return Err("non-finite policy premium");
            }
            if rule.stop(node)? {
                first.get_or_insert(node.reward);
                best = best.max(-compensator);
                compensator += excess;
            } else {
                best = best.max(excess - compensator);
            }
        }
        p.advance(policy.len(), &mut state, &mut rng);
        let terminal = Node::read(p, policy.len(), &state)?.reward;
        let payment = first.unwrap_or(terminal);
        best = best.max(-compensator);
        lower.add(payment, k)?;
        upper.add(payment + best, k)?;
        gap.add(best, k)?;
    }
    Ok(Bounds {
        lower: lower.mean,
        upper: upper.mean,
        lower_se: lower.se(outer),
        upper_se: upper.se(outer),
        gap_se: gap.se(outer),
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    // A symmetric first move, then bounded zero-mean noise. Exercising
    // for zero after a down move and otherwise holding has value 1/2.
    struct Walk(bool);
    impl Stopping for Walk {
        fn stages(&self) -> usize {
            2
        }
        fn initial(&self) -> Vec<f64> {
            vec![0.]
        }
        fn advance(&self, i: usize, state: &mut [f64], rng: &mut Rng) {
            state[0] += rng.normal().signum() * if i == 0 { 1. } else { 0.25 };
        }
        fn reward(&self, i: usize, s: &[f64]) -> f64 {
            if i == 0 {
                0.
            } else {
                s[0]
            }
        }
        fn features(&self, _: usize, s: &[f64]) -> [f64; 3] {
            if self.0 {
                [s[0], 2. * s[0], 1.]
            } else {
                [0.; 3]
            }
        }
    }

    #[test]
    fn exact_stopping_boundary_and_information_gap() {
        let cfg = Config {
            training: 256,
            outer: 8192,
            inner: 16,
            seed: 91,
        };
        let fitted = bounds(&Walk(true), cfg).unwrap();
        assert!((fitted.lower - 0.5).abs() < 5. * fitted.lower_se);
        assert_eq!(fitted.lower, fitted.upper);
        let cheap = bounds(&Walk(true), Config { inner: 1, ..cfg }).unwrap();
        assert_eq!(fitted.lower, cheap.lower);
        assert_eq!(fitted.gap_se, 0.);
        let blind = bounds(&Walk(false), cfg).unwrap();
        assert!(blind.lower.abs() < 5. * blind.lower_se + 1e-14);
        assert!((blind.upper - 0.5).abs() < 5. * blind.upper_se);
        assert!(blind.gap_se > 0.);
        assert!(bounds(&Walk(true), Config { inner: 0, ..cfg }).is_err());
    }

    #[test]
    fn recovers_cross_terms_with_different_units() {
        let mut rng = Rng::new(7);
        let nodes: Vec<_> = (0..64)
            .map(|_| Node {
                x: [1e-4 * rng.normal(), 10. * rng.normal(), rng.normal()],
                reward: 0.,
            })
            .collect();
        let cash: Vec<_> = nodes
            .iter()
            .map(|Node { x: [a, b, c], .. }| 1e4 * a * b + c * c - 2. * b + 3.)
            .collect();
        let fit = Policy::fit(&nodes, &cash, &mut [[0.; TERMS]; 64], &mut [0.; 64]);
        for (n, y) in nodes.iter().zip(cash) {
            let z = fit
                .row(n.x)
                .iter()
                .zip(fit.beta)
                .map(|(a, b)| a * b)
                .sum::<f64>();
            assert!((z - y).abs() < 1e-11);
        }
    }
}
