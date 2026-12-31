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
