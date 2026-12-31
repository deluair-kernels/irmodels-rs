use irmodels_core::{calibration::European, g2::G2, Curve};
use std::{hint::black_box, time::Instant};

fn main() {
    let curve = Curve::new(&[(0., 1.), (35., (-1.05_f64).exp())]).unwrap();
    let dates: Vec<_> = (5..=35).map(f64::from).collect();
    let swap = European::new(
        G2 {
            a: 0.08,
            b: 0.4,
            sigma: 0.012,
            eta: 0.009,
            rho: -0.55,
        },
        &curve,
        &dates,
        0.03,
        true,
    )
    .unwrap();
    const N: usize = 512;
    let dx = 16. / N as f64;
    let points: Vec<_> = (0..N)
        .map(|i| {
            let x = (i as f64 + 0.5) * dx - 8.;
            (
                x,
                dx * (-0.5 * x * x).exp() / (2. * std::f64::consts::PI).sqrt(),
            )
        })
        .collect();
    let mut work = vec![0.; N * dates.len()];
    for i in 0..10 {
        let instrument = black_box(&swap);
        let start = Instant::now();
        let sum = instrument.tensor_price(&points, &mut work).unwrap();
        black_box(sum);
        let ns = start.elapsed().as_nanos();
        if i > 0 {
            println!("{ns} {sum:.17}");
        }
    }
}
