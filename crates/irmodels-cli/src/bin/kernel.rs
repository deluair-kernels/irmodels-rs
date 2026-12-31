use irmodels_core::{batch::PayerTable, g2::G2, history, Result};
use std::{
    fs,
    hint::black_box,
    io::{BufWriter, Write},
    thread,
    time::Instant,
};

fn main() -> std::result::Result<(), Box<dyn std::error::Error>> {
    let history = history::read(&fs::read_to_string("data/gsw.csv")?)?;
    let m = G2 {
        a: 0.08,
        b: 0.4,
        sigma: 0.012,
        eta: 0.009,
        rho: -0.55,
    };
    if std::env::args().nth(1).as_deref() == Some("--diagnostics") {
        return diagnostics(&history.last().unwrap().curve()?, m);
    }
    let curves: Vec<_> = history.into_iter().filter_map(|r| r.discounts).collect();
    let width = curves.len().div_ceil(9);
    let mut blocks: Vec<_> = curves
        .chunks(width)
        .map(|rows| vec![0.; 9 * rows.len()])
        .collect();
    let tables = (
        PayerTable::<9>::new(m, 1, 0.03)?,
        PayerTable::<8>::new(m, 2, 0.03)?,
        PayerTable::<7>::new(m, 3, 0.03)?,
        PayerTable::<6>::new(m, 4, 0.03)?,
        PayerTable::<5>::new(m, 5, 0.03)?,
        PayerTable::<4>::new(m, 6, 0.03)?,
        PayerTable::<3>::new(m, 7, 0.03)?,
        PayerTable::<2>::new(m, 8, 0.03)?,
        PayerTable::<1>::new(m, 9, 0.03)?,
    );
    for run in 0..10 {
        let rows = black_box(curves.as_slice());
        let start = Instant::now();
        thread::scope(|scope| -> Result<()> {
            let mut jobs = Vec::with_capacity(9);
            for (input, block) in rows.chunks(width).zip(&mut blocks) {
                let t = &tables;
                jobs.push(scope.spawn(move || -> Result<()> {
                    let mut dst = block.chunks_exact_mut(input.len());
                    t.0.prices(input, dst.next().unwrap())?;
                    t.1.prices(input, dst.next().unwrap())?;
                    t.2.prices(input, dst.next().unwrap())?;
                    t.3.prices(input, dst.next().unwrap())?;
                    t.4.prices(input, dst.next().unwrap())?;
                    t.5.prices(input, dst.next().unwrap())?;
                    t.6.prices(input, dst.next().unwrap())?;
                    t.7.prices(input, dst.next().unwrap())?;
                    t.8.prices(input, dst.next().unwrap())?;
                    Ok(())
                }));
            }
            for job in jobs {
                job.join().unwrap()?;
            }
            Ok(())
        })?;
        black_box(&blocks);
        let ns = start.elapsed().as_nanos();
        if run > 0 {
            println!("{ns} {:.17}", blocks.iter().flatten().sum::<f64>());
        }
    }
    let mut file = BufWriter::new(fs::File::create("target/rust.bin")?);
    for i in 0..9 {
        for block in &blocks {
            let n = block.len() / 9;
            for v in &block[i * n..(i + 1) * n] {
                file.write_all(&v.to_le_bytes())?;
            }
        }
    }
    file.flush()?;
    Ok(())
}

// Untimed diagnostics from the last observed curve. The benchmark driver
// supplies the historical two-factor forward loadings and checks the samples.
fn diagnostics(
    curve: &irmodels_core::Curve,
    m: G2,
) -> std::result::Result<(), Box<dyn std::error::Error>> {
    use irmodels_core::{
        g2::Grid,
        market::{Cheyette, Fmm, Sabr},
        mc::{Config, ErrorMethod::*},
        products::{diagnostics, price, Product},
    };
    use serde_json::json;
    let config = Config {
        training: 4096,
        outer: 8192,
        inner: 8,
        seed: 537,
    };
    let times: Vec<_> = (0..=10).map(f64::from).collect();
    let exercise = &[2, 3, 4, 5];
    let strike = 0.05;
    let swap = Product::Bermudan {
        exercise,
        end: 10,
        strike,
        payer: true,
    };
    let adi = m.bermudan(curve, &times, exercise, strike, true, Grid::default())?;
    let gaussian = Cheyette::new(
        curve,
        &times,
        [m.a, m.b],
        [m.sigma, m.eta],
        m.rho,
        [0.; 2],
        0.,
        1,
    )?;
    let report = diagnostics(&gaussian, swap, config)?;
    let clusters: Vec<_> = (0..config.outer).map(|i| i / 64).collect();
    let mut errors = serde_json::Map::new();
    for (name, method) in [
        ("HC0", Hc0),
        ("HC1", Hc1),
        ("HC2", Hc2),
        ("HC3", Hc3),
        ("CRV1", Crv1(&clusters)),
        ("CRV2", Crv2(&clusters)),
        ("CRV3", Crv3(&clusters)),
        ("HAC4", Bartlett { lags: 4 }),
        (
            "bootstrap",
            Bootstrap {
                draws: 256,
                seed: config.seed,
            },
        ),
    ] {
        errors.insert(name.to_string(), json!(report.standard_errors(method)?));
    }
    let mut paths = BufWriter::new(fs::File::create("target/paired.bin")?);
    for row in &report.paths {
        for v in row {
            paths.write_all(&v.to_le_bytes())?;
        }
    }
    paths.flush()?;
    let loads: Vec<Vec<f64>> = serde_json::from_reader(std::io::stdin())?;
    let sabr = Sabr {
        shift: 0.02,
        beta: 1.,
        nu: 0.15,
        leverage: vec![0., 0.],
    };
    let fmm = Fmm::new(curve, &times, &loads, sabr, 4)?;
    let note = Product::CallableRange {
        calls: exercise,
        low: 0.04,
        high: 0.06,
        coupon: 0.05,
    };
    let spread = Product::CmsSpread {
        fixing: 2,
        first_end: 10,
        second_end: 5,
        strike: 0.,
    };
    let summarize = |b: irmodels_core::mc::Bounds| {
        json!({"lower":b.lower,"upper":b.upper,
        "lower_se":b.lower_se,"upper_se":b.upper_se,"gap_se":b.gap_se})
    };
    let cms = price(&fmm, spread, config)?;
    let rfr = price(&fmm, note, config)?;
    let lmm = price(&fmm.fixing_in_advance(), note, config)?;
    println!(
        "{}",
        json!({"training":config.training,"outer":config.outer,"inner":config.inner,
        "seed":config.seed,"exercise":exercise,"strike":strike,"adi":adi,
        "cheyette":summarize(report.bounds),"ranks":report.ranks,"errors":errors,
        "cms":summarize(cms),"rfr_note":summarize(rfr),"lmm_note":summarize(lmm)})
    );
    Ok(())
}
