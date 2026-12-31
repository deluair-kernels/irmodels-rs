use irmodels_core::{
    calibration::{calibrate, European, Quote},
    g2::{Grid, G2},
    market::{Cheyette, Fmm, Sabr},
    mc::Config,
    products::{price, Product},
    Curve,
};

fn inputs() -> (Curve, G2) {
    (
        Curve::new(&[(0., 1.), (3., (-0.09_f64).exp()), (10., (-0.35_f64).exp())]).unwrap(),
        G2 {
            a: 0.08,
            b: 0.4,
            sigma: 0.012,
            eta: 0.009,
            rho: -0.55,
        },
    )
}
const CONFIG: Config = Config {
    training: 2048,
    outer: 8192,
    inner: 8,
    seed: 537,
};
#[test]
fn european_parity_adi_and_gaussian_mc() {
    let (curve, m) = inputs();
    let t = [0., 1., 2., 3., 4., 5., 6.];
    let k = 0.035;
    let european = |payer| {
        European::new(m, &curve, &t[2..], k, payer)
            .unwrap()
            .price()
            .unwrap()
    };
    let p = european(true);
    let forward =
        curve.df(2.) - curve.df(6.) - k * t[3..].iter().map(|&d| curve.df(d)).sum::<f64>();
    assert!((p - european(false) - forward).abs() < 1e-13);
    let adi = m
        .bermudan(&curve, &t, &[2], k, true, Grid::default())
        .unwrap();
    assert!((adi - p).abs() < 0.00003, "{p} {adi}");
    let model = Cheyette::new(
        &curve,
        &t,
        [m.a, m.b],
        [m.sigma, m.eta],
        m.rho,
        [0.; 2],
        0.,
        1,
    )
    .unwrap();
    let mc = price(
        &model,
        Product::Bermudan {
            exercise: &[2],
            end: 6,
            strike: k,
            payer: true,
        },
        CONFIG,
    )
    .unwrap();
    assert_eq!(mc.lower, mc.upper);
    assert!((mc.lower - p).abs() < 5. * mc.lower_se);
    let berm = m
        .bermudan(&curve, &t, &[1, 2, 3, 4], k, true, Grid::default())
        .unwrap();
    let b = price(
        &model,
        Product::Bermudan {
            exercise: &[1, 2, 3, 4],
            end: 6,
            strike: k,
            payer: true,
        },
        CONFIG,
    )
    .unwrap();
    assert!(
        b.lower - 5. * b.lower_se < berm && berm < b.upper + 5. * b.upper_se,
        "{b:?} {berm}"
    );
}
#[test]
fn coterminal_recovery() {
    let (curve, m) = inputs();
    let dates = [1., 2., 3., 4., 5., 6., 7., 8.];
    let q: Vec<_> = (0..6)
        .map(|start| Quote {
            start,
            strike: 0.03,
            payer: true,
            premium: European::new(m, &curve, &dates[start..], 0.03, true)
                .unwrap()
                .price()
                .unwrap(),
            weight: 1.,
        })
        .collect();
    let fit = calibrate(
        &curve,
        &dates,
        &q,
        G2 {
            sigma: 0.015,
            eta: 0.007,
            ..m
        },
        [false, false, true, true, false],
        40,
        1e-10,
    )
    .unwrap();
    assert!(
        fit.converged
            && (fit.model.sigma - m.sigma).abs() < 1e-8
            && (fit.model.eta - m.eta).abs() < 1e-8,
        "{fit:?}"
    );
}
#[test]
fn deterministic_issuer_call_and_cms() {
    let (curve, _) = inputs();
    let dates = [0., 1., 2., 3., 4.];
    let m = Fmm::new(
        &curve,
        &dates,
        &vec![vec![0., 0.]; 4],
        Sabr {
            shift: 0.,
            beta: 1.,
            nu: 0.,
            leverage: vec![0., 0.],
        },
        1,
    )
    .unwrap();
    let config = Config {
        training: 32,
        outer: 32,
        inner: 2,
        seed: 76,
    };
    let note = price(
        &m,
        Product::CallableRange {
            calls: &[1, 2, 4],
            low: 0.,
            high: 0.1,
            coupon: 0.08,
        },
        config,
    )
    .unwrap();
    assert!(
        (note.lower - 1.08 * curve.df(1.)).abs() < 1e-13 && (note.upper - note.lower).abs() < 1e-13
    );
    let cms = price(
        &m,
        Product::CmsSpread {
            fixing: 1,
            first_end: 4,
            second_end: 2,
            strike: 0.,
        },
        config,
    )
    .unwrap();
    let r = (curve.df(1.) - curve.df(4.)) / (curve.df(2.) + curve.df(3.) + curve.df(4.));
    assert!((cms.lower - curve.df(1.) * (r - (curve.df(1.) / curve.df(2.) - 1.))).abs() < 1e-13);
}

#[test]
fn range_uses_realized_rfr_and_frozen_lmm_fixings() {
    let (curve, _) = inputs();
    let forward = 1. / curve.df(1.) - 1.;
    // Linear in-arrears decay gives integrated log variance sigma² / 3.
    let sigma = 0.3;
    let median = forward * (-sigma * sigma / 6.0_f64).exp();
    let m = Fmm::new(
        &curve,
        &[0., 1.],
        &[vec![sigma]],
        Sabr {
            shift: 0.,
            beta: 1.,
            nu: 0.,
            leverage: vec![0.],
        },
        1,
    )
    .unwrap();
    let payoff = || Product::CallableRange {
        calls: &[1],
        low: 0.,
        high: median,
        coupon: 0.1,
    };
    let rfr = price(&m, payoff(), CONFIG).unwrap();
    assert!((rfr.lower - 1.05 * curve.df(1.)).abs() < 5. * rfr.lower_se);
    let lmm = price(&m.fixing_in_advance(), payoff(), CONFIG).unwrap();
    assert!((lmm.lower - curve.df(1.)).abs() < 1e-14);
}
