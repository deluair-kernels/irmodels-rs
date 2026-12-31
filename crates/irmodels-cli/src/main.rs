use irmodels_core::{
    calibration::European,
    g2::{Grid, G2},
    history, Curve,
};
use std::{env, fs, process::ExitCode};

fn run() -> Result<(), String> {
    let args: Vec<_> = env::args().skip(1).collect();
    let (date, args) = if args.first().is_some_and(|a| a == "--date") && args.len() >= 2 {
        (Some(&args[1]), &args[2..])
    } else {
        (None, &args[..])
    };
    if args.len() != 10 {
        return Err("usage: irmodels [--date YYYY-MM-DD] CURVE_FILE A B SIGMA ETA RHO payer|receiver STRIKE DATES EXERCISE_INDICES|european (comma-separated lists, zero-based indices)".into());
    }
    let number = |s: &str| s.parse::<f64>().map_err(|_| format!("invalid number {s}"));
    let data = fs::read_to_string(&args[0]).map_err(|e| e.to_string())?;
    let curve = if let Some(date) = date {
        history::read(&data)?
            .into_iter()
            .find(|r| r.date == *date)
            .ok_or("curve date not found")?
            .curve()?
    } else {
        let mut nodes = Vec::new();
        for line in data.lines().filter(|s| !s.trim().is_empty()) {
            let mut cols = line.split_whitespace();
            let t = number(cols.next().ok_or("missing time")?)?;
            let df = number(cols.next().ok_or("missing discount")?)?;
            if cols.next().is_some() {
                return Err("expected two columns per line".into());
            }
            nodes.push((t, df));
        }
        Curve::new(&nodes)?
    };
    let m = G2 {
        a: number(&args[1])?,
        b: number(&args[2])?,
        sigma: number(&args[3])?,
        eta: number(&args[4])?,
        rho: number(&args[5])?,
    };
    let payer = match args[6].as_str() {
        "payer" => true,
        "receiver" => false,
        _ => return Err("expected payer or receiver".into()),
    };
    let strike = number(&args[7])?;
    let dates = args[8]
        .split(',')
        .map(number)
        .collect::<Result<Vec<_>, _>>()?;
    let price = if args[9] == "european" {
        European::new(m, &curve, &dates, strike, payer)?.price()?
    } else {
        let exercise = args[9]
            .split(',')
            .map(|s| s.parse::<usize>().map_err(|_| "invalid exercise index"))
            .collect::<Result<Vec<_>, _>>()?;
        m.bermudan(&curve, &dates, &exercise, strike, payer, Grid::default())?
    };
    println!("{price:.17}");
    Ok(())
}
fn main() -> ExitCode {
    match run() {
        Ok(()) => ExitCode::SUCCESS,
        Err(e) => {
            eprintln!("{e}");
            ExitCode::FAILURE
        }
    }
}
