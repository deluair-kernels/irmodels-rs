//! Federal Reserve SVENY curves. Preserve missing observations as absent curves.
use crate::{Curve, Result};
use serde_json::Value;

pub struct Observation {
    pub date: String,
    pub discounts: Option<[f64; 10]>,
}

impl Observation {
    pub fn curve(&self) -> Result<Curve> {
        let df = self.discounts.ok_or("incomplete curve on requested date")?;
        let mut nodes = [(0., 1.); 11];
        for (j, d) in df.into_iter().enumerate() {
            nodes[j + 1] = ((j + 1) as f64, d);
        }
        Curve::new(&nodes)
    }
}

fn yield_pct(s: &str) -> Result<Option<f64>> {
    let s = s.trim();
    if s.is_empty() || s.eq_ignore_ascii_case("na") || s.eq_ignore_ascii_case("nan") || s == "." {
        return Ok(None);
    }
    s.parse().map(Some).map_err(|_| "invalid SVENY yield")
}

fn observation(
    date: &str,
    yields: impl Iterator<Item = Result<Option<f64>>>,
) -> Result<Observation> {
    let date = date.trim();
    if date.len() != 10
        || !date.bytes().enumerate().all(|(i, c)| {
            if i == 4 || i == 7 {
                c == b'-'
            } else {
                c.is_ascii_digit()
            }
        })
    {
        return Err("expected YYYY-MM-DD date");
    }
    let y: u32 = date[..4].parse().unwrap();
    let m: usize = date[5..7].parse().unwrap();
    let d: u32 = date[8..].parse().unwrap();
    let leap = y.is_multiple_of(4) && (!y.is_multiple_of(100) || y.is_multiple_of(400));
    let days = [
        0,
        31,
        28 + u32::from(leap),
        31,
        30,
        31,
        30,
        31,
        31,
        30,
        31,
        30,
        31,
    ];
    if y == 0 || m > 12 || d == 0 || d > days[m] {
        return Err("invalid calendar date");
    }
    let mut df = [0.; 10];
    let mut complete = true;
    for (j, rate) in yields.enumerate() {
        if let Some(r) = rate? {
            df[j] = (-r * (j + 1) as f64 / 100.).exp();
            if !(df[j] > 0. && df[j].is_finite()) {
                return Err("invalid SVENY discount");
            }
        } else {
            complete = false;
        }
    }
    Ok(Observation {
        date: date.to_owned(),
        discounts: complete.then_some(df),
    })
}

/// CSV with named columns or a JSON array of objects with the same keys.
pub fn read(input: &str) -> Result<Vec<Observation>> {
    let text = input.trim_start_matches('\u{feff}').trim();
    let keys: [String; 10] = std::array::from_fn(|j| format!("SVENY{:02}", j + 1));
    let mut out = Vec::new();
    if text.starts_with('[') {
        let rows: Vec<Value> = serde_json::from_str(text).map_err(|_| "invalid curve JSON")?;
        for row in rows {
            let date = row["Date"].as_str().ok_or("missing Date")?;
            out.push(observation(
                date,
                keys.iter().map(|k| match row.get(k) {
                    Some(Value::String(s)) => yield_pct(s),
                    Some(Value::Null) => Ok(None),
                    Some(Value::Number(v)) => v.as_f64().map(Some).ok_or("invalid yield"),
                    _ => Err("missing or invalid SVENY field"),
                }),
            )?);
        }
    } else {
        let mut csv = csv::ReaderBuilder::new()
            .trim(csv::Trim::All)
            .from_reader(text.as_bytes());
        let headers = csv.headers().map_err(|_| "invalid CSV header")?;
        let column = |key: &str| {
            let mut indices = headers.iter().enumerate().filter(|(_, s)| *s == key);
            let i = indices.next().ok_or("missing curve column")?.0;
            if indices.next().is_some() {
                return Err("duplicate curve column");
            }
            Ok(i)
        };
        let date = column("Date")?;
        let fields = keys.iter().map(|k| column(k)).collect::<Result<Vec<_>>>()?;
        let mut row = csv::StringRecord::new();
        while csv
            .read_record(&mut row)
            .map_err(|_| "invalid curve record")?
        {
            out.push(observation(
                &row[date],
                fields.iter().map(|&i| yield_pct(&row[i])),
            )?);
        }
    }
    out.sort_unstable_by(|a, b| a.date.cmp(&b.date));
    if out.is_empty() || out.windows(2).any(|p| p[0].date == p[1].date) {
        return Err("empty history or duplicate curve date");
    }
    Ok(out)
}
