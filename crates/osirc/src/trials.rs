//! Offline selection for workloads with application-owned inputs and ABIs.
use crate::tune_shapes::program::wins_round;
use std::io::{BufRead, Error, Read, Result};

fn invalid() -> Error {
    Error::other("expected aligned groups of 31..4096 positive finite timings per variant")
}

fn stats(group: &str, width: &mut Option<usize>) -> Result<(f64, f64)> {
    let mut times = Vec::new();
    for field in group.split_whitespace() {
        let t: f64 = field.parse().map_err(|_| invalid())?;
        if times.len() == 4096 || !t.is_finite() || t <= 0. {
            return Err(invalid());
        }
        times.push(t);
    }
    let n = times.len();
    if n < 31 || *width.get_or_insert(n) != n {
        return Err(invalid());
    }
    times.sort_unstable_by(f64::total_cmp);
    let lo = times[(n - 1) / 2];
    let median = lo + (times[n / 2] - lo) / 2.;
    Ok((median, times[(95 * n - 1) / 100]))
}

pub fn choose(mode: &str, mut input: impl BufRead) -> Result<usize> {
    // A program block is one independent screen and three validation
    // rounds on the same shape. Never rank with the validation samples.
    let block = match mode {
        "screen" => 1,
        "validate" => 3,
        "program" => 4,
        _ => return Err(Error::other("expected screen, validate or program")),
    };
    let mut eligible = Vec::new();
    let mut totals = Vec::new();
    let mut line = String::new();
    let mut width = None;
    let mut rows = 0;
    loop {
        line.clear();
        const LIMIT: u64 = 8 * 1024 * 1024;
        let bytes = input.by_ref().take(LIMIT + 1).read_line(&mut line)?;
        if bytes == 0 {
            break;
        }
        if bytes as u64 > LIMIT || rows == 12288 {
            return Err(invalid());
        }
        let count = line.split('|').count();
        if !(2..=64).contains(&count) || (mode == "validate" && count != 2) {
            return Err(invalid());
        }
        if rows == 0 {
            totals.resize(count, 0.);
            eligible.resize(count, true);
        }
        if count != totals.len() {
            return Err(invalid());
        }
        let mut baseline = None;
        for (i, group) in line.split('|').enumerate() {
            let pair = stats(group, &mut width)?;
            let screen = rows % block == 0 && mode != "validate";
            if screen || mode == "validate" {
                totals[i] += pair.0;
                if !totals[i].is_finite() {
                    return Err(invalid());
                }
            }
            if screen {
                continue;
            }
            if let Some(base) = baseline {
                eligible[i] &= wins_round(base, pair);
            } else {
                baseline = Some(pair);
            }
        }
        rows += 1;
    }
    if rows == 0 || rows % block != 0 {
        return Err(invalid());
    }
    if mode == "validate" {
        return Ok(usize::from(eligible[1]));
    }
    // Entry zero is the incumbent. Keep it on ties or if every challenger
    // regresses, including when a locally fast kernel loses after linking.
    Ok((0..totals.len())
        .filter(|&i| eligible[i])
        .min_by(|&i, &j| totals[i].total_cmp(&totals[j]))
        .unwrap())
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn cli_needs_measurements_instead_of_a_profile() {
        for mode in ["screen", "validate", "program"] {
            let args = ["tune-trials".to_string(), mode.to_string()];
            assert!(crate::cli::parse(&args).unwrap().is_some());
        }
        let args = ["tune-trials".to_string(), "unknown".to_string()];
        assert!(crate::cli::parse(&args).is_err());
    }
    fn row(a: &str, b: &str) -> String {
        format!(
            "{}|{}\n",
            format!("{a} ").repeat(31),
            format!("{b} ").repeat(31)
        )
    }
    #[test]
    fn sums_medians_and_preserves_base_on_ties() {
        assert_eq!(
            choose("screen", (row("5", "3") + &row("1", "3")).as_bytes()).unwrap(),
            0
        );
        assert_eq!(
            choose("screen", (row("5", "3") + &row("2", "3")).as_bytes()).unwrap(),
            1
        );
    }
    #[test]
    fn every_round_and_shape_must_pass() {
        let good = row("100", "95").repeat(3);
        assert_eq!(choose("validate", good.as_bytes()).unwrap(), 1);
        let tail = format!("{}|{}103 103\n", "100 ".repeat(31), "88 ".repeat(29));
        let bad = good + &row("100", "90").repeat(2) + &tail;
        assert_eq!(choose("validate", bad.as_bytes()).unwrap(), 0);
    }
    #[test]
    fn program_uses_the_best_validated_whole_call_or_keeps_the_incumbent() {
        let block = |last: &str| {
            let triple = |c: &str| {
                format!(
                    "{}|{}|{}\n",
                    "100 ".repeat(31),
                    "90 ".repeat(31),
                    c.repeat(31)
                )
            };
            triple("70 ") + &triple("85 ").repeat(2) + &triple(last)
        };
        let fast = block("90 ");
        assert_eq!(choose("program", fast.as_bytes()).unwrap(), 2);
        let unstable = fast + &block("96 ");
        assert_eq!(choose("program", unstable.as_bytes()).unwrap(), 1);
        let tail = format!("{}|{}103 103\n", "100 ".repeat(31), "88 ".repeat(29));
        let bad = row("100", "80").repeat(3) + &tail;
        assert_eq!(choose("program", bad.as_bytes()).unwrap(), 0);
        let tie = row("100", "100") + &row("100", "90").repeat(3);
        assert_eq!(choose("program", tie.as_bytes()).unwrap(), 0);
        assert!(choose("program", row("100", "90").repeat(3).as_bytes()).is_err());
    }
    #[test]
    fn rejects_incomplete_and_invalid_inputs() {
        for input in [
            "".into(),
            "1|2".into(),
            row("1", "2"),
            row("1", "NaN").repeat(3),
            row("0", "1").repeat(3),
            row("1", "2").repeat(3).replace('|', "1 |"),
            row("1", "2").repeat(3).replace('|', "|2|"),
        ] {
            assert!(choose("validate", input.as_bytes()).is_err());
        }
    }
}
