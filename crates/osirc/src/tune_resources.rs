//! Measurements for isolated, verified CPU candidates.
use crate::tune::arch_flags;
use osir_core::ResourceObjective;
use std::io::{Error, Result};
use std::path::Path;
use std::process::Command;

pub fn label(kind: ResourceObjective) -> &'static str {
    match kind {
        ResourceObjective::BinarySize => "binary_size (object bytes)",
        ResourceObjective::PeakMemory => "peak_memory (process RSS bytes)",
        ResourceObjective::Energy => "energy (microjoules/sequence)",
    }
}

/// Keep file and symbol names identical across compilations. The timed
/// competition links renamed versions with additional reset helpers.
pub fn object_size(dir: &Path, ir: &str) -> Result<f64> {
    std::fs::write(dir.join("isolated.ll"), ir)?;
    let status = Command::new("clang")
        .current_dir(dir)
        .args(["-O3", "-fPIC", "-Wno-override-module", "-Wno-pass-failed"])
        .args(arch_flags())
        .args(["-c", "isolated.ll", "-o", "isolated.o"])
        .status()?;
    if !status.success() {
        return Err(Error::other("cannot measure object size"));
    }
    Ok(std::fs::metadata(dir.join("isolated.o"))?.len() as f64)
}

fn sample(dir: &Path, elements: u32, route: usize, energy: bool) -> Result<f64> {
    let output = Command::new(dir.join("bench"))
        .arg("1")
        .arg(elements.to_string())
        .arg(if energy { "energy" } else { "rss" })
        .arg(route.to_string())
        .output()?;
    if output.status.success()
        && let Ok(value) = String::from_utf8_lossy(&output.stdout)
            .trim()
            .parse::<f64>()
        && value.is_finite()
        && value > 0.
    {
        return Ok(value);
    }
    Err(Error::other(if energy {
        "energy counter unavailable, stopped or wrapped"
    } else {
        "peak RSS unavailable"
    }))
}

pub type Samples = [f64; 3];

pub fn collect(
    dir: &Path,
    elements: u32,
    kind: ResourceObjective,
    ids: &[usize],
    sizes: &[f64],
) -> Result<Vec<Samples>> {
    if kind == ResourceObjective::BinarySize {
        return Ok(sizes.iter().map(|&size| [size; 3]).collect());
    }
    let mut measurements = vec![[0.; 3]; ids.len()];
    for round in [0, 1, 2] {
        for j in 0..ids.len() {
            let route = if round == 1 {
                ids.len() - j - 1
            } else {
                (j + round) % ids.len()
            };
            measurements[route][round] =
                sample(dir, elements, route, kind == ResourceObjective::Energy)?;
        }
    }
    Ok(measurements)
}

pub fn median(mut samples: Samples) -> f64 {
    samples.sort_by(f64::total_cmp);
    samples[1]
}

pub fn improves(samples: &[Samples], candidate: usize, baseline: usize) -> bool {
    samples[candidate]
        .iter()
        .zip(samples[baseline])
        .all(|(a, b)| *a <= b * 0.95)
}

#[test]
fn one_unstable_resource_round_keeps_the_baseline() {
    let scores = [[100.; 3], [95., 90., 95.], [80., 96., 70.]];
    assert!(improves(&scores, 1, 0));
    assert!(!improves(&scores, 2, 0));
    assert_eq!(median(scores[2]), 80.);
}
