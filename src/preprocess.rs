//! Per-line preprocessing: flatten, then scale to unit variance.
//!
//! Gordon 2020 describes its preprocessing as "flattening and scaling
//! linescans to have mean of 0 and standard deviation of 1" without saying
//! how it flattens. Subtracting a least-squares line from every scan line is
//! our reading of that, not theirs.

/// Remove the least-squares line from `line`, then divide by what is left's
/// standard deviation.
///
/// The data is stored in raw units of about 1e-9, so there is no additive
/// epsilon: any constant small enough to be harmless for one image is large
/// enough to swamp another. A line with no variation after detrending
/// becomes all zeros.
///
/// Returns the standard deviation that was divided out, in the units of the
/// input, or 0 for a line without signal. Unit-variance scaling discards the
/// corrugation height; the return value is how a model can get it back.
pub fn flatten_line(line: &mut [f32]) -> f64 {
    let n = line.len();
    if n < 2 {
        line.fill(0.0);
        return 0.0;
    }

    // Centred abscissa, so slope and offset decouple.
    let mid = (n as f64 - 1.0) / 2.0;
    let mean = line.iter().map(|&v| v as f64).sum::<f64>() / n as f64;
    let (mut sxy, mut sxx) = (0.0, 0.0);
    for (i, &v) in line.iter().enumerate() {
        let x = i as f64 - mid;
        sxy += x * (v as f64 - mean);
        sxx += x * x;
    }
    let slope = sxy / sxx;

    let residual = |i: usize, v: f32| v as f64 - mean - slope * (i as f64 - mid);
    let var = line
        .iter()
        .enumerate()
        .map(|(i, &v)| residual(i, v).powi(2))
        .sum::<f64>()
        / n as f64;
    let std = var.sqrt();

    // Residuals of a perfectly straight line are rounding noise many orders
    // below the line's own scale; treat that as "no signal".
    let scale = line.iter().fold(0.0f64, |m, &v| m.max((v as f64 - mean).abs()));
    if std <= scale * 1e-6 || std == 0.0 {
        line.fill(0.0);
        return 0.0;
    }

    for i in 0..n {
        line[i] = (residual(i, line[i]) / std) as f32;
    }
    std
}

/// Apply [`flatten_line`] to every row of row-major images of width `width`.
/// Returns one standard deviation per line.
pub fn flatten_lines(pixels: &mut [f32], width: usize) -> Vec<f64> {
    pixels.chunks_exact_mut(width).map(flatten_line).collect()
}

/// Turn per-line standard deviations into a model input: natural logarithm,
/// shifted and scaled by `mean` and `std` of the log values. Lines without
/// signal get the smallest value seen among the others.
pub fn log_amplitudes(stds: &[f64], mean: f64, std: f64) -> Vec<f32> {
    let floor = stds.iter().copied().filter(|&s| s > 0.0).fold(f64::INFINITY, f64::min);
    let floor = if floor.is_finite() { floor } else { 1.0 };
    stds.iter()
        .map(|&s| ((s.max(floor).ln() - mean) / std) as f32)
        .collect()
}

/// Mean and standard deviation of the log of the non-zero entries.
pub fn log_stats(stds: &[f64]) -> (f64, f64) {
    let logs: Vec<f64> = stds.iter().filter(|&&s| s > 0.0).map(|s| s.ln()).collect();
    if logs.is_empty() {
        return (0.0, 1.0);
    }
    let mean = logs.iter().sum::<f64>() / logs.len() as f64;
    let var = logs.iter().map(|l| (l - mean).powi(2)).sum::<f64>() / logs.len() as f64;
    (mean, if var > 0.0 { var.sqrt() } else { 1.0 })
}

#[cfg(test)]
mod tests {
    use super::*;

    fn stats(line: &[f32]) -> (f64, f64, f64) {
        let n = line.len() as f64;
        let mid = (n - 1.0) / 2.0;
        let mean = line.iter().map(|&v| v as f64).sum::<f64>() / n;
        let std = (line.iter().map(|&v| (v as f64 - mean).powi(2)).sum::<f64>() / n).sqrt();
        let slope = line
            .iter()
            .enumerate()
            .map(|(i, &v)| (i as f64 - mid) * v as f64)
            .sum::<f64>();
        (mean, std, slope)
    }

    #[test]
    fn ramp_plus_sine_loses_the_ramp() {
        // Raw-unit scale, as in the dataset: a 3e-9 ramp under a 1e-10 ripple.
        let mut line: Vec<f32> = (0..128)
            .map(|i| 5e-7 + 3e-9 * i as f32 / 127.0 + 1e-10 * (i as f32 * 0.7).sin())
            .collect();
        flatten_line(&mut line);
        let (mean, std, slope) = stats(&line);
        assert!(mean.abs() < 1e-4, "mean {mean}");
        assert!((std - 1.0).abs() < 1e-4, "std {std}");
        assert!(slope.abs() < 1e-2, "slope {slope}");
    }

    #[test]
    fn scale_does_not_matter() {
        let base: Vec<f32> = (0..128).map(|i| (i as f32 * 0.3).sin() + 0.01 * i as f32).collect();
        let mut a = base.clone();
        let mut b: Vec<f32> = base.iter().map(|v| v * 1e-9).collect();
        flatten_line(&mut a);
        flatten_line(&mut b);
        for (x, y) in a.iter().zip(&b) {
            assert!((x - y).abs() < 1e-3, "{x} vs {y}");
        }
    }

    #[test]
    fn constant_and_straight_lines_become_zero() {
        let mut flat = vec![4.2e-7f32; 128];
        flatten_line(&mut flat);
        assert!(flat.iter().all(|&v| v == 0.0));

        let mut ramp: Vec<f32> = (0..128).map(|i| 1e-9 * i as f32).collect();
        flatten_line(&mut ramp);
        assert!(ramp.iter().all(|v| v.is_finite()));
        assert!(ramp.iter().all(|&v| v == 0.0), "a pure ramp carries no signal");
    }

    #[test]
    fn returned_std_is_the_scale_that_was_removed() {
        let base: Vec<f32> = (0..128).map(|i| (i as f32 * 0.3).sin()).collect();
        let mut a = base.clone();
        let mut b: Vec<f32> = base.iter().map(|v| v * 10.0).collect();
        let (sa, sb) = (flatten_line(&mut a), flatten_line(&mut b));
        assert!((sb / sa - 10.0).abs() < 1e-3, "{sa} {sb}");
        assert_eq!(flatten_line(&mut vec![1.0f32; 128]), 0.0);
    }

    #[test]
    fn log_amplitudes_are_standardised_and_finite() {
        let stds = [1e-9, 1e-10, 0.0, 1e-8];
        let (mean, std) = log_stats(&stds);
        let out = log_amplitudes(&stds, mean, std);
        assert!(out.iter().all(|v| v.is_finite()));
        // The flat line is floored to the smallest real amplitude.
        assert_eq!(out[2], out[1]);
        let m: f32 = [out[0], out[1], out[3]].iter().sum::<f32>() / 3.0;
        assert!(m.abs() < 1e-5);
    }

    #[test]
    fn rows_are_independent() {
        let mut img: Vec<f32> = (0..256).map(|i| (i as f32 * 0.37).sin() * (1.0 + (i / 128) as f32 * 50.0)).collect();
        flatten_lines(&mut img, 128);
        for row in img.chunks_exact(128) {
            let (_, std, _) = stats(row);
            assert!((std - 1.0).abs() < 1e-4);
        }
    }
}
