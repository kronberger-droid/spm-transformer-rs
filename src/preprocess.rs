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
pub fn flatten_line(line: &mut [f32]) {
    let n = line.len();
    if n < 2 {
        line.fill(0.0);
        return;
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
        return;
    }

    for i in 0..n {
        line[i] = (residual(i, line[i]) / std) as f32;
    }
}

/// Apply [`flatten_line`] to every row of row-major images of width `width`.
pub fn flatten_lines(pixels: &mut [f32], width: usize) {
    for line in pixels.chunks_exact_mut(width) {
        flatten_line(line);
    }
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
    fn rows_are_independent() {
        let mut img: Vec<f32> = (0..256).map(|i| (i as f32 * 0.37).sin() * (1.0 + (i / 128) as f32 * 50.0)).collect();
        flatten_lines(&mut img, 128);
        for row in img.chunks_exact(128) {
            let (_, std, _) = stats(row);
            assert!((std - 1.0).abs() < 1e-4);
        }
    }
}
