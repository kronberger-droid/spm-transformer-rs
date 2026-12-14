//! Export the real tip changes of the file for labelling by hand.
//!
//! The file marks a tip change per image only: the share of labellers who
//! ticked it, with no line where it happens. `tools/label-tip-changes.html`
//! takes the JSON written here and records the line of every change, the state
//! of each segment between them, and a few flags.
//!
//! Only validation and test chunks are exported, so the copies next to a
//! labelled scene in the file are not in training (a few more distant ones can
//! be, see `docs/RESEARCH.md` 3.9), and of each run of augmented copies only
//! one is kept: crops, pans and zooms move the line of the change, so a label on
//! one copy would not carry over to the others.

use std::{fs::File, io::BufWriter, path::Path};

use anyhow::{bail, Context, Result};
use ndarray::{Array2, Array3};
use ndarray_npy::NpzReader;
use serde::Serialize;

use crate::{
    data::SIDE,
    preprocess::flatten_lines,
    split::{assign_chunks, Split},
};

const PIXELS: usize = SIDE * SIDE;
/// Index of the tip-change category in the file's scores.
const TIP_CHANGE: usize = 4;
/// Correlation above which two images count as copies of one scene; the
/// threshold of the near-duplicate count in `docs/RESEARCH.md` 3.2.
const SAME_SCENE: f64 = 0.9;

#[derive(Serialize)]
struct Export {
    /// What the page needs to know to write a label file that can be matched
    /// back to the file: the split that chose the images.
    data_path: String,
    split_chunk: usize,
    split_seed: u64,
    train_ratio: f32,
    val_ratio: f32,
    side: usize,
    /// Category names of `scores`, in file order.
    categories: [&'static str; 6],
    images: Vec<Image>,
}

#[derive(Serialize)]
struct Image {
    /// Index in the unfiltered file.
    position: usize,
    split: &'static str,
    scores: Vec<f32>,
    /// Plane-levelled heights, 8 bit, row-major, base64. Shows the height
    /// jump of a change.
    raw: String,
    /// Every line levelled and scaled on its own, as the model sees it.
    lines: String,
    /// Log of each line's height scale, which the line view divides out.
    log_scale: Vec<f32>,
}

pub struct ExportConfig<'a> {
    pub data_path: &'a str,
    pub chunk: usize,
    pub train_ratio: f32,
    pub val_ratio: f32,
    pub seed: u64,
}

pub fn export(config: &ExportConfig, out: &Path) -> Result<()> {
    let file = File::open(config.data_path).with_context(|| format!("failed to open {}", config.data_path))?;
    let mut npz = NpzReader::new(file)?;
    let images: Array3<f32> = npz.by_name("images").context("reading `images`")?;
    let scores: Array2<f32> = npz.by_name("scores").context("reading `scores`")?;
    let (total, h, w) = images.dim();
    if h != SIDE || w != SIDE {
        bail!("expected {SIDE}x{SIDE} images, got {h}x{w}");
    }
    let images = images.as_standard_layout();
    let raw = images.as_slice().context("images are not contiguous")?;
    let assignment = assign_chunks(total, config.chunk, config.train_ratio, config.val_ratio, config.seed);

    let candidates: Vec<usize> = (0..total)
        .filter(|&p| assignment[p] != Split::Train && scores[[p, TIP_CHANGE]] > 0.0)
        .collect();
    let kept = distinct_scenes(&candidates, |p| &raw[p * PIXELS..(p + 1) * PIXELS], config.chunk);

    let exported: Vec<Image> = kept
        .iter()
        .map(|&p| {
            let pixels = &raw[p * PIXELS..(p + 1) * PIXELS];
            let mut lines = pixels.to_vec();
            let stds = flatten_lines(&mut lines, SIDE);
            Image {
                position: p,
                split: if assignment[p] == Split::Valid { "valid" } else { "test" },
                scores: scores.row(p).to_vec(),
                raw: base64(&to_u8(&level_plane(pixels))),
                lines: base64(&to_u8(&lines)),
                log_scale: stds.iter().map(|&s| s.max(1e-12).ln() as f32).collect(),
            }
        })
        .collect();

    println!(
        "{} images with a tip-change score outside training, {} distinct scenes exported to {}",
        candidates.len(),
        exported.len(),
        out.display()
    );
    let export = Export {
        data_path: config.data_path.to_string(),
        split_chunk: config.chunk,
        split_seed: config.seed,
        train_ratio: config.train_ratio,
        val_ratio: config.val_ratio,
        side: SIDE,
        categories: ["asymmetries", "atoms", "dimers", "rows", "tip change", "bad/blurry"],
        images: exported,
    };
    serde_json::to_writer(BufWriter::new(File::create(out)?), &export)?;
    Ok(())
}

/// The positions of `candidates` that are not a copy of a scene kept
/// before them. Copies sit within one chunk of each other in the file and
/// may be mirrored along either axis.
fn distinct_scenes<'a>(candidates: &[usize], image: impl Fn(usize) -> &'a [f32], chunk: usize) -> Vec<usize> {
    let mut kept: Vec<usize> = Vec::new();
    for &p in candidates {
        let copy = kept
            .iter()
            .rev()
            .take_while(|&&k| p - k <= chunk)
            .any(|&k| same_scene(image(p), image(k)));
        if !copy {
            kept.push(p);
        }
    }
    kept
}

fn same_scene(a: &[f32], b: &[f32]) -> bool {
    let flipped = |rows: bool| -> Vec<f32> {
        (0..PIXELS)
            .map(|i| {
                let (r, c) = (i / SIDE, i % SIDE);
                if rows { b[(SIDE - 1 - r) * SIDE + c] } else { b[r * SIDE + SIDE - 1 - c] }
            })
            .collect()
    };
    correlation(a, b) > SAME_SCENE
        || correlation(a, &flipped(false)) > SAME_SCENE
        || correlation(a, &flipped(true)) > SAME_SCENE
}

fn correlation(a: &[f32], b: &[f32]) -> f64 {
    let n = a.len() as f64;
    let (ma, mb) = (a.iter().map(|&v| v as f64).sum::<f64>() / n, b.iter().map(|&v| v as f64).sum::<f64>() / n);
    let (mut ab, mut aa, mut bb) = (0.0, 0.0, 0.0);
    for (&x, &y) in a.iter().zip(b) {
        let (x, y) = (x as f64 - ma, y as f64 - mb);
        ab += x * y;
        aa += x * x;
        bb += y * y;
    }
    if aa == 0.0 || bb == 0.0 {
        return 0.0;
    }
    ab / (aa * bb).sqrt()
}

/// Heights minus their least-squares plane. On a full regular grid the
/// two slopes are independent, so each is a plain covariance ratio.
fn level_plane(pixels: &[f32]) -> Vec<f32> {
    let n = PIXELS as f64;
    let mean = pixels.iter().map(|&v| v as f64).sum::<f64>() / n;
    let centre = (SIDE as f64 - 1.0) / 2.0;
    let var = (0..SIDE).map(|i| (i as f64 - centre).powi(2)).sum::<f64>() * SIDE as f64;
    let (mut cx, mut cy) = (0.0, 0.0);
    for (i, &v) in pixels.iter().enumerate() {
        let (y, x) = ((i / SIDE) as f64 - centre, (i % SIDE) as f64 - centre);
        cx += x * (v as f64 - mean);
        cy += y * (v as f64 - mean);
    }
    let (sx, sy) = (cx / var, cy / var);
    pixels
        .iter()
        .enumerate()
        .map(|(i, &v)| {
            let (y, x) = ((i / SIDE) as f64 - centre, (i % SIDE) as f64 - centre);
            (v as f64 - mean - sx * x - sy * y) as f32
        })
        .collect()
}

/// 0 to 255 between the 1st and 99th percentile, so one spike does not
/// flatten the contrast of the rest.
fn to_u8(values: &[f32]) -> Vec<u8> {
    let mut sorted: Vec<f32> = values.iter().copied().filter(|v| v.is_finite()).collect();
    if sorted.is_empty() {
        return vec![0; values.len()];
    }
    sorted.sort_by(|a, b| a.total_cmp(b));
    let at = |q: f64| sorted[((sorted.len() - 1) as f64 * q).round() as usize];
    let (lo, hi) = (at(0.01), at(0.99));
    let span = if hi > lo { hi - lo } else { 1.0 };
    values.iter().map(|&v| (((v - lo) / span).clamp(0.0, 1.0) * 255.0).round() as u8).collect()
}

fn base64(bytes: &[u8]) -> String {
    const TABLE: &[u8; 64] = b"ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/";
    let mut out = String::with_capacity(bytes.len().div_ceil(3) * 4);
    for group in bytes.chunks(3) {
        let b = [group[0], *group.get(1).unwrap_or(&0), *group.get(2).unwrap_or(&0)];
        let n = (b[0] as u32) << 16 | (b[1] as u32) << 8 | b[2] as u32;
        for k in 0..4 {
            if k <= group.len() {
                out.push(TABLE[(n >> (18 - 6 * k) & 63) as usize] as char);
            } else {
                out.push('=');
            }
        }
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn base64_matches_the_rfc_examples() {
        assert_eq!(base64(b""), "");
        assert_eq!(base64(b"f"), "Zg==");
        assert_eq!(base64(b"fo"), "Zm8=");
        assert_eq!(base64(b"foo"), "Zm9v");
        assert_eq!(base64(b"foobar"), "Zm9vYmFy");
    }

    fn scene(seed: u32) -> Vec<f32> {
        (0..PIXELS).map(|i| ((i as u32).wrapping_mul(2654435761).wrapping_add(seed * 97) % 1000) as f32).collect()
    }

    #[test]
    fn copies_and_mirrored_copies_are_dropped_other_scenes_kept() {
        let a = scene(1);
        let mirrored: Vec<f32> = (0..PIXELS).map(|i| a[(i / SIDE) * SIDE + SIDE - 1 - i % SIDE]).collect();
        let upside_down: Vec<f32> = (0..PIXELS).map(|i| a[(SIDE - 1 - i / SIDE) * SIDE + i % SIDE]).collect();
        let b = scene(2);
        let images = [a.clone(), a.clone(), mirrored, upside_down, b, a];
        // The last copy of `a` is further than one chunk from the first.
        let positions = [0, 1, 2, 3, 4, 40];
        let kept = distinct_scenes(&positions, |p| &images[positions.iter().position(|&q| q == p).unwrap()], 8);
        assert_eq!(kept, vec![0, 4, 40]);
    }

    /// A scan whose lattice and height change at line `cut`.
    fn changed_scan(cut: usize, seed: u32) -> Vec<f32> {
        (0..PIXELS)
            .map(|i| {
                let (r, c) = ((i / SIDE) as f32, (i % SIDE) as f32);
                let noise = ((i as u32).wrapping_mul(2654435761).wrapping_add(seed) % 100) as f32 / 400.0;
                if (i / SIDE) < cut {
                    (c / 2.0).sin() * (r / 2.0).sin() + noise
                } else {
                    2.0 + (c / 5.0).sin() + noise
                }
            })
            .collect()
    }

    #[test]
    fn export_writes_one_image_per_scene_outside_training() {
        use ndarray_npy::NpzWriter;

        let dir = std::env::temp_dir().join(format!("tipchange-test-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let (npz, out) = (dir.join("data.npz"), dir.join("export.json"));

        // Positions 0 and 1 are one scene, 2 a second, 3 has no tip change.
        let scans = [changed_scan(40, 1), changed_scan(40, 1), changed_scan(90, 7), changed_scan(64, 3)];
        let images = Array3::from_shape_vec((4, SIDE, SIDE), scans.concat()).unwrap();
        let mut scores = Array2::<f32>::zeros((4, 6));
        for p in 0..3 {
            scores[[p, TIP_CHANGE]] = 1.0;
        }
        scores[[3, 3]] = 1.0;
        let mut writer = NpzWriter::new(File::create(&npz).unwrap());
        writer.add_array("images", &images).unwrap();
        writer.add_array("scores", &scores).unwrap();
        writer.finish().unwrap();

        // No training chunks at all, so every image is a candidate.
        let config = ExportConfig { data_path: npz.to_str().unwrap(), chunk: 4, train_ratio: 0.0, val_ratio: 0.5, seed: 1 };
        export(&config, &out).unwrap();

        let json: serde_json::Value = serde_json::from_reader(File::open(&out).unwrap()).unwrap();
        let positions: Vec<u64> = json["images"].as_array().unwrap().iter().map(|i| i["position"].as_u64().unwrap()).collect();
        assert_eq!(positions, vec![0, 2]);
        let first = &json["images"][0];
        assert_eq!(first["raw"].as_str().unwrap().len(), PIXELS.div_ceil(3) * 4);
        assert_eq!(first["log_scale"].as_array().unwrap().len(), SIDE);
        std::fs::remove_dir_all(&dir).unwrap();
    }

    #[test]
    fn a_plane_is_levelled_to_zero() {
        let plane: Vec<f32> = (0..PIXELS).map(|i| 3.0 + 0.5 * (i % SIDE) as f32 - 0.25 * (i / SIDE) as f32).collect();
        assert!(level_plane(&plane).iter().all(|v| v.abs() < 1e-3));
    }

    #[test]
    fn the_scale_clips_at_the_percentiles() {
        let mut values: Vec<f32> = (0..1000).map(|i| i as f32).collect();
        values[0] = -1e9;
        let scaled = to_u8(&values);
        assert_eq!(scaled[0], 0);
        assert_eq!(scaled[999], 255);
        assert!(scaled[500] > 100 && scaled[500] < 155);
    }
}
