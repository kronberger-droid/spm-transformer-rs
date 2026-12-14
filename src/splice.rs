//! Synthetic tip changes: the top of one scan on the bottom of another.
//!
//! The dataset has one label per image, so a model trained on whole scans has
//! never seen the tip change inside one. Splicing two scans at a known line
//! gives an exact label for every line and lets us measure how many lines a
//! causal model needs to follow the change.
//!
//! A splice changes the imaged area as well as the tip. The control is a
//! splice of two scans of the same class: whatever the predictions do there
//! is a reaction to the new scene, not to a new tip state.

use rand::{rngs::StdRng, Rng};
use serde::Serialize;

use crate::data::{Samples, SIDE};

/// Lines at which a scan may be cut. A handful of values keeps batches
/// uniform and leaves at least 32 lines on either side.
pub const CUTS: [usize; 5] = [32, 48, 64, 80, 96];
/// Numbers of lines seen after the cut at which predictions are scored.
pub const AFTER: [usize; 6] = [1, 2, 4, 8, 16, 32];
/// Numbers of lines before the cut at which predictions are scored.
pub const BEFORE: [usize; 3] = [16, 4, 1];
/// A switch counts once the new class is predicted on this many lines in a row.
const HOLD: usize = 3;

/// Lines `0..cut` come from scan `top`, lines `cut..` from scan `bottom`.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Pair {
    pub top: usize,
    pub bottom: usize,
    pub cut: usize,
}

/// One pair per scan, with a partner of the same class (`same_class`) or of
/// a different one. Partners come from another chunk of the file, so they
/// are not near-duplicate neighbours of the scan they are spliced onto.
pub fn pairs(samples: &Samples, chunk: usize, same_class: bool, rng: &mut StdRng) -> Vec<Pair> {
    let n = samples.len();
    (0..n)
        .filter_map(|top| {
            (0..1000).find_map(|_| {
                let bottom = rng.random_range(0..n);
                let class_matches = (samples.targets[bottom] == samples.targets[top]) == same_class;
                let other_chunk = samples.positions[bottom] / chunk != samples.positions[top] / chunk;
                (class_matches && other_chunk).then(|| Pair {
                    top,
                    bottom,
                    cut: CUTS[rng.random_range(0..CUTS.len())],
                })
            })
        })
        .collect()
}

/// Pixels `[SIDE * SIDE]` and amplitudes `[SIDE]` of a spliced scan.
pub fn assemble(samples: &Samples, pair: &Pair) -> (Vec<f32>, Vec<f32>) {
    let mut pixels = samples.image(pair.top)[..pair.cut * SIDE].to_vec();
    pixels.extend_from_slice(&samples.image(pair.bottom)[pair.cut * SIDE..]);
    let mut amplitudes = samples.amplitude(pair.top)[..pair.cut].to_vec();
    amplitudes.extend_from_slice(&samples.amplitude(pair.bottom)[pair.cut..]);
    (pixels, amplitudes)
}

/// The first `lines` lines of the bottom scan after the cut, on their own:
/// what the model would see if its history were reset at the change.
pub fn fresh_start(samples: &Samples, pair: &Pair, lines: usize) -> (Vec<f32>, Vec<f32>) {
    let range = pair.cut..pair.cut + lines;
    (
        samples.image(pair.bottom)[range.start * SIDE..range.end * SIDE].to_vec(),
        samples.amplitude(pair.bottom)[range].to_vec(),
    )
}

/// Mean over classes of the share of `hits` among the items of each class.
fn balanced(hits: &[bool], classes: &[usize], num_classes: usize) -> f64 {
    let mut per_class = vec![(0usize, 0usize); num_classes];
    for (&hit, &class) in hits.iter().zip(classes) {
        per_class[class].1 += 1;
        per_class[class].0 += hit as usize;
    }
    let rates: Vec<f64> = per_class
        .iter()
        .filter(|(_, total)| *total > 0)
        .map(|(hit, total)| *hit as f64 / *total as f64)
        .collect();
    rates.iter().sum::<f64>() / rates.len() as f64
}

#[derive(Debug, Serialize)]
pub struct AfterCut {
    /// Lines of the bottom scan seen so far.
    pub lines: usize,
    /// Balanced share predicting the class of the bottom scan.
    pub new_class: f64,
    /// Plain share still predicting the class of the top scan.
    pub old_class: f64,
    /// Balanced accuracy on the same lines without the top scan in front.
    pub fresh_start: f64,
}

#[derive(Debug, Serialize)]
pub struct BeforeCut {
    /// Lines before the cut; 1 is the last line of the top scan.
    pub lines: usize,
    /// Balanced share predicting the class of the top scan.
    pub accuracy: f64,
}

#[derive(Debug, Serialize)]
pub struct Report {
    pub pairs: usize,
    pub before: Vec<BeforeCut>,
    pub after: Vec<AfterCut>,
    /// Share of pairs with different classes whose last line before the cut
    /// predicts the top class. Only these can show a switch: a scan already
    /// mistaken for the bottom class "switches" at once without having
    /// noticed anything. 0 when the classes are the same.
    pub right_before: f64,
    /// Among those: lines until the class of the bottom scan is predicted
    /// `HOLD` lines in a row, where that happens within 32 lines.
    pub median_delay: Option<f64>,
    /// Among those: share where it does not happen within 32 lines.
    pub not_switched: f64,
    /// Share of pairs whose prediction 8 lines after the cut differs from
    /// the one on the last line before it.
    pub prediction_changed: f64,
}

/// `predictions[i]` holds the predicted class after every line of spliced
/// scan `i`; `fresh[i]` the same for its fresh-start counterpart.
pub fn report(
    pairs: &[Pair],
    targets: &[usize],
    predictions: &[Vec<usize>],
    fresh: &[Vec<usize>],
    num_classes: usize,
) -> Report {
    let top: Vec<usize> = pairs.iter().map(|p| targets[p.top]).collect();
    let bottom: Vec<usize> = pairs.iter().map(|p| targets[p.bottom]).collect();
    let at = |i: usize, line: usize| predictions[i][line];

    let before = BEFORE
        .iter()
        .map(|&lines| {
            let hits: Vec<bool> = pairs.iter().enumerate().map(|(i, p)| at(i, p.cut - lines) == top[i]).collect();
            BeforeCut { lines, accuracy: balanced(&hits, &top, num_classes) }
        })
        .collect();

    let after = AFTER
        .iter()
        .map(|&lines| {
            let line = |p: &Pair| p.cut + lines - 1;
            let new: Vec<bool> = pairs.iter().enumerate().map(|(i, p)| at(i, line(p)) == bottom[i]).collect();
            let old = pairs.iter().enumerate().filter(|(i, p)| at(*i, line(p)) == top[*i]).count();
            let reset: Vec<bool> = (0..pairs.len()).map(|i| fresh[i][lines - 1] == bottom[i]).collect();
            AfterCut {
                lines,
                new_class: balanced(&new, &bottom, num_classes),
                old_class: old as f64 / pairs.len() as f64,
                fresh_start: balanced(&reset, &bottom, num_classes),
            }
        })
        .collect();

    let eligible: Vec<(usize, &Pair)> = pairs
        .iter()
        .enumerate()
        .filter(|(i, p)| top[*i] != bottom[*i] && at(*i, p.cut - 1) == top[*i])
        .collect();
    let mut delays: Vec<usize> = eligible
        .iter()
        .filter_map(|&(i, p)| {
            (1..=32).find(|&k| {
                let first = p.cut + k - 1;
                (first..(first + HOLD).min(SIDE)).all(|line| at(i, line) == bottom[i])
            })
        })
        .collect();
    delays.sort_unstable();
    let median_delay = (!delays.is_empty()).then(|| {
        let mid = delays.len() / 2;
        if delays.len() % 2 == 1 { delays[mid] as f64 } else { (delays[mid - 1] + delays[mid]) as f64 / 2.0 }
    });

    let changed = pairs.iter().enumerate().filter(|(i, p)| at(*i, p.cut + 7) != at(*i, p.cut - 1)).count();

    Report {
        pairs: pairs.len(),
        before,
        after,
        right_before: eligible.len() as f64 / pairs.len() as f64,
        median_delay,
        not_switched: if eligible.is_empty() { 0.0 } else { 1.0 - delays.len() as f64 / eligible.len() as f64 },
        prediction_changed: changed as f64 / pairs.len() as f64,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A scan that predicts `old` up to line `switch_at - 1` and `new` from there.
    fn scan(old: usize, new: usize, switch_at: usize) -> Vec<usize> {
        (0..SIDE).map(|line| if line < switch_at { old } else { new }).collect()
    }

    #[test]
    fn delay_and_rates_follow_the_predictions() {
        // Two pairs cut at line 64, top class 0, bottom class 1.
        // The first switches 4 lines after the cut, the second never does.
        let pairs = vec![Pair { top: 0, bottom: 1, cut: 64 }, Pair { top: 0, bottom: 1, cut: 64 }];
        let targets = vec![0, 1];
        let predictions = vec![scan(0, 1, 64 + 4), scan(0, 1, SIDE)];
        let fresh = vec![vec![1; 32], vec![1; 32]];
        let r = report(&pairs, &targets, &predictions, &fresh, 2);

        assert!(r.before.iter().all(|b| b.accuracy == 1.0));
        let new_at = |lines: usize| r.after.iter().find(|a| a.lines == lines).unwrap().new_class;
        assert_eq!(new_at(4), 0.0); // line 67 is still the old class for both
        assert_eq!(new_at(8), 0.5);
        assert_eq!(r.after[0].old_class, 1.0);
        assert!(r.after.iter().all(|a| a.fresh_start == 1.0));
        // The first new-class line is line 68, the fifth after the cut.
        assert_eq!(r.right_before, 1.0);
        assert_eq!(r.median_delay, Some(5.0));
        assert_eq!(r.not_switched, 0.5);
        assert_eq!(r.prediction_changed, 0.5);
    }

    #[test]
    fn a_scan_mistaken_for_the_bottom_class_beforehand_does_not_count_as_a_switch() {
        // The first scan predicts class 1 throughout, so it is wrong before the
        // cut and "right" after it without having reacted to anything.
        let pairs = vec![Pair { top: 0, bottom: 1, cut: 64 }, Pair { top: 0, bottom: 1, cut: 64 }];
        let predictions = vec![vec![1; SIDE], scan(0, 1, 64 + 2)];
        let r = report(&pairs, &[0, 1], &predictions, &[vec![1; 32], vec![1; 32]], 2);
        assert_eq!(r.right_before, 0.5);
        assert_eq!(r.median_delay, Some(3.0));
        assert_eq!(r.not_switched, 0.0);
    }

    #[test]
    fn same_class_pairs_have_no_switch_to_measure() {
        let pairs = vec![Pair { top: 0, bottom: 1, cut: 64 }];
        let r = report(&pairs, &[1, 1], &[vec![1; SIDE]], &[vec![1; 32]], 2);
        assert_eq!(r.right_before, 0.0);
        assert_eq!(r.median_delay, None);
        assert_eq!(r.not_switched, 0.0);
    }

    #[test]
    fn a_single_flicker_is_not_a_switch() {
        let pairs = vec![Pair { top: 0, bottom: 1, cut: 32 }];
        let mut prediction = scan(0, 1, 32 + 10);
        prediction[33] = 1; // one stray line of the new class
        let r = report(&pairs, &[0, 1], &[prediction], &[vec![1; 32]], 2);
        assert_eq!(r.median_delay, Some(11.0));
    }

    #[test]
    fn balanced_weighs_classes_equally() {
        // Class 0: 1 of 1 right. Class 1: 1 of 3 right.
        let hits = [true, true, false, false];
        assert!((balanced(&hits, &[0, 1, 1, 1], 2) - (1.0 + 1.0 / 3.0) / 2.0).abs() < 1e-12);
    }
}
