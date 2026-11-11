//! From the published soft scores to the four classes of Gordon 2020.
//!
//! The file stores, per image, one score per hand-labelled category: the
//! share of human labellers who ticked it. The paper trains on single-state
//! images only, with asymmetries and dimers merged and tip changes kept out
//! of the class list.

/// Names of the classes the model predicts, in index order.
pub const CLASS_NAMES: [&str; 4] = ["atoms", "asymmetries/dimers", "rows", "defects"];

/// Where each category of the file goes. `None` drops the category.
///
/// The order of the six categories is not documented with the dataset. This
/// follows the author's older SPM-Toolbox (asymmetries, individual atoms,
/// dimers, rows, tip change, bad/blurry). Unanimous examples of each
/// category were compared by eye with Fig. 1 of the paper and agree with
/// that order; categories 0 and 1 are the least certain. See
/// `.claude/RESEARCH.md`.
pub const CATEGORY_TO_CLASS: [Option<usize>; 6] = [
    Some(1), // asymmetries
    Some(0), // individual atoms
    Some(1), // dimers
    Some(2), // rows
    None,    // tip change
    Some(3), // bad/blurry
];

/// The class of an image, or `None` when the paper's filter removes it.
///
/// Kept: exactly one category carries the full score and every other one is
/// zero, i.e. all labellers agreed on a single state. An image whose single
/// state is a dropped category is removed as well.
pub fn class_of(scores: &[f32]) -> Option<usize> {
    let mut winner = None;
    for (category, &score) in scores.iter().enumerate() {
        if score == 0.0 {
            continue;
        }
        if score != 1.0 || winner.is_some() {
            return None;
        }
        winner = Some(category);
    }
    CATEGORY_TO_CLASS[winner?]
}

/// Inverse-frequency weights, normalised so a balanced set gives all ones.
pub fn class_weights(targets: &[usize], num_classes: usize) -> Vec<f32> {
    let mut counts = vec![0usize; num_classes];
    for &t in targets {
        counts[t] += 1;
    }
    counts
        .iter()
        .map(|&c| if c == 0 { 0.0 } else { targets.len() as f32 / (c as f32 * num_classes as f32) })
        .collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn unanimous_single_state_is_kept_and_merged() {
        assert_eq!(class_of(&[0.0, 1.0, 0.0, 0.0, 0.0, 0.0]), Some(0));
        assert_eq!(class_of(&[1.0, 0.0, 0.0, 0.0, 0.0, 0.0]), Some(1));
        assert_eq!(class_of(&[0.0, 0.0, 1.0, 0.0, 0.0, 0.0]), Some(1));
        assert_eq!(class_of(&[0.0, 0.0, 0.0, 1.0, 0.0, 0.0]), Some(2));
        assert_eq!(class_of(&[0.0, 0.0, 0.0, 0.0, 0.0, 1.0]), Some(3));
    }

    #[test]
    fn disputed_multi_state_and_tip_change_are_dropped() {
        // Labellers split between two states.
        assert_eq!(class_of(&[0.5, 0.0, 0.5, 0.0, 0.0, 0.0]), None);
        // Everyone ticked two states.
        assert_eq!(class_of(&[0.0, 1.0, 0.0, 1.0, 0.0, 0.0]), None);
        // One state, but not unanimous.
        assert_eq!(class_of(&[0.0, 0.0, 0.0, 0.75, 0.0, 0.0]), None);
        // A state plus a tip change.
        assert_eq!(class_of(&[0.0, 0.0, 1.0, 0.0, 0.25, 0.0]), None);
        // Tip change alone, and no label at all.
        assert_eq!(class_of(&[0.0, 0.0, 0.0, 0.0, 1.0, 0.0]), None);
        assert_eq!(class_of(&[0.0; 6]), None);
    }

    #[test]
    fn weights_are_one_for_a_balanced_set() {
        assert_eq!(class_weights(&[0, 1, 2, 3], 4), vec![1.0; 4]);
        let w = class_weights(&[0, 0, 0, 1], 2);
        assert!((w[0] - 4.0 / 6.0).abs() < 1e-6 && (w[1] - 2.0).abs() < 1e-6);
    }
}
