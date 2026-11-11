//! Train/validation/test split that keeps neighbours in the file together.
//!
//! The published file is pre-augmented and stores related copies of one scan
//! next to each other. A per-image shuffle puts near-duplicates on both sides
//! of the split, so whole runs of consecutive images are assigned instead.

use rand::{seq::SliceRandom, SeedableRng};

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Split {
    Train,
    Valid,
    Test,
}

/// Assign every position of the file to a split, in chunks of `chunk`
/// consecutive positions. Positions are indices into the unfiltered file, so
/// the split does not move when the label filter changes.
pub fn assign_chunks(len: usize, chunk: usize, train_ratio: f32, val_ratio: f32, seed: u64) -> Vec<Split> {
    assert!(chunk > 0, "chunk size must be positive");
    let num_chunks = len.div_ceil(chunk);
    let mut order: Vec<usize> = (0..num_chunks).collect();
    order.shuffle(&mut rand::rngs::StdRng::seed_from_u64(seed));

    let train_end = (num_chunks as f32 * train_ratio).round() as usize;
    let val_end = train_end + (num_chunks as f32 * val_ratio).round() as usize;

    let mut of_chunk = vec![Split::Test; num_chunks];
    for (rank, &c) in order.iter().enumerate() {
        of_chunk[c] = match rank {
            r if r < train_end => Split::Train,
            r if r < val_end => Split::Valid,
            _ => Split::Test,
        };
    }
    (0..len).map(|i| of_chunk[i / chunk]).collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn chunks_stay_together() {
        let s = assign_chunks(1000, 64, 0.7, 0.15, 7);
        assert_eq!(s.len(), 1000);
        for block in s.chunks(64) {
            assert!(block.iter().all(|&x| x == block[0]));
        }
    }

    #[test]
    fn ratios_are_roughly_met_and_all_splits_exist() {
        let s = assign_chunks(18_932, 64, 0.7, 0.15, 42);
        let share = |w| s.iter().filter(|&&x| x == w).count() as f32 / s.len() as f32;
        assert!((share(Split::Train) - 0.70).abs() < 0.02);
        assert!((share(Split::Valid) - 0.15).abs() < 0.02);
        assert!((share(Split::Test) - 0.15).abs() < 0.02);
    }

    #[test]
    fn same_seed_same_split() {
        assert_eq!(assign_chunks(500, 16, 0.7, 0.15, 1), assign_chunks(500, 16, 0.7, 0.15, 1));
        assert_ne!(assign_chunks(500, 16, 0.7, 0.15, 1), assign_chunks(500, 16, 0.7, 0.15, 2));
    }
}
