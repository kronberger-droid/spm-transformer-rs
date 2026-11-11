//! Classification metrics computed over a whole split at once.
//!
//! Gordon 2020 reports balanced accuracy and the AUROC averaged over classes,
//! since plain accuracy is skewed by class imbalance. Both are computed here
//! from all logits of a split, never from per-batch averages.

/// `matrix[target][prediction]`, counts.
pub fn confusion_matrix(targets: &[usize], predictions: &[usize], num_classes: usize) -> Vec<Vec<usize>> {
    let mut matrix = vec![vec![0usize; num_classes]; num_classes];
    for (&t, &p) in targets.iter().zip(predictions) {
        matrix[t][p] += 1;
    }
    matrix
}

/// Mean recall over the classes that occur in `targets`.
pub fn balanced_accuracy(matrix: &[Vec<usize>]) -> f64 {
    let recalls: Vec<f64> = matrix
        .iter()
        .enumerate()
        .filter_map(|(class, row)| {
            let total: usize = row.iter().sum();
            (total > 0).then(|| row[class] as f64 / total as f64)
        })
        .collect();
    recalls.iter().sum::<f64>() / recalls.len() as f64
}

pub fn accuracy(matrix: &[Vec<usize>]) -> f64 {
    let correct: usize = matrix.iter().enumerate().map(|(c, row)| row[c]).sum();
    let total: usize = matrix.iter().flatten().sum();
    correct as f64 / total as f64
}

/// Area under the ROC curve for one class against the rest, from scores where
/// higher means "more likely positive". `None` when a side is empty.
///
/// Uses the rank form (Mann-Whitney U) with average ranks for ties, which is
/// what the trapezoidal ROC area equals.
pub fn auroc_binary(scores: &[f32], positive: &[bool]) -> Option<f64> {
    let n_pos = positive.iter().filter(|&&p| p).count();
    let n_neg = positive.len() - n_pos;
    if n_pos == 0 || n_neg == 0 {
        return None;
    }

    let mut order: Vec<usize> = (0..scores.len()).collect();
    order.sort_by(|&a, &b| scores[a].total_cmp(&scores[b]));

    let mut rank_sum_pos = 0.0;
    let mut i = 0;
    while i < order.len() {
        let mut j = i;
        while j + 1 < order.len() && scores[order[j + 1]] == scores[order[i]] {
            j += 1;
        }
        // Ranks are 1-based; a tie group shares its average rank.
        let avg_rank = (i + j) as f64 / 2.0 + 1.0;
        for &idx in &order[i..=j] {
            if positive[idx] {
                rank_sum_pos += avg_rank;
            }
        }
        i = j + 1;
    }

    let u = rank_sum_pos - (n_pos * (n_pos + 1)) as f64 / 2.0;
    Some(u / (n_pos as f64 * n_neg as f64))
}

/// One-vs-rest AUROC per class from row-major `[n, num_classes]` scores.
pub fn auroc_per_class(scores: &[f32], targets: &[usize], num_classes: usize) -> Vec<Option<f64>> {
    (0..num_classes)
        .map(|class| {
            let column: Vec<f32> = scores.iter().skip(class).step_by(num_classes).copied().collect();
            let positive: Vec<bool> = targets.iter().map(|&t| t == class).collect();
            auroc_binary(&column, &positive)
        })
        .collect()
}

/// Unweighted mean of the per-class AUROCs that are defined.
pub fn mean_auroc(per_class: &[Option<f64>]) -> f64 {
    let defined: Vec<f64> = per_class.iter().flatten().copied().collect();
    defined.iter().sum::<f64>() / defined.len() as f64
}

/// Row-wise softmax of `[n, num_classes]` logits.
pub fn softmax_rows(logits: &[f32], num_classes: usize) -> Vec<f32> {
    let mut out = Vec::with_capacity(logits.len());
    for row in logits.chunks_exact(num_classes) {
        let max = row.iter().copied().fold(f32::NEG_INFINITY, f32::max);
        let exp: Vec<f32> = row.iter().map(|v| (v - max).exp()).collect();
        let sum: f32 = exp.iter().sum();
        out.extend(exp.iter().map(|e| e / sum));
    }
    out
}

pub fn argmax_rows(scores: &[f32], num_classes: usize) -> Vec<usize> {
    scores
        .chunks_exact(num_classes)
        .map(|row| {
            row.iter()
                .enumerate()
                .max_by(|a, b| a.1.total_cmp(b.1))
                .map(|(i, _)| i)
                .unwrap()
        })
        .collect()
}

/// Everything reported for one split.
#[derive(Debug, Clone, serde::Serialize)]
pub struct SplitMetrics {
    pub loss: f64,
    pub accuracy: f64,
    pub balanced_accuracy: f64,
    pub mean_auroc: f64,
    pub auroc_per_class: Vec<Option<f64>>,
    pub confusion: Vec<Vec<usize>>,
}

impl SplitMetrics {
    pub fn from_logits(logits: &[f32], targets: &[usize], num_classes: usize, loss: f64) -> Self {
        let probs = softmax_rows(logits, num_classes);
        let predictions = argmax_rows(&probs, num_classes);
        let confusion = confusion_matrix(targets, &predictions, num_classes);
        let per_class = auroc_per_class(&probs, targets, num_classes);
        Self {
            loss,
            accuracy: accuracy(&confusion),
            balanced_accuracy: balanced_accuracy(&confusion),
            mean_auroc: mean_auroc(&per_class),
            auroc_per_class: per_class,
            confusion,
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn auroc_matches_hand_count() {
        // Positives 0.8, 0.4; negatives 0.6, 0.2. Of the four positive/negative
        // pairs, three are ordered correctly (0.8>0.6, 0.8>0.2, 0.4>0.2).
        let scores = [0.8, 0.4, 0.6, 0.2];
        let positive = [true, true, false, false];
        assert!((auroc_binary(&scores, &positive).unwrap() - 0.75).abs() < 1e-12);
    }

    #[test]
    fn auroc_counts_ties_as_half() {
        // One positive, one negative, same score: chance.
        assert_eq!(auroc_binary(&[0.5, 0.5], &[true, false]), Some(0.5));
        // Positives 0.5, 0.9; negatives 0.5, 0.1: pairs 0.5 (tie), 1, 1, 1.
        let auc = auroc_binary(&[0.5, 0.9, 0.5, 0.1], &[true, true, false, false]).unwrap();
        assert!((auc - 0.875).abs() < 1e-12);
    }

    #[test]
    fn auroc_extremes_and_undefined() {
        assert_eq!(auroc_binary(&[0.9, 0.8, 0.1], &[true, true, false]), Some(1.0));
        assert_eq!(auroc_binary(&[0.1, 0.2, 0.9], &[true, true, false]), Some(0.0));
        assert_eq!(auroc_binary(&[0.1, 0.2], &[true, true]), None);
    }

    #[test]
    fn balanced_accuracy_ignores_class_size() {
        // Class 0: 90 of 100 right. Class 1: 1 of 10 right.
        let matrix = vec![vec![90, 10], vec![9, 1]];
        assert!((accuracy(&matrix) - 91.0 / 110.0).abs() < 1e-12);
        assert!((balanced_accuracy(&matrix) - 0.5).abs() < 1e-12);
    }

    #[test]
    fn balanced_accuracy_skips_absent_classes() {
        let matrix = vec![vec![3, 1, 0], vec![0, 0, 0], vec![0, 0, 2]];
        assert!((balanced_accuracy(&matrix) - (0.75 + 1.0) / 2.0).abs() < 1e-12);
    }

    #[test]
    fn from_logits_end_to_end() {
        // Three classes, four samples, one mistake (sample 3 is class 2, predicted 0).
        let logits = [
            2.0, 0.0, 0.0, //
            0.0, 3.0, 0.0, //
            0.0, 0.0, 1.0, //
            1.5, 0.0, 1.0,
        ];
        let targets = [0, 1, 2, 2];
        let m = SplitMetrics::from_logits(&logits, &targets, 3, 0.0);
        assert_eq!(m.confusion, vec![vec![1, 0, 0], vec![0, 1, 0], vec![1, 0, 1]]);
        assert!((m.accuracy - 0.75).abs() < 1e-12);
        assert!((m.balanced_accuracy - (1.0 + 1.0 + 0.5) / 3.0).abs() < 1e-12);
        let probs = softmax_rows(&logits, 3);
        assert!(probs.chunks(3).all(|r| (r.iter().sum::<f32>() - 1.0).abs() < 1e-6));
    }
}
