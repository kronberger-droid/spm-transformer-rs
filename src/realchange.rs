//! Scoring a causal model on real tip changes, labelled by hand.
//!
//! The labels come from `tools/label-tip-changes.html`: per image the line
//! where the new tip first shows, the state before and after where it could
//! be told, and flags. Two kinds of numbers come out:
//!
//! - Where both states are known and the change sits between lines 16 and
//!   96, the same report as for splices (`splice::report`), so the two can
//!   be compared line for line.
//! - For every image with one change line, how often the prediction moves
//!   within 8 lines of it, against the same rate away from it and on
//!   images the labeller saw no change in. This needs no states.

use anyhow::{bail, Context, Result};
use serde::Serialize;

use crate::splice::{self, Pair, Report};

/// The range of cuts that `splice::report` can score: 16 lines before for
/// `splice::BEFORE`, 32 after for `splice::AFTER`.
const CUT_RANGE: std::ops::RangeInclusive<usize> = 16..=96;
/// Lines after a change within which the prediction has to move.
const WINDOW: usize = 8;

#[derive(Debug, Clone, PartialEq)]
pub struct Label {
    pub position: usize,
    pub lines: Vec<usize>,
    pub before: Option<usize>,
    pub after: Option<usize>,
    pub no_change: bool,
    pub columns: bool,
    pub unsure: bool,
}

pub fn parse(csv: &str) -> Result<Vec<Label>> {
    let mut rows = csv.lines().filter(|l| !l.trim().is_empty());
    let header: Vec<&str> = rows.next().context("the label file is empty")?.split(',').collect();
    let col = |name: &str| header.iter().position(|&h| h == name).with_context(|| format!("no `{name}` column"));
    let (position, lines, before, after) = (col("position")?, col("lines")?, col("before")?, col("after")?);
    let (no_change, columns, unsure) = (col("no_change")?, col("columns")?, col("unsure")?);

    let class = |v: &str| -> Result<Option<usize>> {
        if v.is_empty() {
            return Ok(None);
        }
        let c: usize = v.parse().with_context(|| format!("bad class `{v}`"))?;
        if c >= crate::labels::CLASS_NAMES.len() {
            bail!("class {c} out of range");
        }
        Ok(Some(c))
    };
    rows.map(|row| {
        let v: Vec<&str> = row.split(',').collect();
        let get = |i: usize| v.get(i).copied().unwrap_or("");
        Ok(Label {
            position: get(position).parse().with_context(|| format!("bad position in `{row}`"))?,
            lines: if get(lines).is_empty() {
                Vec::new()
            } else {
                get(lines).split(';').map(|l| l.parse().with_context(|| format!("bad line in `{row}`"))).collect::<Result<_>>()?
            },
            before: class(get(before))?,
            after: class(get(after))?,
            no_change: get(no_change) == "true",
            columns: get(columns) == "true",
            unsure: get(unsure) == "true",
        })
    })
    .collect()
}

/// What the labels hold, and which of them are scored.
#[derive(Debug, Default, Serialize, PartialEq)]
pub struct Counts {
    pub labels: usize,
    /// One change line, not along columns, not unsure: the scored changes.
    pub one_change: usize,
    pub several_changes: usize,
    pub along_columns: usize,
    pub unsure: usize,
    /// Flagged as no visible change and not unsure: the baseline.
    pub no_change: usize,
    /// Of `one_change`: both states known, and the change in `CUT_RANGE`.
    pub with_states_in_range: usize,
}

/// Indices into `labels`: scored changes with their line, and the baseline.
pub fn select(labels: &[Label]) -> (Vec<(usize, usize)>, Vec<usize>, Counts) {
    let mut counts = Counts { labels: labels.len(), ..Counts::default() };
    let (mut changes, mut baseline) = (Vec::new(), Vec::new());
    for (i, l) in labels.iter().enumerate() {
        if l.columns {
            counts.along_columns += 1;
        } else if l.unsure {
            counts.unsure += 1;
        } else if l.no_change {
            counts.no_change += 1;
            baseline.push(i);
        } else if l.lines.len() > 1 {
            counts.several_changes += 1;
        } else if let [line] = l.lines[..] {
            counts.one_change += 1;
            changes.push((i, line));
            if l.before.is_some() && l.after.is_some() && CUT_RANGE.contains(&line) {
                counts.with_states_in_range += 1;
            }
        }
    }
    (changes, baseline, counts)
}

fn moved(prediction: &[usize], line: usize) -> Option<bool> {
    (line >= 1 && line + WINDOW - 1 < prediction.len()).then(|| prediction[line + WINDOW - 1] != prediction[line - 1])
}

fn share(hits: impl Iterator<Item = bool>) -> Option<f64> {
    let (mut n, mut k) = (0usize, 0usize);
    for hit in hits {
        n += 1;
        k += hit as usize;
    }
    (n > 0).then(|| k as f64 / n as f64)
}

#[derive(Debug, Serialize)]
pub struct Movement {
    /// Share of changes where the prediction 8 lines after the change line
    /// differs from the one on the line before it.
    pub at_change: Option<f64>,
    /// The same at lines 16 or more away from the change, in the same scans.
    pub away_from_change: Option<f64>,
    /// The same at every line of `CUT_RANGE` of scans without a change.
    pub no_change: Option<f64>,
}

/// `predictions[i]` is the class after every line of image `i` of `labels`.
pub fn movement(changes: &[(usize, usize)], baseline: &[usize], predictions: &[Vec<usize>]) -> Movement {
    let at_change = share(changes.iter().filter_map(|&(i, line)| moved(&predictions[i], line)));
    let away_from_change = share(changes.iter().flat_map(|&(i, line)| {
        CUT_RANGE.filter(move |&l| l.abs_diff(line) >= 16).filter_map(move |l| moved(&predictions[i], l))
    }));
    let no_change = share(baseline.iter().flat_map(|&i| CUT_RANGE.filter_map(move |l| moved(&predictions[i], l))));
    Movement { at_change, away_from_change, no_change }
}

#[derive(Debug, Serialize)]
pub struct RealReport {
    pub counts: Counts,
    pub movement: Movement,
    /// Changes between two different states, scored like class-change splices.
    pub class_change: Option<Report>,
    /// Changes that keep the state, scored like same-class splices.
    pub same_class: Option<Report>,
}

/// The splice report over the changes with both states known and the line
/// in `CUT_RANGE`, split by whether the state changes. `fresh[i]` holds the
/// predictions for the first 32 lines from the change of image `i` on their
/// own, for the images that have one.
pub fn report(
    labels: &[Label],
    changes: &[(usize, usize)],
    predictions: &[Vec<usize>],
    fresh: &[Option<Vec<usize>>],
    num_classes: usize,
) -> (Option<Report>, Option<Report>) {
    let mut by_kind = [(Vec::new(), Vec::new(), Vec::new(), Vec::new()), (Vec::new(), Vec::new(), Vec::new(), Vec::new())];
    for &(i, line) in changes {
        let (Some(before), Some(after), Some(fresh)) = (labels[i].before, labels[i].after, &fresh[i]) else {
            continue;
        };
        if !CUT_RANGE.contains(&line) {
            continue;
        }
        let (pairs, targets, preds, fresh_preds) = &mut by_kind[(before == after) as usize];
        // `splice::report` looks the states up by index: before at `top`,
        // after at `bottom`.
        let k = targets.len();
        pairs.push(Pair { top: k, bottom: k + 1, cut: line });
        targets.extend([before, after]);
        preds.push(predictions[i].clone());
        fresh_preds.push(fresh.clone());
    }
    let [change, same] = by_kind.map(|(pairs, targets, preds, fresh_preds)| {
        (!pairs.is_empty()).then(|| splice::report(&pairs, &targets, &preds, &fresh_preds, num_classes))
    });
    (change, same)
}

#[cfg(test)]
mod tests {
    use super::*;

    const CSV: &str = "position,split,lines,before,after,no_change,columns,unsure,tip_change_score,labelled_at
400,valid,40,2,0,false,false,false,0.5,x
900,valid,90;100,,,false,false,false,0.5,x
640,test,,,,true,false,false,0.5,x
10,test,50,,,false,true,false,1,x
11,test,50,1,1,false,false,true,1,x
12,test,120,1,3,false,false,false,1,x
13,valid,60,1,1,false,false,false,1,x
";

    #[test]
    fn labels_parse_and_sort_into_what_is_scored() {
        let labels = parse(CSV).unwrap();
        assert_eq!(labels.len(), 7);
        assert_eq!(labels[0], Label { position: 400, lines: vec![40], before: Some(2), after: Some(0), no_change: false, columns: false, unsure: false });
        assert_eq!(labels[1].lines, vec![90, 100]);

        let (changes, baseline, counts) = select(&labels);
        assert_eq!(changes, vec![(0, 40), (5, 120), (6, 60)]);
        assert_eq!(baseline, vec![2]);
        assert_eq!(
            counts,
            Counts { labels: 7, one_change: 3, several_changes: 1, along_columns: 1, unsure: 1, no_change: 1, with_states_in_range: 2 }
        );
    }

    #[test]
    fn a_class_out_of_range_is_an_error() {
        let bad = CSV.replace("400,valid,40,2,0", "400,valid,40,7,0");
        assert!(parse(&bad).is_err());
    }

    /// Class `old` up to line `at - 1`, `new` from line `at`.
    fn switching(old: usize, new: usize, at: usize) -> Vec<usize> {
        (0..128).map(|l| if l < at { old } else { new }).collect()
    }

    #[test]
    fn movement_compares_the_change_with_quiet_lines() {
        // Image 0 switches 2 lines after its change at 40; image 1 is quiet.
        let predictions = vec![switching(2, 0, 42), vec![1; 128]];
        let m = movement(&[(0, 40)], &[1], &predictions);
        assert_eq!(m.at_change, Some(1.0));
        assert_eq!(m.no_change, Some(0.0));
        // Away from line 40 the prediction of image 0 only moves where a
        // window still spans line 42, and those lines are within 16 of 40.
        assert_eq!(m.away_from_change, Some(0.0));
    }

    #[test]
    fn report_splits_by_whether_the_state_changes() {
        let labels = parse(CSV).unwrap();
        let (changes, _, _) = select(&labels);
        let mut predictions = vec![vec![0; 128]; labels.len()];
        predictions[0] = switching(2, 0, 43); // rows -> atoms, 3 lines late
        predictions[6] = vec![1; 128]; // stays asymmetries/dimers
        let fresh: Vec<Option<Vec<usize>>> = (0..labels.len()).map(|i| (i == 0 || i == 6).then(|| vec![labels[i].after.unwrap(); 32])).collect();

        let (change, same) = report(&labels, &changes, &predictions, &fresh, 4);
        let change = change.unwrap();
        assert_eq!(change.pairs, 1); // image 5 changes at line 120, out of range
        assert_eq!(change.median_delay, Some(4.0));
        let same = same.unwrap();
        assert_eq!(same.pairs, 1);
        assert_eq!(same.prediction_changed, 0.0);
    }
}
