//! Scoring a causal model on real tip changes, labelled by hand.
//!
//! The labels come from `tools/label-tip-changes.html`: per image the lines
//! where a new tip first shows, the tip state of every segment between them
//! where it could be told, and flags. Each change is scored on its own:
//!
//! - Where the states on both sides are known and the change has 16 clean
//!   lines before it and 32 after it (no other change, and inside the
//!   scan), the same report as for splices (`splice::report`), so real and
//!   spliced changes compare line for line.
//! - Every change counts toward how often the prediction moves within 8
//!   lines of it, against the same rate away from any change and on images
//!   the labeller saw no change in. This needs no states.

use anyhow::{bail, Context, Result};
use serde::Serialize;

use crate::{
    data::SIDE,
    splice::{self, Pair, Report},
};

/// Clean lines a change needs before it for `splice::BEFORE`.
const BEFORE: usize = 16;
/// Clean lines a change needs after it for `splice::AFTER`.
const AFTER: usize = 32;
/// Lines after a change within which the prediction has to move.
const WINDOW: usize = 8;
/// Lines away from every change at which the prediction counts as quiet.
const AWAY: usize = 16;

#[derive(Debug, Clone, PartialEq)]
pub struct Label {
    pub position: usize,
    /// Sorted change lines.
    pub lines: Vec<usize>,
    /// The state of each of the `lines.len() + 1` segments, where known.
    pub states: Vec<Option<usize>>,
    pub no_change: bool,
    pub columns: bool,
    pub unsure: bool,
}

/// Reads the CSV of the page: `lines` and `states` `;`-separated, or the
/// first format with one `before` and one `after`.
pub fn parse(csv: &str) -> Result<Vec<Label>> {
    let mut rows = csv.lines().filter(|l| !l.trim().is_empty());
    let header: Vec<&str> = rows.next().context("the label file is empty")?.split(',').collect();
    let find = |name: &str| header.iter().position(|&h| h == name);
    let col = |name: &str| find(name).with_context(|| format!("no `{name}` column"));
    let (position, lines) = (col("position")?, col("lines")?);
    let (no_change, columns, unsure) = (col("no_change")?, col("columns")?, col("unsure")?);
    let states_col = find("states");
    let before_after = match states_col {
        Some(_) => None,
        None => Some((col("before")?, col("after")?)),
    };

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
        let mut lines: Vec<usize> = if get(lines).is_empty() {
            Vec::new()
        } else {
            get(lines).split(';').map(|l| l.parse().with_context(|| format!("bad line in `{row}`"))).collect::<Result<_>>()?
        };
        lines.sort_unstable();
        if lines.iter().any(|&l| l == 0 || l >= SIDE) {
            bail!("a change line outside 1..{SIDE} in `{row}`");
        }
        let mut states: Vec<Option<usize>> = match (states_col, before_after) {
            (Some(s), _) => get(s).split(';').map(class).collect::<Result<_>>()?,
            (None, Some((b, a))) if lines.len() == 1 => vec![class(get(b))?, class(get(a))?],
            _ => Vec::new(),
        };
        states.resize(lines.len() + 1, None);
        Ok(Label {
            position: get(position).parse().with_context(|| format!("bad position in `{row}`"))?,
            lines,
            states,
            no_change: get(no_change) == "true",
            columns: get(columns) == "true",
            unsure: get(unsure) == "true",
        })
    })
    .collect()
}

/// One change in one image.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Event {
    /// Index into the labels.
    pub image: usize,
    pub line: usize,
    pub before: Option<usize>,
    pub after: Option<usize>,
    /// `BEFORE` clean lines before it and `AFTER` after it, so the splice
    /// report applies.
    pub isolated: bool,
}

/// What the labels hold, and which of them are scored.
#[derive(Debug, Default, Serialize, PartialEq)]
pub struct Counts {
    pub labels: usize,
    /// Images with at least one change, not along columns and not unsure.
    pub images_with_changes: usize,
    /// Of those, images with more than one change.
    pub images_with_several: usize,
    /// All changes in those images: each counts toward the movement rates.
    pub changes: usize,
    /// Changes isolated enough for the splice report, both states known.
    pub changes_in_report: usize,
    pub along_columns: usize,
    pub unsure: usize,
    /// Flagged as no visible change: the baseline.
    pub no_change: usize,
}

pub fn select(labels: &[Label]) -> (Vec<Event>, Vec<usize>, Counts) {
    let mut counts = Counts { labels: labels.len(), ..Counts::default() };
    let (mut events, mut baseline) = (Vec::new(), Vec::new());
    for (image, l) in labels.iter().enumerate() {
        if l.columns {
            counts.along_columns += 1;
        } else if l.unsure {
            counts.unsure += 1;
        } else if l.no_change {
            counts.no_change += 1;
            baseline.push(image);
        } else if !l.lines.is_empty() {
            counts.images_with_changes += 1;
            counts.images_with_several += (l.lines.len() > 1) as usize;
            for (k, &line) in l.lines.iter().enumerate() {
                let start = if k == 0 { 0 } else { l.lines[k - 1] };
                let end = l.lines.get(k + 1).copied().unwrap_or(SIDE);
                let isolated = line >= start + BEFORE && line + AFTER <= end;
                let (before, after) = (l.states[k], l.states[k + 1]);
                counts.changes += 1;
                counts.changes_in_report += (isolated && before.is_some() && after.is_some()) as usize;
                events.push(Event { image, line, before, after, isolated });
            }
        }
    }
    (events, baseline, counts)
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
    /// The same at lines `AWAY` or more from every change, in the same scans.
    pub away_from_change: Option<f64>,
    /// The same at every line of scans without a change.
    pub no_change: Option<f64>,
}

/// `predictions[i]` is the class after every line of image `i` of `labels`.
pub fn movement(labels: &[Label], events: &[Event], baseline: &[usize], predictions: &[Vec<usize>]) -> Movement {
    let at_change = share(events.iter().filter_map(|e| moved(&predictions[e.image], e.line)));
    let mut images: Vec<usize> = events.iter().map(|e| e.image).collect();
    images.dedup();
    let away_from_change = share(images.iter().flat_map(|&i| {
        let changes = &labels[i].lines;
        (1..SIDE)
            .filter(move |&l| changes.iter().all(|&c| l.abs_diff(c) >= AWAY))
            .filter_map(move |l| moved(&predictions[i], l))
    }));
    let no_change = share(baseline.iter().flat_map(|&i| (1..SIDE).filter_map(move |l| moved(&predictions[i], l))));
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

/// The splice report over the isolated changes with both states known,
/// split by whether the state changes. `fresh[k]` holds the predictions for
/// the first `AFTER` lines from change `k` of `events` on their own.
pub fn report(events: &[Event], predictions: &[Vec<usize>], fresh: &[Option<Vec<usize>>], num_classes: usize) -> (Option<Report>, Option<Report>) {
    let mut by_kind = [(Vec::new(), Vec::new(), Vec::new(), Vec::new()), (Vec::new(), Vec::new(), Vec::new(), Vec::new())];
    for (e, fresh) in events.iter().zip(fresh) {
        let (Some(before), Some(after), Some(fresh), true) = (e.before, e.after, fresh, e.isolated) else {
            continue;
        };
        let (pairs, targets, preds, fresh_preds) = &mut by_kind[(before == after) as usize];
        // `splice::report` looks the states up by index: before at `top`,
        // after at `bottom`.
        let k = targets.len();
        pairs.push(Pair { top: k, bottom: k + 1, cut: e.line });
        targets.extend([before, after]);
        preds.push(predictions[e.image].clone());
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

    const CSV: &str = "position,split,lines,states,no_change,columns,unsure,tip_change_score,labelled_at
400,valid,40;90,2;0;1,false,false,false,0.5,x
900,valid,30;40,1;;2,false,false,false,0.5,x
640,test,,,true,false,false,0.5,x
10,test,50,1;2,false,true,false,1,x
11,test,50,1;1,false,false,true,1,x
12,test,120,1;3,false,false,false,1,x
13,valid,60,1;1,false,false,false,1,x
";

    #[test]
    fn labels_parse_with_a_state_per_segment() {
        let labels = parse(CSV).unwrap();
        assert_eq!(labels.len(), 7);
        assert_eq!(
            labels[0],
            Label { position: 400, lines: vec![40, 90], states: vec![Some(2), Some(0), Some(1)], no_change: false, columns: false, unsure: false }
        );
        assert_eq!(labels[1].states, vec![Some(1), None, Some(2)]);
        assert_eq!(labels[2].states, vec![None]);
    }

    #[test]
    fn the_first_format_with_before_and_after_still_parses() {
        let old = "position,split,lines,before,after,no_change,columns,unsure,tip_change_score,labelled_at
400,valid,40,2,0,false,false,false,0.5,x
640,valid,,,,true,false,false,0.5,x
";
        let labels = parse(old).unwrap();
        assert_eq!(labels[0].states, vec![Some(2), Some(0)]);
        assert_eq!(labels[1].states, vec![None]);
    }

    #[test]
    fn bad_classes_and_lines_are_errors() {
        assert!(parse(&CSV.replace("2;0;1", "2;7;1")).is_err());
        assert!(parse(&CSV.replace("40;90", "40;130")).is_err());
    }

    #[test]
    fn every_change_is_an_event_and_isolation_follows_its_neighbours() {
        let labels = parse(CSV).unwrap();
        let (events, baseline, counts) = select(&labels);
        let summary: Vec<(usize, usize, bool)> = events.iter().map(|e| (e.image, e.line, e.isolated)).collect();
        assert_eq!(
            summary,
            vec![
                (0, 40, true),   // 40 clean lines before, 50 to the next change
                (0, 90, true),   // 50 before, 38 to the end
                (1, 30, false),  // the next change follows after 10 lines
                (1, 40, false),  // and has only 10 clean lines before it
                (5, 120, false), // 8 lines to the end
                (6, 60, true),
            ]
        );
        assert_eq!(baseline, vec![2]);
        assert_eq!(
            counts,
            Counts {
                labels: 7,
                images_with_changes: 4,
                images_with_several: 2,
                changes: 6,
                changes_in_report: 3,
                along_columns: 1,
                unsure: 1,
                no_change: 1,
            }
        );
    }

    /// Class `old` up to line `at - 1`, `new` from line `at`.
    fn switching(old: usize, new: usize, at: usize) -> Vec<usize> {
        (0..SIDE).map(|l| if l < at { old } else { new }).collect()
    }

    #[test]
    fn movement_compares_changes_with_quiet_lines() {
        let labels = parse(CSV).unwrap();
        let (events, baseline, _) = select(&labels);
        let mut predictions = vec![vec![1; SIDE]; labels.len()];
        predictions[0] = switching(2, 0, 42); // follows the change at 40 only
        let m = movement(&labels, &events, &baseline, &predictions);
        // Of the six changes, only image 0's at 40 sees a move.
        assert_eq!(m.at_change, Some(1.0 / 6.0));
        assert_eq!(m.no_change, Some(0.0));
        assert_eq!(m.away_from_change, Some(0.0));
    }

    #[test]
    fn report_takes_isolated_changes_with_both_states() {
        let labels = parse(CSV).unwrap();
        let (events, _, _) = select(&labels);
        let mut predictions = vec![vec![1; SIDE]; labels.len()];
        predictions[0] = (0..SIDE).map(|l| if l < 43 { 2 } else if l < 92 { 0 } else { 1 }).collect();
        let fresh: Vec<Option<Vec<usize>>> = events.iter().map(|e| (e.line + AFTER <= SIDE).then(|| vec![e.after.unwrap_or(0); AFTER])).collect();

        let (change, same) = report(&events, &predictions, &fresh, 4);
        // Image 0's two changes; image 1's are cut short or miss a state.
        let change = change.unwrap();
        assert_eq!(change.pairs, 2);
        assert_eq!(change.right_before, 1.0);
        // 2 -> 0 switches at 43 (delay 4), 0 -> 1 at 92 (delay 3).
        assert_eq!(change.median_delay, Some(3.5));
        let same = same.unwrap();
        assert_eq!(same.pairs, 1); // image 6, 1 -> 1
        assert_eq!(same.prediction_changed, 0.0);
    }
}
