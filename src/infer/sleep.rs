//! Sleep-staging arithmetic: epoch aggregation, stage roles, and the architecture summary
//! a hypnogram is read *for*.
//!
//! Pure — no UI, no IO, no model.  Everything here is a function of a scored track, which is
//! what makes it testable and what keeps [`crate::app::infer_view`] a renderer.
//!
//! # Why these numbers and not others
//!
//! A staging model emits a class per epoch; nobody reads a sleep study to learn that.  They
//! read it for total sleep time, efficiency, how long onset took, how long REM took to
//! arrive, and how much of the night was spent awake after falling asleep.  Those are
//! mechanical consequences of the track, and computing them here rather than in the pane is
//! the difference between a picture of an output and a report.
//!
//! **Every definition below is the unambiguous one.**  Cycle detection, arousal indices and
//! comparison against population norms are all deliberately absent: each embeds a scoring
//! convention that varies between labs, and none can be computed without the app quietly
//! taking a position.  A model's staging paired with clinical reference ranges reads as a
//! finding rather than as output, which is a claim this layer has no business making.
//!
//! # Granularity
//!
//! Models predict on their own grid — SleepFM emits a stage every 5 s — while clinical
//! scoring is done in **30 s epochs**.  [`aggregate`] majority-votes onto a coarser grid so
//! a track can be read at the granularity it will be compared against, and so a night stops
//! being several thousand steps of visual hash.

use super::Prediction;

/// One scored epoch on a (possibly re-gridded) timeline.
#[derive(Clone, PartialEq, Debug)]
pub struct Epoch {
    pub start_s: f64,
    pub end_s:   f64,
    /// Winning class after aggregation.
    pub class:   usize,
    /// Mean per-class probability over the members, same order as the track's labels.
    /// Keeps summing to ~1, so it stacks.
    pub probs:   Vec<f32>,
}

impl Epoch {
    pub fn duration_s(&self) -> f64 { (self.end_s - self.start_s).max(0.0) }
}

/// What a recognised sleep-stage label set means, so the rest of the module (and the pane)
/// can speak in roles rather than in indices that vary per manifest.
#[derive(Clone, PartialEq, Debug)]
pub struct StageRoles {
    /// Index of the wake class — the one excluded from total sleep time.
    pub wake:  usize,
    /// Index of REM, when the set has one.
    pub rem:   Option<usize>,
    /// Class indices in **clinical display order**, top to bottom: wake, REM, then the NREM
    /// stages by increasing depth.
    ///
    /// This ordering is the whole reason the type exists.  A hypnogram is read by shape, and
    /// the shape only exists when depth runs downward with REM in its conventional place
    /// near the top.  Drawing lanes in manifest order — whatever order the labels happen to
    /// appear in the JSON — destroys that before any other design choice matters.
    pub order: Vec<usize>,
}

/// One NREM depth, or the role a label plays (supports both 5-stage AASM and 6-stage R&K).
#[derive(Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Debug)]
enum Role { Wake, Rem, N1, N2, N3, N4 }

/// Map one label to a role, tolerating the spellings that actually occur in the wild
/// (AASM, R&K, Sleep-EDF `"Sleep stage 1..4"`).
fn role_of(label: &str) -> Option<Role> {
    // Strip anything that is not a letter or digit, so "Stage 2", "stage-2" and "N2" agree.
    let k: String = label.chars().filter(|c| c.is_alphanumeric())
                                 .map(|c| c.to_ascii_lowercase()).collect();
    Some(match k.as_str() {
        "wake" | "w" | "awake" | "stagew" | "sleepstagew"                          => Role::Wake,
        "rem"  | "r" | "stager" | "stagerem" | "sleepstager"                       => Role::Rem,
        "n1" | "s1" | "stage1" | "nrem1" | "sleepstagen1" | "sleepstage1" | "light" => Role::N1,
        "n2" | "s2" | "stage2" | "nrem2" | "sleepstagen2" | "sleepstage2"          => Role::N2,
        "n3" | "s3" | "stage3" | "nrem3" | "sws"
            | "sleepstagen3" | "sleepstage3" | "deep"                              => Role::N3,
        "n4" | "s4" | "stage4" | "nrem4" | "sleepstagen4" | "sleepstage4"          => Role::N4,
        _ => return None,
    })
}

/// Map a sleep-stage label (AASM, R&K, Sleep-EDF) to its canonical short code
/// (`"W"`, `"R"`, `"N1"`, `"N2"`, `"N3"`, `"N4"`), or `None` when unrecognised.
pub fn canonical_stage_label(label: &str) -> Option<&'static str> {
    Some(match role_of(label)? {
        Role::Wake => "W",
        Role::Rem  => "R",
        Role::N1   => "N1",
        Role::N2   => "N2",
        Role::N3   => "N3",
        Role::N4   => "N4",
    })
}

/// Recognise a sleep-stage label set, or `None` when this is not one.
///
/// Deliberately strict: **every** label must map to a role, and the set must contain wake
/// plus at least one genuine sleep stage.  A partial match would be worse than no match —
/// it would reorder someone's lanes and attach a "total sleep time" to a track that has no
/// such thing.  `["non_seizure", "seizure"]` fails on the first rule, which is the point.
pub fn stage_roles(labels: &[String]) -> Option<StageRoles> {
    if labels.len() < 2 { return None; }
    let roles: Vec<Role> = labels.iter().map(|l| role_of(l)).collect::<Option<_>>()?;

    let wake = roles.iter().position(|r| *r == Role::Wake)?;
    if !roles.iter().any(|r| *r != Role::Wake) { return None; }   // wake alone is not staging

    // Clinical top-to-bottom order, keeping only the roles this set actually has.  A
    // duplicated role (two labels both meaning N2) would make the display ambiguous.
    let mut order = Vec::with_capacity(labels.len());
    for want in [Role::Wake, Role::Rem, Role::N1, Role::N2, Role::N3, Role::N4] {
        let hits: Vec<usize> = roles.iter().enumerate()
            .filter(|(_, r)| **r == want).map(|(i, _)| i).collect();
        match hits.as_slice() {
            []    => {}
            [one] => order.push(*one),
            _     => return None,
        }
    }
    if order.len() != labels.len() { return None; }

    Some(StageRoles { wake, rem: roles.iter().position(|r| *r == Role::Rem), order })
}

/// Re-grid a track onto epochs of `epoch_s`, majority-voting the class and averaging the
/// probabilities.
///
/// The vote is weighted by **duration**, not by count, so it stays correct if a track's
/// windows are not all the same length — the last one rarely is.  An `epoch_s` at or below
/// the track's own grain is a no-op, which is what makes "5 s native" a real setting rather
/// than a re-derivation that might not round-trip.
pub fn aggregate(items: &[Prediction], epoch_s: f64) -> Vec<Epoch> {
    let n_classes = items.first().map_or(0, |p| p.probs.len());
    let native = |p: &Prediction| Epoch {
        start_s: p.start_s, end_s: p.end_s, class: p.class, probs: p.probs.clone(),
    };
    if items.is_empty() { return Vec::new(); }
    if !epoch_s.is_finite() || epoch_s <= 0.0 { return items.iter().map(native).collect(); }

    let t0 = items[0].start_s;
    // A grid no finer than the source grain leaves the track alone.
    let grain = items.iter().map(|p| p.end_s - p.start_s).fold(f64::INFINITY, f64::min);
    if epoch_s <= grain + 1e-9 { return items.iter().map(native).collect(); }

    // One epoch under construction: how long each class held it, the duration-weighted
    // probability sum, and the span covered so far.
    struct Bin { index: i64, dwell: Vec<f64>, psum: Vec<f64>, start_s: f64, end_s: f64 }

    impl Bin {
        fn finish(self) -> Epoch {
            let total: f64 = self.dwell.iter().sum();
            // Highest dwell wins; break ties by highest probability sum, then lowest index.
            let class = (0..self.dwell.len())
                .max_by(|&a, &b| {
                    self.dwell[a].total_cmp(&self.dwell[b])
                        .then_with(|| {
                            let pa = self.psum.get(a).copied().unwrap_or(0.0);
                            let pb = self.psum.get(b).copied().unwrap_or(0.0);
                            pa.total_cmp(&pb)
                        })
                        .then_with(|| b.cmp(&a))
                })
                .unwrap_or(0);
            let probs = if total > 0.0 { self.psum.iter().map(|v| (v / total) as f32).collect() }
                        else            { vec![0.0; self.psum.len()] };
            Epoch { start_s: self.start_s, end_s: self.end_s, class, probs }
        }
    }

    let bin_of = |p: &Prediction| (((p.start_s + p.end_s) * 0.5 - t0) / epoch_s).floor() as i64;
    let mut out: Vec<Epoch> = Vec::new();
    let mut cur: Option<Bin> = None;

    for p in items {
        let b = bin_of(p);
        let d = (p.end_s - p.start_s).max(0.0);
        match &mut cur {
            Some(bin) if bin.index == b => {
                if p.class >= bin.dwell.len() { bin.dwell.resize(p.class + 1, 0.0); }
                if p.probs.len() > bin.psum.len() { bin.psum.resize(p.probs.len(), 0.0); }
                bin.dwell[p.class] += d;
                for (a, x) in bin.psum.iter_mut().zip(&p.probs) { *a += *x as f64 * d; }
                bin.end_s = bin.end_s.max(p.end_s);
            }
            _ => {
                if let Some(done) = cur.take() { out.push(done.finish()); }
                let mut dwell = vec![0.0; n_classes.max(p.class + 1)];
                dwell[p.class] += d;
                let mut psum = vec![0.0; n_classes.max(p.probs.len())];
                for (a, x) in psum.iter_mut().zip(&p.probs) { *a = *x as f64 * d; }
                cur = Some(Bin { index: b, dwell, psum, start_s: p.start_s, end_s: p.end_s });
            }
        }
    }
    if let Some(done) = cur.take() { out.push(done.finish()); }
    out
}

/// The architecture summary of one night.  All durations in seconds.
#[derive(Clone, PartialEq, Debug, Default)]
pub struct Architecture {
    /// Time in bed — here, the scored span, which is all this layer can know.
    pub tib_s:            f64,
    /// Total sleep time: everything that is not wake.
    pub tst_s:            f64,
    /// `tst_s / tib_s`, in `[0, 1]`; zero for an empty track.
    pub efficiency:       f32,
    /// Time from the start of the recording to the first non-wake epoch.
    pub onset_latency_s:  f64,
    /// Time from sleep onset to the first REM epoch.  `None` when the set has no REM class,
    /// or the night contains none — an absence worth showing as absent rather than as zero.
    pub rem_latency_s:    Option<f64>,
    /// Wake after sleep onset: wake time between the first and last sleep epochs.  The final
    /// awakening is excluded by construction, which is the usual definition.
    pub waso_s:           f64,
    /// Number of separate wake bouts inside that same interval.
    pub awakenings:       usize,
    /// Seconds spent in each class, indexed like the track's labels.
    pub per_class_s:      Vec<f64>,
}

impl Architecture {
    /// This class's share of **total sleep time**, in `[0, 1]`.
    ///
    /// TST rather than the whole recording, because that is the denominator a sleep report
    /// uses and the two differ by however much of the night was spent awake.  Wake itself
    /// has no meaningful share of a quantity it is defined as being outside of, so it
    /// returns `None` — a caller must show it differently or not at all.
    pub fn share_of_tst(&self, class: usize, wake: usize) -> Option<f32> {
        if class == wake || self.tst_s <= 0.0 { return None; }
        Some((self.per_class_s.get(class)? / self.tst_s) as f32)
    }
}

/// Summarise a night from its epochs.
///
/// `wake` and `rem` come from [`stage_roles`]; a track whose labels were not recognised has
/// no architecture and should not call this.
pub fn architecture(epochs: &[Epoch], n_classes: usize, wake: usize, rem: Option<usize>)
    -> Architecture
{
    let mut a = Architecture { per_class_s: vec![0.0; n_classes], ..Default::default() };
    if epochs.is_empty() { return a; }

    let mut wake_s = 0.0_f64;
    for e in epochs {
        let d = e.duration_s();
        a.tib_s += d;
        if e.class == wake { wake_s += d; }
        if let Some(slot) = a.per_class_s.get_mut(e.class) { *slot += d; }
    }
    a.tst_s = (a.tib_s - wake_s).max(0.0);
    a.efficiency = if a.tib_s > 0.0 { (a.tst_s / a.tib_s) as f32 } else { 0.0 };

    let t0 = epochs[0].start_s;
    let first_sleep = epochs.iter().position(|e| e.class != wake);
    let Some(onset) = first_sleep else {
        // Never fell asleep: onset latency is the whole recording, and nothing else applies.
        a.onset_latency_s = a.tib_s;
        return a;
    };
    a.onset_latency_s = epochs[onset].start_s - t0;

    let last_sleep = epochs.iter().rposition(|e| e.class != wake).unwrap_or(onset);

    if let Some(r) = rem {
        a.rem_latency_s = epochs[onset..].iter().find(|e| e.class == r)
            .map(|e| e.start_s - epochs[onset].start_s);
    }

    // WASO and awakenings both live strictly inside [onset, last_sleep] — the wake before
    // onset is latency, and the wake after the last sleep epoch is simply the end of the
    // recording, not an interruption of anything.
    let mut in_wake = false;
    for e in &epochs[onset..=last_sleep] {
        if e.class == wake {
            a.waso_s += e.duration_s();
            if !in_wake { a.awakenings += 1; in_wake = true; }
        } else {
            in_wake = false;
        }
    }
    a
}

/// How well two scorings of the same night agree — a model's against a technician's.
#[derive(Clone, PartialEq, Debug, Default)]
pub struct Agreement {
    /// Epochs compared.
    pub n:        usize,
    /// Fraction of epochs given the same class, in `[0, 1]`.
    pub accuracy: f32,
    /// Cohen's κ: agreement corrected for what chance alone would produce.
    ///
    /// Worth the extra line over raw accuracy because staging is badly unbalanced — a night
    /// that is half N2 scores 50 % by answering "N2" throughout, and κ says that is worth
    /// nothing.  `None` when chance agreement is total (one class everywhere), where the
    /// correction divides by zero and the statistic is genuinely undefined.
    pub kappa:    Option<f32>,
    /// Per-class recall: of the epochs the reference called `k`, the fraction also called
    /// `k` here.  `None` for a class the reference never used.
    pub recall:   Vec<Option<f32>>,
}

/// Compare two equal-length class sequences, `pred` against `truth`.
///
/// Extra epochs on either side are ignored: the tracks are aligned from the start and
/// compared over their common length, which is the only honest thing to do when a
/// technician scored a slightly different span than the model did.
pub fn agreement(pred: &[usize], truth: &[usize], n_classes: usize) -> Agreement {
    let raw_n = pred.len().min(truth.len());
    let mut a = Agreement { n: 0, recall: vec![None; n_classes], ..Default::default() };
    if raw_n == 0 || n_classes == 0 { return a; }

    let mut valid_n   = 0usize;
    let mut hits      = 0usize;
    let mut per_pred  = vec![0usize; n_classes];
    let mut per_truth = vec![0usize; n_classes];
    let mut per_hit   = vec![0usize; n_classes];
    for i in 0..raw_n {
        let (p, t) = (pred[i], truth[i]);
        if p >= n_classes || t >= n_classes { continue; }
        valid_n += 1;
        if p == t { hits += 1; per_hit[t] += 1; }
        per_pred[p]  += 1;
        per_truth[t] += 1;
    }
    a.n = valid_n;
    if valid_n == 0 { return a; }
    a.accuracy = hits as f32 / valid_n as f32;
    a.recall = (0..n_classes)
        .map(|k| (per_truth[k] > 0).then(|| per_hit[k] as f32 / per_truth[k] as f32))
        .collect();

    let po = hits as f64 / valid_n as f64;
    let pe: f64 = (0..n_classes)
        .map(|k| (per_pred[k] as f64 / valid_n as f64) * (per_truth[k] as f64 / valid_n as f64))
        .sum();
    a.kappa = ((1.0 - pe).abs() > 1e-12).then(|| ((po - pe) / (1.0 - pe)) as f32);
    a
}

#[cfg(test)]
mod tests {
    use super::*;

    fn labels(v: &[&str]) -> Vec<String> { v.iter().map(|s| s.to_string()).collect() }

    /// Build a track of uniform `span`-second windows from a list of `(class, count)` runs.
    fn track(span: f64, n_classes: usize, runs: &[(usize, usize)]) -> Vec<Prediction> {
        let mut out = Vec::new();
        let mut t = 0.0;
        for &(class, count) in runs {
            for _ in 0..count {
                let mut probs = vec![0.05f32; n_classes];
                probs[class] = 1.0 - 0.05 * (n_classes - 1) as f32;
                out.push(Prediction { window: out.len(), start_s: t, end_s: t + span,
                                      class, score: probs[class], probs });
                t += span;
            }
        }
        out
    }

    /// A sleep label set is recognised and re-ordered clinically; anything else is refused.
    #[test]
    fn stage_roles_recognises_sleep_and_refuses_the_rest() {
        let r = stage_roles(&labels(&["Wake", "N1", "N2", "N3", "REM"])).expect("sleep set");
        assert_eq!(r.wake, 0);
        assert_eq!(r.rem, Some(4));
        // Wake, REM, then NREM by increasing depth — *not* the manifest's own order.
        assert_eq!(r.order, vec![0, 4, 1, 2, 3]);

        // Alternative spellings, and a set listed in a different order.
        let r2 = stage_roles(&labels(&["Stage 2", "sleep stage W", "S4", "R"])).expect("aliases");
        assert_eq!(r2.wake, 1);
        assert_eq!(r2.rem, Some(3));
        assert_eq!(r2.order, vec![1, 3, 0, 2]);

        // A detector is not staging — this is the check that keeps BIOT out.
        assert!(stage_roles(&labels(&["non_seizure", "seizure"])).is_none());
        // Nor is a partial match, which would silently reorder someone's lanes.
        assert!(stage_roles(&labels(&["Wake", "N2", "artifact"])).is_none());
        // Nor is wake against not-sleep.
        assert!(stage_roles(&labels(&["Wake", "W"])).is_none());
    }

    /// Six 5 s windows collapse to one 30 s epoch, taking the majority class and the mean
    /// probability row.
    #[test]
    fn aggregate_majority_votes_onto_a_coarser_grid() {
        // Four N2 against two N1 inside one 30 s epoch → N2.
        let items = track(5.0, 3, &[(2, 2), (1, 2), (2, 2)]);
        let ep = aggregate(&items, 30.0);
        assert_eq!(ep.len(), 1);
        assert_eq!(ep[0].class, 2);
        assert_eq!((ep[0].start_s, ep[0].end_s), (0.0, 30.0));
        assert!((ep[0].probs.iter().sum::<f32>() - 1.0).abs() < 1e-5,
                "aggregated probabilities still stack: {:?}", ep[0].probs);

        // Two full epochs, the second unanimous.
        let ep2 = aggregate(&track(5.0, 3, &[(2, 6), (1, 6)]), 30.0);
        assert_eq!(ep2.len(), 2);
        assert_eq!((ep2[0].class, ep2[1].class), (2, 1));
    }

    /// Asking for a grid no finer than the track's own leaves it untouched, so "native" is a
    /// real setting and not a lossy round-trip.
    #[test]
    fn aggregate_at_or_below_the_native_grain_is_a_no_op() {
        let items = track(30.0, 3, &[(0, 4)]);
        assert_eq!(aggregate(&items, 30.0).len(), 4);
        assert_eq!(aggregate(&items, 5.0).len(),  4);
        assert!(aggregate(&[], 30.0).is_empty());
    }

    /// The architecture of a hand-built night, checked against numbers worked out by hand.
    ///
    /// 30 s epochs. 4 wake (2 min onset), 10 N2 (5 min), 2 wake (1 min WASO), 6 REM (3 min),
    /// 2 wake (1 min WASO), 4 N3 (2 min), 6 wake (3 min, the final awakening).
    #[test]
    fn architecture_of_a_known_night() {
        let items = track(30.0, 5, &[(0, 4), (2, 10), (0, 2), (4, 6), (0, 2), (3, 4), (0, 6)]);
        let ep = aggregate(&items, 30.0);
        let a  = architecture(&ep, 5, 0, Some(4));

        assert_eq!(a.tib_s, 34.0 * 30.0);                  // every epoch
        assert_eq!(a.tst_s, 20.0 * 30.0);                  // 10 N2 + 6 REM + 4 N3
        assert!((a.efficiency - 600.0 / 1020.0).abs() < 1e-6, "{}", a.efficiency);
        assert_eq!(a.onset_latency_s, 120.0);              // 4 wake epochs
        assert_eq!(a.rem_latency_s, Some(360.0));          // 10 N2 after onset, then REM
        assert_eq!(a.waso_s, 120.0);                       // 2 + 2 wake epochs, mid-night
        assert_eq!(a.awakenings, 2);                       // the final 6 are not an awakening
        assert_eq!(a.per_class_s[0], 14.0 * 30.0);

        // Share of TST excludes wake from the denominator *and* from the answer.
        assert!((a.share_of_tst(2, 0).unwrap() - 0.5).abs() < 1e-6);   // 300 / 600
        assert!((a.share_of_tst(4, 0).unwrap() - 0.3).abs() < 1e-6);   // 180 / 600
        assert_eq!(a.share_of_tst(0, 0), None);
    }

    /// A night with no sleep in it reports no efficiency and no latencies, rather than
    /// dividing by zero or claiming REM at t=0.
    #[test]
    fn architecture_of_an_all_wake_recording() {
        let ep = aggregate(&track(30.0, 5, &[(0, 20)]), 30.0);
        let a  = architecture(&ep, 5, 0, Some(4));
        assert_eq!(a.tst_s, 0.0);
        assert_eq!(a.efficiency, 0.0);
        assert_eq!(a.onset_latency_s, a.tib_s);
        assert_eq!(a.rem_latency_s, None);
        assert_eq!(a.waso_s, 0.0);
        assert_eq!(a.awakenings, 0);
        assert_eq!(a.share_of_tst(2, 0), None);
        assert_eq!(architecture(&[], 5, 0, Some(4)), Architecture {
            per_class_s: vec![0.0; 5], ..Default::default() });
    }

    /// Agreement is accuracy plus the chance correction that makes it mean something.
    #[test]
    fn agreement_scores_accuracy_recall_and_kappa() {
        let truth = [0, 0, 1, 1, 2, 2, 2, 2];
        let pred  = [0, 0, 1, 2, 2, 2, 2, 2];
        let a = agreement(&pred, &truth, 3);
        assert_eq!(a.n, 8);
        assert!((a.accuracy - 7.0 / 8.0).abs() < 1e-6);
        assert_eq!(a.recall[0], Some(1.0));
        assert_eq!(a.recall[1], Some(0.5));
        assert_eq!(a.recall[2], Some(1.0));

        // Perfect agreement is κ = 1; guessing one class throughout is κ = 0 despite a
        // flattering accuracy, which is the whole reason to report it.
        assert!((agreement(&truth, &truth, 3).kappa.unwrap() - 1.0).abs() < 1e-6);
        let lazy = [2usize; 8];
        let l = agreement(&lazy, &truth, 3);
        assert!((l.accuracy - 0.5).abs() < 1e-6);
        assert!(l.kappa.unwrap().abs() < 1e-6, "kappa {:?}", l.kappa);

        // One class on both sides leaves the correction undefined rather than infinite.
        assert_eq!(agreement(&[1, 1], &[1, 1], 3).kappa, None);
        assert_eq!(agreement(&[], &[], 3).n, 0);
        // Mismatched lengths compare the common prefix.
        assert_eq!(agreement(&[0, 1, 2], &[0, 1], 3).n, 2);
    }

    #[test]
    fn stage_roles_supports_six_stage_rk_and_sleep_edf() {
        let rk = stage_roles(&labels(&[
            "Sleep stage W", "Sleep stage 1", "Sleep stage 2",
            "Sleep stage 3", "Sleep stage 4", "Sleep stage R",
        ])).expect("6-stage R&K / Sleep-EDF labels");
        assert_eq!(rk.wake, 0);
        assert_eq!(rk.rem, Some(5));
        assert_eq!(rk.order, vec![0, 5, 1, 2, 3, 4]);
    }

    #[test]
    fn aggregate_handles_nan_epoch_and_tie_breaks_by_psum_then_low_index() {
        let items = vec![
            Prediction { window: 0, start_s: 0.0, end_s: 5.0, class: 0, score: 0.6, probs: vec![0.6, 0.4] },
            Prediction { window: 1, start_s: 5.0, end_s: 10.0, class: 1, score: 0.9, probs: vec![0.1, 0.9] },
        ];
        assert_eq!(aggregate(&items, f64::NAN).len(), 2);
        let agg = aggregate(&items, 10.0);
        assert_eq!(agg.len(), 1);
        // Equal dwell (5s each), class 1 has higher psum (0.4 + 0.9 = 1.3 vs 0.6 + 0.1 = 0.7).
        assert_eq!(agg[0].class, 1);
    }

    #[test]
    fn agreement_skips_out_of_range_labels() {
        let a = agreement(&[0, 99, 1], &[0, 1, 1], 2);
        assert_eq!(a.n, 2);
        assert!((a.accuracy - 1.0).abs() < 1e-6);
    }
}
