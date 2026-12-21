//! Instrumentation and phase-timing counters collected during debug/test builds.
//!
//! In release builds without the `metrics` feature, [`Metrics`], [`AggregatedMetrics`], and
//! [`imp::Timer`] compile down to zero-sized no-op structs so instrumentation has zero runtime
//! cost.

use std::fmt::{self, Display};
use std::time::Duration;

use crate::cell::DifficultyLevel;

/// Monotonically incremented event counters tracked per [`MineField`](super::MineField).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[allow(dead_code)]
#[repr(usize)]
pub(crate) enum Counter {
    PartitionSteps = 0,
    PartitionsCreated,
    PartitionsSolved,
    PartitionCacheHits,
    PartitionsSkippedTooLarge,
    PartitionSolveSteps,
    ProbabilityCacheHits,
    NeighborVisits,
    Guesses,
}

#[cfg(any(debug_assertions, test, feature = "metrics"))]
impl Counter {
    pub(crate) const COUNT: usize = 9;

    const ALL: [Self; Self::COUNT] = [
        Self::PartitionSteps,
        Self::PartitionsCreated,
        Self::PartitionsSolved,
        Self::PartitionCacheHits,
        Self::PartitionsSkippedTooLarge,
        Self::PartitionSolveSteps,
        Self::ProbabilityCacheHits,
        Self::NeighborVisits,
        Self::Guesses,
    ];

    const fn meta(self) -> CounterMeta {
        match self {
            Self::PartitionSteps => CounterMeta {
                label: "Partitioning steps",
                per_pass_in_single_game: false,
            },
            Self::PartitionsCreated => CounterMeta {
                label: "Partitions created",
                per_pass_in_single_game: true,
            },
            Self::PartitionsSolved => CounterMeta {
                label: "Partitions solved",
                per_pass_in_single_game: false,
            },
            Self::PartitionCacheHits => CounterMeta {
                label: "Partition cache hits",
                per_pass_in_single_game: false,
            },
            Self::PartitionsSkippedTooLarge => CounterMeta {
                label: "Skipped (too large)",
                per_pass_in_single_game: false,
            },
            Self::PartitionSolveSteps => CounterMeta {
                label: "Partition solve steps",
                per_pass_in_single_game: false,
            },
            Self::ProbabilityCacheHits => CounterMeta {
                label: "Probability cache hits",
                per_pass_in_single_game: false,
            },
            Self::NeighborVisits => CounterMeta {
                label: "Neighbor visits",
                per_pass_in_single_game: true,
            },
            Self::Guesses => CounterMeta {
                label: "Guesses",
                per_pass_in_single_game: false,
            },
        }
    }
}

#[cfg(any(debug_assertions, test, feature = "metrics"))]
#[derive(Clone, Copy)]
struct CounterMeta {
    label: &'static str,
    per_pass_in_single_game: bool,
}

/// Min/max extreme values observed over the lifetime of a [`MineField`](super::MineField).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[repr(usize)]
pub(crate) enum Extremum {
    MaxPartitions = 0,
    MaxPartitionSize,
}

#[cfg(any(debug_assertions, test, feature = "metrics"))]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[allow(dead_code)]
enum ExtremumKind {
    Min,
    Max,
}

#[cfg(any(debug_assertions, test, feature = "metrics"))]
impl Extremum {
    pub(crate) const COUNT: usize = 2;

    const ALL: [Self; Self::COUNT] = [Self::MaxPartitions, Self::MaxPartitionSize];

    const fn meta(self) -> ExtremumMeta {
        match self {
            Self::MaxPartitions => ExtremumMeta {
                label: "Max simultaneous partitions",
                kind: ExtremumKind::Max,
            },
            Self::MaxPartitionSize => ExtremumMeta {
                label: "Max partition size",
                kind: ExtremumKind::Max,
            },
        }
    }
}

#[cfg(any(debug_assertions, test, feature = "metrics"))]
#[derive(Clone, Copy)]
struct ExtremumMeta {
    label: &'static str,
    kind: ExtremumKind,
}

/// Timed solver activities supporting independent and nested scopes.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[allow(dead_code)]
#[repr(usize)]
pub(crate) enum Activity {
    Indexing = 0,
    Desolve,
    BasicSolveInferences,
    Partition,
    BasicSolve,
    PartitionSolve,
    GlobalDeduction,
    ProbabilityCalculation,
}

#[cfg(any(debug_assertions, test, feature = "metrics"))]
impl Activity {
    pub(crate) const COUNT: usize = 8;

    const ALL: [Self; Self::COUNT] = [
        Self::Indexing,
        Self::Desolve,
        Self::BasicSolveInferences,
        Self::Partition,
        Self::BasicSolve,
        Self::PartitionSolve,
        Self::GlobalDeduction,
        Self::ProbabilityCalculation,
    ];

    const DISPLAY_ORDER: [Self; Self::COUNT] = [
        Self::BasicSolve,
        Self::Indexing,
        Self::Desolve,
        Self::BasicSolveInferences,
        Self::Partition,
        Self::PartitionSolve,
        Self::GlobalDeduction,
        Self::ProbabilityCalculation,
    ];

    const fn meta(self) -> ActivityMeta {
        match self {
            Self::BasicSolve => ActivityMeta {
                label: "  ├─ Basic solve",
                unit_label: "/solve",
            },
            Self::Indexing => ActivityMeta {
                label: "  │  ├─ Indexing",
                unit_label: "/solve",
            },
            Self::Desolve => ActivityMeta {
                label: "  │  ├─ Resetting inferences",
                unit_label: "/solve",
            },
            Self::BasicSolveInferences => ActivityMeta {
                label: "  │  └─ Basic inferences",
                unit_label: "/solve",
            },
            Self::Partition => ActivityMeta {
                label: "  ├─ Partitioning",
                unit_label: "/pass",
            },
            Self::PartitionSolve => ActivityMeta {
                label: "  ├─ Partition solve",
                unit_label: "/part",
            },
            Self::GlobalDeduction => ActivityMeta {
                label: "  ├─ Global deductions",
                unit_label: "/pass",
            },
            Self::ProbabilityCalculation => ActivityMeta {
                label: "  └─ Probability calc",
                unit_label: "/solve",
            },
        }
    }
}

#[cfg(any(debug_assertions, test, feature = "metrics"))]
#[derive(Clone, Copy)]
struct ActivityMeta {
    label: &'static str,
    unit_label: &'static str,
}

/// Final or current outcome of a game for win/loss aggregation.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
#[allow(dead_code)]
pub(crate) enum GameOutcome {
    #[default]
    Incomplete,
    Won,
    Lost,
}

impl Display for GameOutcome {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Incomplete => write!(f, "Incomplete"),
            Self::Won => write!(f, "Won"),
            Self::Lost => write!(f, "Lost"),
        }
    }
}

#[cfg(any(debug_assertions, test, feature = "metrics"))]
#[allow(dead_code)]
mod imp {
    use super::*;
    use crate::time::Instant;

    /// Non-borrowing timing token returned by `Metrics::start_timer`.
    ///
    /// Using an owned token instead of an RAII guard avoids holding `&mut Metrics` across calls to
    /// other `MineField` methods and cleanly supports nested timing scopes.
    #[derive(Debug, Clone, Copy)]
    pub struct Timer(Instant);

    impl Timer {
        #[cfg(test)]
        pub(crate) fn elapsed(&self) -> Duration {
            self.0.elapsed()
        }
    }

    /// Online single-pass statistics accumulator using Welford's algorithm.
    #[derive(Debug, Default, Copy, Clone)]
    pub(crate) struct RunningStats {
        n: u64,
        total: f64,
        mean: f64,
        s: f64,
        min: f64,
        max: f64,
    }

    impl RunningStats {
        pub(crate) fn apply(&mut self, value: f64) {
            if self.n == 0 {
                self.min = value;
                self.max = value;
            } else {
                self.min = self.min.min(value);
                self.max = self.max.max(value);
            }
            self.n += 1;
            self.total += value;
            let mean = self.mean + (value - self.mean) / (self.n as f64);
            self.s += (value - mean) * (value - self.mean);
            self.mean = mean;
        }

        pub(crate) fn merge(&mut self, other: Self) {
            if other.n == 0 {
                return;
            }
            if self.n == 0 {
                *self = other;
                return;
            }
            let n_a = self.n as f64;
            let n_b = other.n as f64;
            let total_n = self.n + other.n;
            let delta = other.mean - self.mean;
            self.mean += delta * (n_b / (total_n as f64));
            self.s += other.s + delta * delta * (n_a * n_b / (total_n as f64));
            self.n = total_n;
            self.total += other.total;
            self.min = self.min.min(other.min);
            self.max = self.max.max(other.max);
        }

        pub(crate) fn count(&self) -> u64 {
            self.n
        }

        pub(crate) fn total(&self) -> f64 {
            self.total
        }

        pub(crate) fn mean(&self) -> f64 {
            self.mean
        }

        pub(crate) fn stdev(&self) -> f64 {
            if self.n > 1 {
                (self.s / ((self.n - 1) as f64)).sqrt()
            } else {
                0.0
            }
        }

        pub(crate) fn min(&self) -> f64 {
            self.min
        }

        pub(crate) fn max(&self) -> f64 {
            self.max
        }
    }

    /// Online Pébay single-pass covariance and Pearson correlation accumulator.
    #[derive(Debug, Default, Copy, Clone)]
    pub(crate) struct CovarianceStats {
        n: u64,
        mean_x: f64,
        mean_y: f64,
        m2_x: f64,
        m2_y: f64,
        c_xy: f64,
    }

    impl CovarianceStats {
        pub(crate) fn apply(&mut self, x: f64, y: f64) {
            self.n += 1;
            let n = self.n as f64;
            let dx = x - self.mean_x;
            let dy = y - self.mean_y;
            self.mean_x += dx / n;
            self.mean_y += dy / n;
            self.m2_x += dx * (x - self.mean_x);
            self.m2_y += dy * (y - self.mean_y);
            self.c_xy += dx * (y - self.mean_y);
        }

        pub(crate) fn merge(&mut self, other: Self) {
            if other.n == 0 {
                return;
            }
            if self.n == 0 {
                *self = other;
                return;
            }
            let n_a = self.n as f64;
            let n_b = other.n as f64;
            let total_n = self.n + other.n;
            let inv_n = 1.0 / (total_n as f64);
            let dx = other.mean_x - self.mean_x;
            let dy = other.mean_y - self.mean_y;
            self.mean_x += dx * (n_b * inv_n);
            self.mean_y += dy * (n_b * inv_n);
            self.m2_x += other.m2_x + dx * dx * (n_a * n_b * inv_n);
            self.m2_y += other.m2_y + dy * dy * (n_a * n_b * inv_n);
            self.c_xy += other.c_xy + dx * dy * (n_a * n_b * inv_n);
            self.n = total_n;
        }

        pub(crate) fn correlation(&self) -> Option<f64> {
            let denom = (self.m2_x * self.m2_y).sqrt();
            (self.n >= 2 && denom > 0.0 && denom.is_finite())
                .then(|| (self.c_xy / denom).clamp(-1.0, 1.0))
        }
    }

    const PARTITION_SIZE_BUCKETS: usize = 7;
    const BUCKET_LABELS: [&str; PARTITION_SIZE_BUCKETS] = [
        "2..=4", "5..=8", "9..=16", "17..=32", "33..=64", "65..=128", "129+",
    ];

    fn partition_size_bucket(size: u16) -> usize {
        match size {
            0..=4 => 0,
            5..=8 => 1,
            9..=16 => 2,
            17..=32 => 3,
            33..=64 => 4,
            65..=128 => 5,
            _ => 6,
        }
    }

    #[derive(Debug, Default, Copy, Clone)]
    struct PartitionSizeBucket {
        duration_ns: RunningStats,
        steps: RunningStats,
    }

    impl PartitionSizeBucket {
        fn record(&mut self, ns: f64, steps: u64) {
            self.duration_ns.apply(ns);
            self.steps.apply(steps as f64);
        }

        fn merge(&mut self, other: Self) {
            self.duration_ns.merge(other.duration_ns);
            self.steps.merge(other.steps);
        }
    }

    /// Correlates partition solve duration and step count against partition cell count.
    #[derive(Debug, Default, Copy, Clone)]
    pub(crate) struct PartitionSizeProfile {
        buckets: [PartitionSizeBucket; PARTITION_SIZE_BUCKETS],
        linear_corr: CovarianceStats,
        log2_corr: CovarianceStats,
    }

    impl PartitionSizeProfile {
        pub(crate) fn record(&mut self, size: u16, elapsed: Duration, steps: u64) {
            let ns = elapsed.as_nanos() as f64;
            let size_f = f64::from(size);
            self.buckets[partition_size_bucket(size)].record(ns, steps);
            self.linear_corr.apply(size_f, ns);
            self.log2_corr.apply(size_f, ns.max(1.0).log2());
        }

        pub(crate) fn merge(&mut self, other: Self) {
            for (dst, src) in self.buckets.iter_mut().zip(other.buckets) {
                dst.merge(src);
            }
            self.linear_corr.merge(other.linear_corr);
            self.log2_corr.merge(other.log2_corr);
        }

        #[cfg(test)]
        pub(crate) fn bucket_count(&self, size: u16) -> u64 {
            self.buckets[partition_size_bucket(size)]
                .duration_ns
                .count()
        }

        #[cfg(test)]
        pub(crate) fn linear_correlation(&self) -> Option<f64> {
            self.linear_corr.correlation()
        }

        #[cfg(test)]
        pub(crate) fn log2_correlation(&self) -> Option<f64> {
            self.log2_corr.correlation()
        }

        fn write_summary(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
            if !self.buckets.iter().any(|b| b.duration_ns.count() > 0) {
                return Ok(());
            }
            write!(f, "\n\n    Partition solve by size")?;
            match (self.linear_corr.correlation(), self.log2_corr.correlation()) {
                (Some(r_lin), Some(r_log)) => {
                    write!(f, " (r_lin={r_lin:.3}, r_log2={r_log:.3})")?;
                }
                (Some(r_lin), None) => write!(f, " (r_lin={r_lin:.3})")?,
                _ => {}
            }
            write!(f, ": {{")?;
            for (label, bucket) in BUCKET_LABELS.iter().zip(self.buckets) {
                let d = bucket.duration_ns;
                if d.count() == 0 {
                    continue;
                }
                let s = bucket.steps;
                let total = format_duration(Duration::from_nanos(d.mean() as u64));
                let stdev = format_duration(Duration::from_nanos(d.stdev() as u64));
                let max_d = format_duration(Duration::from_nanos(d.max() as u64));
                write!(
                    f,
                    "\n        size {label:>8}: {total:>9} +/- {stdev:>9} (max {max_d:>9}, steps mean {:>7.1}, max {:>6}, {:>6} solves),",
                    s.mean(),
                    s.max() as u64,
                    d.count(),
                )?;
            }
            write!(f, "\n    }}")
        }
    }

    /// Per-game solver performance and step-count metrics.
    #[derive(Debug, Default, Clone, Copy)]
    pub struct Metrics {
        counters: [u64; Counter::COUNT],
        extrema: [Option<u64>; Extremum::COUNT],
        activities: [RunningStats; Activity::COUNT],
        partition_profile: PartitionSizeProfile,
        outcome: GameOutcome,
        peak_level: Option<DifficultyLevel>,
        difficulty_score: f64,
    }

    impl Metrics {
        #[inline]
        pub(crate) fn set_difficulty(
            &mut self,
            peak_level: Option<DifficultyLevel>,
            difficulty_score: f64,
        ) {
            self.peak_level = peak_level;
            self.difficulty_score = difficulty_score;
        }

        /// Returns the highest [`DifficultyLevel`] that produced an inference in this game, or
        /// `None` if no inferences were recorded.
        #[inline]
        pub const fn peak_difficulty_level(&self) -> Option<DifficultyLevel> {
            self.peak_level
        }

        /// Returns the
        /// [`InferenceStats::difficulty_score`](crate::InferenceStats::difficulty_score)
        /// recorded for this game.
        #[inline]
        pub const fn difficulty_score(&self) -> f64 {
            self.difficulty_score
        }
        pub(crate) fn inc(&mut self, counter: Counter) {
            self.add(counter, 1);
        }

        pub(crate) fn add(&mut self, counter: Counter, delta: u64) {
            self.counters[counter as usize] += delta;
        }

        pub(crate) fn counter(&self, counter: Counter) -> u64 {
            self.counters[counter as usize]
        }

        pub(crate) fn observe(&mut self, extremum: Extremum, value: u64) {
            let slot = &mut self.extrema[extremum as usize];
            *slot = Some(match (*slot, extremum.meta().kind) {
                (None, _) => value,
                (Some(cur), ExtremumKind::Min) => cur.min(value),
                (Some(cur), ExtremumKind::Max) => cur.max(value),
            });
        }

        pub(crate) fn extremum(&self, extremum: Extremum) -> Option<u64> {
            self.extrema[extremum as usize]
        }

        pub(crate) fn set_outcome(&mut self, outcome: GameOutcome) {
            self.outcome = outcome;
        }

        pub(crate) fn outcome(&self) -> GameOutcome {
            self.outcome
        }

        pub(crate) fn start_timer(&self) -> Timer {
            Timer(Instant::now())
        }

        pub(crate) fn record_duration(&mut self, activity: Activity, timer: Timer) -> Duration {
            let elapsed = timer.0.elapsed();
            self.record_elapsed(activity, elapsed);
            elapsed
        }

        pub(crate) fn record_elapsed(&mut self, activity: Activity, elapsed: Duration) {
            self.activities[activity as usize].apply(elapsed.as_nanos() as f64);
        }

        pub(crate) fn record_partition_solve(
            &mut self,
            size: u16,
            timer: Timer,
            steps: u64,
            solved: bool,
        ) -> Duration {
            let elapsed = self.record_duration(Activity::PartitionSolve, timer);
            if solved {
                self.inc(Counter::PartitionsSolved);
            }
            self.add(Counter::PartitionSolveSteps, steps);
            self.partition_profile.record(size, elapsed, steps);
            elapsed
        }

        #[cfg(test)]
        pub(crate) fn partition_profile(&self) -> PartitionSizeProfile {
            self.partition_profile
        }

        pub(crate) fn activity(&self, activity: Activity) -> RunningStats {
            self.activities[activity as usize]
        }

        pub(crate) fn total_solve_duration(&self) -> Duration {
            let ns = self.activity(Activity::BasicSolve).total()
                + self.activity(Activity::Partition).total()
                + self.activity(Activity::PartitionSolve).total()
                + self.activity(Activity::GlobalDeduction).total()
                + self.activity(Activity::ProbabilityCalculation).total();
            Duration::from_nanos(ns as u64)
        }
    }

    const LABEL_WIDTH: usize = 29;
    const VALUE_WIDTH: usize = 10;
    const CALLS_COL_WIDTH: usize = 10;

    fn format_duration(d: Duration) -> String {
        let ns = d.as_nanos();
        if ns == 0 {
            "0ns".to_string()
        } else if ns < 1_000 {
            format!("{ns}ns")
        } else if ns < 1_000_000 {
            format!("{:.2}µs", ns as f64 / 1_000.0)
        } else if ns < 1_000_000_000 {
            format!("{:.2}ms", ns as f64 / 1_000_000.0)
        } else {
            format!("{:.2}s", d.as_secs_f64())
        }
    }

    fn write_duration_stats(
        f: &mut fmt::Formatter<'_>,
        label: &str,
        unit: &str,
        calls: Option<f64>,
        stats: RunningStats,
    ) -> fmt::Result {
        let mean = format_duration(Duration::from_nanos(stats.mean() as u64));
        let stdev = format_duration(Duration::from_nanos(stats.stdev() as u64));
        let min = format_duration(Duration::from_nanos(stats.min() as u64));
        let max = format_duration(Duration::from_nanos(stats.max() as u64));
        write!(
            f,
            "\n    {label:<LABEL_WIDTH$}: {mean:>9} +/- {stdev:>9} {unit:<5}",
        )?;
        match calls {
            Some(c) => {
                let tag = format!("({c:.2}x)");
                write!(f, " {tag:>CALLS_COL_WIDTH$}")?;
            }
            None => write!(f, " {:CALLS_COL_WIDTH$}", "")?,
        }
        write!(f, " (min/max: {min:>9} / {max:>9})")
    }

    fn write_single_duration_stats(
        f: &mut fmt::Formatter<'_>,
        label: &str,
        unit: &str,
        calls: u64,
        stats: RunningStats,
    ) -> fmt::Result {
        let total = format_duration(Duration::from_nanos(stats.total() as u64));
        let tag = format!("({calls}x)");
        write!(
            f,
            "\n    {label:<LABEL_WIDTH$}: {total:>VALUE_WIDTH$} {tag:>CALLS_COL_WIDTH$}"
        )?;
        if stats.count() > 1 {
            let mean = format_duration(Duration::from_nanos(stats.mean() as u64));
            let stdev = format_duration(Duration::from_nanos(stats.stdev() as u64));
            let min = format_duration(Duration::from_nanos(stats.min() as u64));
            let max = format_duration(Duration::from_nanos(stats.max() as u64));
            write!(
                f,
                " ({mean:>9} +/- {stdev:>9} {unit:<6}, min/max: {min:>9} / {max:>9})",
            )?;
        }
        Ok(())
    }

    fn write_count_stats(
        f: &mut fmt::Formatter<'_>,
        label: &str,
        stats: RunningStats,
    ) -> fmt::Result {
        if stats.count() == 0 {
            return write!(f, "\n    {label:<LABEL_WIDTH$}: {:>VALUE_WIDTH$}", "N/A");
        }
        write!(
            f,
            "\n    {label:<LABEL_WIDTH$}: {:>9.3} +/- {:>9.3} /game {:CALLS_COL_WIDTH$} (min/max: {:>9} / {:>9})",
            stats.mean(),
            stats.stdev(),
            "",
            stats.min() as u64,
            stats.max() as u64,
        )
    }

    fn write_float_stats(
        f: &mut fmt::Formatter<'_>,
        label: &str,
        stats: RunningStats,
    ) -> fmt::Result {
        if stats.count() == 0 {
            return write!(f, "\n    {label:<LABEL_WIDTH$}: {:>VALUE_WIDTH$}", "N/A");
        }
        write!(
            f,
            "\n    {label:<LABEL_WIDTH$}: {:>9.3} +/- {:>9.3} /game {:CALLS_COL_WIDTH$} (min/max: {:>9.2} / {:>9.2})",
            stats.mean(),
            stats.stdev(),
            "",
            stats.min(),
            stats.max(),
        )
    }

    impl Display for Metrics {
        fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
            write!(f, "Metrics {{")?;
            let passes = self.activity(Activity::BasicSolve).count();

            for counter in Counter::ALL {
                let meta = counter.meta();
                let val = self.counter(counter);
                write!(f, "\n    {:<LABEL_WIDTH$}: {val:>VALUE_WIDTH$}", meta.label)?;
                if meta.per_pass_in_single_game {
                    let per_pass = if passes > 0 {
                        val as f64 / passes as f64
                    } else {
                        0.0
                    };
                    write!(f, "  ({per_pass:>9.3} /solve)")?;
                }
            }

            writeln!(f)?;
            for extremum in Extremum::ALL {
                let meta = extremum.meta();
                match (self.extremum(extremum), meta.kind) {
                    (Some(val), _) => {
                        write!(f, "\n    {:<LABEL_WIDTH$}: {val:>VALUE_WIDTH$}", meta.label)?;
                    }
                    (None, ExtremumKind::Max) => {
                        write!(f, "\n    {:<LABEL_WIDTH$}: {:>VALUE_WIDTH$}", meta.label, 0)?;
                    }
                    (None, ExtremumKind::Min) => write!(
                        f,
                        "\n    {:<LABEL_WIDTH$}: {:>VALUE_WIDTH$}",
                        meta.label, "N/A"
                    )?,
                }
            }

            if self.outcome != GameOutcome::Incomplete {
                write!(
                    f,
                    "\n    {:<LABEL_WIDTH$}: {:>VALUE_WIDTH$}",
                    "Outcome", self.outcome
                )?;
            }
            if let Some(level) = self.peak_level {
                let level_str = format!("{level:?}");
                write!(
                    f,
                    "\n    {:<LABEL_WIDTH$}: {level_str:>VALUE_WIDTH$}",
                    "Peak difficulty"
                )?;
                write!(
                    f,
                    "\n    {:<LABEL_WIDTH$}: {:>VALUE_WIDTH$.2}",
                    "Difficulty score", self.difficulty_score
                )?;
            }

            writeln!(f)?;
            let total = format_duration(self.total_solve_duration());
            write!(
                f,
                "\n    {:<LABEL_WIDTH$}: {total:>VALUE_WIDTH$}",
                "Total time on solve"
            )?;
            for activity in Activity::DISPLAY_ORDER {
                let meta = activity.meta();
                let stats = self.activity(activity);
                write_single_duration_stats(f, meta.label, meta.unit_label, stats.count(), stats)?;
            }
            self.partition_profile.write_summary(f)?;
            writeln!(f, "\n}}")
        }
    }

    /// Aggregates per-game [`Metrics`] across multiple games to compute cross-game averages and
    /// standard deviations.
    #[derive(Debug, Default, Copy, Clone)]
    pub struct AggregatedMetrics {
        games: u64,
        wins: u64,
        losses: u64,
        incomplete: u64,
        no_guess_games: u64,
        peak_level_counts: [u64; DifficultyLevel::COUNT],
        no_inferences_games: u64,
        difficulty_score: RunningStats,
        counters: [RunningStats; Counter::COUNT],
        extrema: [RunningStats; Extremum::COUNT],
        activities: [RunningStats; Activity::COUNT],
        activity_counts: [u64; Activity::COUNT],
        partition_profile: PartitionSizeProfile,
        total_solve: RunningStats,
    }

    impl AggregatedMetrics {
        /// Merges the counters, durations, outcome, and partition profile from `metrics` into
        /// this aggregate.
        pub fn apply_metrics(&mut self, metrics: &Metrics) {
            self.games += 1;
            match metrics.outcome {
                GameOutcome::Won => self.wins += 1,
                GameOutcome::Lost => self.losses += 1,
                GameOutcome::Incomplete => self.incomplete += 1,
            }
            if metrics.counter(Counter::Guesses) == 0 {
                self.no_guess_games += 1;
            }
            match metrics.peak_level {
                Some(level) => self.peak_level_counts[level.index()] += 1,
                None => self.no_inferences_games += 1,
            }
            self.difficulty_score.apply(metrics.difficulty_score);

            for counter in Counter::ALL {
                let idx = counter as usize;
                self.counters[idx].apply(metrics.counter(counter) as f64);
            }

            for extremum in Extremum::ALL {
                if let Some(val) = metrics.extremum(extremum) {
                    self.extrema[extremum as usize].apply(val as f64);
                }
            }

            for activity in Activity::ALL {
                let idx = activity as usize;
                let stats = metrics.activity(activity);
                self.activities[idx].apply(stats.total());
                self.activity_counts[idx] += stats.count();
            }

            self.partition_profile.merge(metrics.partition_profile);
            self.total_solve
                .apply(metrics.total_solve_duration().as_nanos() as f64);
        }

        /// Returns `true` if no games have been recorded yet.
        pub fn is_empty(&self) -> bool {
            self.games == 0
        }

        /// Returns the total number of games recorded in this aggregate.
        pub fn games(&self) -> u64 {
            self.games
        }

        /// Returns the number of won games recorded in this aggregate.
        pub fn wins(&self) -> u64 {
            self.wins
        }

        /// Returns the number of lost games recorded in this aggregate.
        pub fn losses(&self) -> u64 {
            self.losses
        }

        /// Returns the number of games left unfinished.
        pub fn incomplete(&self) -> u64 {
            self.incomplete
        }

        /// Returns the number of games whose highest deduction tier was `level`.
        pub fn peak_level_count(&self, level: DifficultyLevel) -> u64 {
            self.peak_level_counts[level.index()]
        }

        /// Returns the mean `difficulty_score` across recorded games.
        pub fn difficulty_score_mean(&self) -> f64 {
            self.difficulty_score.mean()
        }

        /// Returns the maximum `difficulty_score` observed across recorded games, or `0.0` if
        /// empty.
        pub fn difficulty_score_max(&self) -> f64 {
            self.difficulty_score.max()
        }
    }

    impl Display for AggregatedMetrics {
        fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
            write!(f, "Metrics {{")?;
            write!(
                f,
                "\n    {:<LABEL_WIDTH$}: {:>VALUE_WIDTH$}",
                "Games", self.games
            )?;

            if self.games == 0 {
                return writeln!(f, "\n}}");
            }

            let g = self.games as f64;
            if self.wins + self.losses + self.incomplete > 0 {
                write!(
                    f,
                    "\n    {:<LABEL_WIDTH$}: {:>VALUE_WIDTH$}  ({:>5.1}%)",
                    "Wins",
                    self.wins,
                    self.wins as f64 * 100.0 / g,
                )?;
                write!(
                    f,
                    "\n    {:<LABEL_WIDTH$}: {:>VALUE_WIDTH$}  ({:>5.1}%)",
                    "Losses",
                    self.losses,
                    self.losses as f64 * 100.0 / g,
                )?;
                write!(
                    f,
                    "\n    {:<LABEL_WIDTH$}: {:>VALUE_WIDTH$}  ({:>5.1}%)",
                    "Incomplete",
                    self.incomplete,
                    self.incomplete as f64 * 100.0 / g,
                )?;
            }
            let ng_pct = format!("{:.1}%", self.no_guess_games as f64 * 100.0 / g);
            write!(
                f,
                "\n    {:<LABEL_WIDTH$}: {ng_pct:>VALUE_WIDTH$}",
                "No guess games"
            )?;
            write_float_stats(f, "Difficulty score", self.difficulty_score)?;
            for level in DifficultyLevel::ALL {
                let count = self.peak_level_counts[level.index()];
                if count > 0 {
                    let label = format!("  Peak {level:?}");
                    write!(
                        f,
                        "\n    {label:<LABEL_WIDTH$}: {count:>VALUE_WIDTH$}  ({:>5.1}%)",
                        count as f64 * 100.0 / g,
                    )?;
                }
            }
            if self.no_inferences_games > 0 {
                write!(
                    f,
                    "\n    {:<LABEL_WIDTH$}: {:>VALUE_WIDTH$}  ({:>5.1}%)",
                    "  Peak None",
                    self.no_inferences_games,
                    self.no_inferences_games as f64 * 100.0 / g,
                )?;
            }

            writeln!(f)?;
            for counter in Counter::ALL {
                write_count_stats(f, counter.meta().label, self.counters[counter as usize])?;
            }

            writeln!(f)?;
            for extremum in Extremum::ALL {
                let meta = extremum.meta();
                write_count_stats(f, meta.label, self.extrema[extremum as usize])?;
            }

            writeln!(f)?;
            write_duration_stats(f, "Total time on solve", "/game", None, self.total_solve)?;
            for activity in Activity::DISPLAY_ORDER {
                let idx = activity as usize;
                let calls_per_game = self.activity_counts[idx] as f64 / g;
                write_duration_stats(
                    f,
                    activity.meta().label,
                    "/game",
                    Some(calls_per_game),
                    self.activities[idx],
                )?;
            }
            self.partition_profile.write_summary(f)?;

            writeln!(f, "\n}}")
        }
    }
}

#[cfg(not(any(debug_assertions, test, feature = "metrics")))]
#[allow(dead_code)]
mod imp {
    use super::*;

    /// No-op timer stub when metrics collection is disabled in release builds.
    #[derive(Debug, Default, Clone, Copy)]
    pub struct Timer;

    /// No-op per-game metrics stub when metrics collection is disabled in release builds.
    #[derive(Debug, Default, Clone, Copy)]
    pub struct Metrics;

    impl Metrics {
        #[inline(always)]
        pub(crate) fn inc(&mut self, _counter: Counter) {}

        #[inline(always)]
        pub(crate) fn add(&mut self, _counter: Counter, _delta: u64) {}

        #[inline(always)]
        pub(crate) fn counter(&self, _counter: Counter) -> u64 {
            0
        }

        #[inline(always)]
        pub(crate) fn observe(&mut self, _extremum: Extremum, _value: u64) {}

        #[inline(always)]
        pub(crate) fn extremum(&self, _extremum: Extremum) -> Option<u64> {
            None
        }

        #[inline(always)]
        pub(crate) fn set_outcome(&mut self, _outcome: GameOutcome) {}

        #[inline(always)]
        pub(crate) fn outcome(&self) -> GameOutcome {
            GameOutcome::Incomplete
        }

        #[inline(always)]
        pub(crate) fn start_timer(&self) -> Timer {
            Timer
        }

        #[inline(always)]
        pub(crate) fn record_duration(&mut self, _activity: Activity, _timer: Timer) -> Duration {
            Duration::ZERO
        }

        #[inline(always)]
        pub(crate) fn record_elapsed(&mut self, _activity: Activity, _elapsed: Duration) {}

        #[inline(always)]
        pub(crate) fn set_difficulty(
            &mut self,
            _peak_level: Option<DifficultyLevel>,
            _difficulty_score: f64,
        ) {
        }

        /// Always returns `None` when metrics collection is disabled.
        #[inline(always)]
        pub const fn peak_difficulty_level(&self) -> Option<DifficultyLevel> {
            None
        }

        /// Always returns `0.0` when metrics collection is disabled.
        #[inline(always)]
        pub const fn difficulty_score(&self) -> f64 {
            0.0
        }

        #[inline(always)]
        pub(crate) fn record_partition_solve(
            &mut self,
            _size: u16,
            _timer: Timer,
            _steps: u64,
            _solved: bool,
        ) -> Duration {
            Duration::ZERO
        }
    }

    impl Display for Metrics {
        fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
            write!(f, "Metrics not available in release mode")
        }
    }

    /// No-op aggregated metrics stub when metrics collection is disabled in release builds.
    #[derive(Debug, Default, Clone, Copy)]
    pub struct AggregatedMetrics;

    impl AggregatedMetrics {
        /// No-op when metrics collection is disabled.
        #[inline(always)]
        pub fn apply_metrics(&mut self, _metrics: &Metrics) {}

        /// Always returns `true` when metrics collection is disabled.
        #[inline(always)]
        pub fn is_empty(&self) -> bool {
            true
        }

        /// Returns `0` when metrics collection is disabled.
        #[inline(always)]
        pub fn games(&self) -> u64 {
            0
        }

        /// Returns `0` when metrics collection is disabled.
        #[inline(always)]
        pub fn wins(&self) -> u64 {
            0
        }

        /// Returns `0` when metrics collection is disabled.
        #[inline(always)]
        pub fn incomplete(&self) -> u64 {
            0
        }

        /// Returns `0` when metrics collection is disabled.
        #[inline(always)]
        pub fn losses(&self) -> u64 {
            0
        }

        /// Returns `0` when metrics collection is disabled.
        #[inline(always)]
        pub fn peak_level_count(&self, _level: DifficultyLevel) -> u64 {
            0
        }

        /// Returns `0.0` when metrics collection is disabled.
        #[inline(always)]
        pub fn difficulty_score_mean(&self) -> f64 {
            0.0
        }

        /// Returns `0.0` when metrics collection is disabled.
        #[inline(always)]
        pub fn difficulty_score_max(&self) -> f64 {
            0.0
        }
    }

    impl Display for AggregatedMetrics {
        fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
            write!(f, "AggregatedMetrics not available in release mode")
        }
    }
}

#[allow(unused_imports)]
pub use imp::AggregatedMetrics;

pub use imp::Metrics;

#[cfg(test)]
mod tests {
    use crate::metrics::imp::{AggregatedMetrics, Metrics};

    use super::*;

    #[test]
    fn test_metrics_defaults_counters_and_extrema() {
        let mut m = Metrics::default();
        assert_eq!(m.counter(Counter::PartitionSteps), 0);
        assert_eq!(m.counter(Counter::PartitionsCreated), 0);
        assert_eq!(m.counter(Counter::NeighborVisits), 0);
        assert_eq!(m.counter(Counter::Guesses), 0);
        assert_eq!(m.extremum(Extremum::MaxPartitions), None);
        assert_eq!(m.extremum(Extremum::MaxPartitionSize), None);
        assert_eq!(m.outcome(), GameOutcome::Incomplete);

        m.add(Counter::PartitionSteps, 5);
        assert_eq!(m.counter(Counter::PartitionSteps), 5);

        m.inc(Counter::PartitionsCreated);
        assert_eq!(m.counter(Counter::PartitionsCreated), 1);

        m.add(Counter::NeighborVisits, 3);
        assert_eq!(m.counter(Counter::NeighborVisits), 3);

        m.inc(Counter::Guesses);
        assert_eq!(m.counter(Counter::Guesses), 1);

        m.observe(Extremum::MaxPartitions, 3);
        m.observe(Extremum::MaxPartitions, 2);
        assert_eq!(m.extremum(Extremum::MaxPartitions), Some(3));

        m.observe(Extremum::MaxPartitionSize, 5);
        m.observe(Extremum::MaxPartitionSize, 4);
        assert_eq!(m.extremum(Extremum::MaxPartitionSize), Some(5));

        m.set_outcome(GameOutcome::Won);
        assert_eq!(m.outcome(), GameOutcome::Won);
    }

    #[test]
    fn test_metrics_durations_nested_and_display() {
        let mut m = Metrics::default();
        // Zero solve passes should not produce NaN or panic when displayed.
        let zero_disp = format!("{m}");
        assert!(zero_disp.contains("Metrics {"));
        assert!(
            zero_disp.contains("Partitions created           :          0  (    0.000 /solve)")
        );
        assert!(zero_disp.contains("Total time on solve          :        0ns"));
        assert!(zero_disp.contains("  ├─ Basic solve             :        0ns       (0x)"));
        assert!(!zero_disp.contains("NaN"));

        m.inc(Counter::PartitionsCreated);

        let outer = m.start_timer();
        let t_idx = m.start_timer();
        let d_idx = m.record_duration(Activity::Indexing, t_idx);
        let t_des = m.start_timer();
        let d_des = m.record_duration(Activity::Desolve, t_des);
        let t_inf = m.start_timer();
        let d_inf = m.record_duration(Activity::BasicSolveInferences, t_inf);
        m.record_elapsed(Activity::BasicSolve, d_idx + d_des + d_inf);
        let t_part = m.start_timer();
        let d_part = m.record_duration(Activity::Partition, t_part);

        let t_ps = m.start_timer();
        let d_ps = m.record_partition_solve(8, t_ps, 12, true);
        let t_int = m.start_timer();
        let d_int = m.record_partition_solve(8, t_int, 5, false);
        let t_gd = m.start_timer();
        let d_gd = m.record_duration(Activity::GlobalDeduction, t_gd);
        let t_pr = m.start_timer();
        let d_pr = m.record_duration(Activity::ProbabilityCalculation, t_pr);
        let outer_elapsed = outer.elapsed();
        assert!(outer_elapsed >= d_idx + d_des + d_inf + d_part + d_ps + d_int + d_gd + d_pr);

        let basic_total = m.activity(Activity::BasicSolve).total();
        let sub_sum = m.activity(Activity::Indexing).total()
            + m.activity(Activity::Desolve).total()
            + m.activity(Activity::BasicSolveInferences).total();
        assert!((basic_total - sub_sum).abs() < 1e-6);

        let total = m.total_solve_duration().as_nanos() as f64;
        let expected_total = basic_total
            + m.activity(Activity::Partition).total()
            + m.activity(Activity::PartitionSolve).total()
            + m.activity(Activity::GlobalDeduction).total()
            + m.activity(Activity::ProbabilityCalculation).total();
        assert!((total - expected_total).abs() < 1e-6);

        let disp = format!("{m}");
        assert!(disp.contains("Metrics {"));
        assert!(disp.contains("Partitions created           :          1  (    1.000 /solve)"));
        assert!(disp.contains("Partitions solved            :          1"));
        assert!(disp.contains("Partition solve steps        :         17"));
        assert!(disp.contains("Partition solve by size"));
        assert!(disp.contains("size    5..=8:"));
        assert!(disp.contains("    2 solves),"));
        assert!(disp.contains("Neighbor visits              :          0  (    0.000 /solve)"));
        assert!(disp.contains("Total time on solve          :"));
        assert!(disp.contains("  ├─ Basic solve             :"));
        assert!(disp.contains("(1x)"));
        assert!(disp.contains("  │  ├─ Indexing             :"));
        assert!(disp.contains("  │  ├─ Resetting inferences :"));
        assert!(disp.contains("  │  └─ Basic inferences     :"));
        assert!(disp.contains("  ├─ Partitioning            :"));
        assert!(disp.contains("  ├─ Partition solve         :"));
        assert!(disp.contains("(2x)"));
        assert!(disp.contains("  ├─ Global deductions       :"));
        assert!(disp.contains("  └─ Probability calc        :"));
    }

    #[test]
    fn test_partition_size_correlation_and_aggregation() {
        let mut p1 = imp::PartitionSizeProfile::default();
        p1.record(4, Duration::from_micros(1), 2);
        p1.record(10, Duration::from_micros(4), 10);

        let mut p2 = imp::PartitionSizeProfile::default();
        p2.record(20, Duration::from_micros(16), 40);
        p2.record(40, Duration::from_micros(64), 160);

        p1.merge(p2);
        assert_eq!(p1.bucket_count(4), 1);
        assert_eq!(p1.bucket_count(10), 1);
        assert_eq!(p1.bucket_count(20), 1);
        assert_eq!(p1.bucket_count(40), 1);

        let r_lin = p1.linear_correlation().unwrap();
        let r_log = p1.log2_correlation().unwrap();
        assert!(r_lin > 0.90, "expected strong positive r_lin, got {r_lin}");
        assert!(r_log > 0.90, "expected strong positive r_log, got {r_log}");
    }

    #[test]
    fn test_aggregated_metrics_counters_extrema_outcomes_and_durations() {
        let mut agg = AggregatedMetrics::default();
        assert!(agg.is_empty());
        let empty_disp = format!("{agg}");
        assert!(empty_disp.contains("Games                        :          0"));
        assert!(!empty_disp.contains("NaN"));

        let mut m1 = Metrics::default();
        m1.inc(Counter::PartitionsCreated);
        m1.observe(Extremum::MaxPartitions, 2);
        m1.observe(Extremum::MaxPartitionSize, 4);
        m1.add(Counter::NeighborVisits, 2);
        m1.record_elapsed(Activity::BasicSolve, Duration::from_micros(100));
        m1.record_elapsed(Activity::PartitionSolve, Duration::from_micros(50));
        m1.set_outcome(GameOutcome::Won);
        m1.set_difficulty(Some(DifficultyLevel::Pair), 2.5);
        agg.apply_metrics(&m1);
        assert!(!agg.is_empty());

        let mut m2 = Metrics::default();
        m2.observe(Extremum::MaxPartitions, 5);
        m2.observe(Extremum::MaxPartitionSize, 3);
        m2.add(Counter::NeighborVisits, 1);
        m2.inc(Counter::Guesses);
        m2.record_elapsed(Activity::BasicSolve, Duration::from_micros(100));
        m2.record_elapsed(Activity::BasicSolve, Duration::from_micros(100));
        m2.set_outcome(GameOutcome::Lost);
        m2.set_difficulty(Some(DifficultyLevel::Complex), 9.5);
        agg.apply_metrics(&m2);

        assert_eq!(agg.games(), 2);
        assert_eq!(agg.wins(), 1);
        assert_eq!(agg.losses(), 1);
        assert_eq!(agg.peak_level_count(DifficultyLevel::Pair), 1);
        assert_eq!(agg.peak_level_count(DifficultyLevel::Complex), 1);
        assert_eq!(agg.peak_level_count(DifficultyLevel::Basic), 0);
        assert!((agg.difficulty_score_mean() - 6.0).abs() < 1e-9);
        assert!((agg.difficulty_score_max() - 9.5).abs() < 1e-9);

        let mut agg_empty = AggregatedMetrics::default();
        let mut incomplete = Metrics::default();
        incomplete.observe(Extremum::MaxPartitions, 3);
        agg_empty.apply_metrics(&incomplete);
        assert_eq!(agg_empty.wins(), 0);
        assert_eq!(agg_empty.losses(), 0);
        assert_eq!(agg_empty.incomplete(), 1);
        let no_outcome_disp = format!("{agg_empty}");
        assert!(no_outcome_disp.contains("Incomplete                   :          1  (100.0%)"));
        assert!(no_outcome_disp.contains("Max partition size           :        N/A"));

        let empty_profile = imp::PartitionSizeProfile::default();
        assert_eq!(empty_profile.linear_correlation(), None);
        let mut flat = imp::PartitionSizeProfile::default();
        flat.record(65, Duration::from_millis(2), 5);
        flat.record(128, Duration::from_millis(2), 5);
        flat.record(129, Duration::from_millis(2), 5);
        assert_eq!(flat.bucket_count(65), 2);
        assert_eq!(flat.bucket_count(129), 1);
        assert_eq!(flat.linear_correlation(), None);
        let mut empty_merge = imp::PartitionSizeProfile::default();
        empty_merge.merge(flat);
        assert_eq!(empty_merge.bucket_count(129), 1);

        let mut single_m = Metrics::default();
        single_m.record_elapsed(Activity::BasicSolve, Duration::from_secs(2));
        single_m.record_elapsed(Activity::Partition, Duration::from_millis(12));
        single_m.set_outcome(GameOutcome::Won);
        let single_disp = format!("{single_m}");
        assert!(single_disp.contains("Won"));
        assert!(single_disp.contains("12.00ms"));
        assert!(single_disp.contains("2.00s"));

        let disp = format!("{agg}");
        assert!(disp.contains("Metrics {"));
        assert!(disp.contains("Games                        :          2"));
        assert!(disp.contains("Wins                         :          1  ( 50.0%)"));
        assert!(disp.contains("Losses                       :          1  ( 50.0%)"));
        assert!(disp.contains("No guess games               :      50.0%"));
        assert!(disp.contains("Difficulty score             :     6.000 +/- "));
        assert!(disp.contains("  Peak Pair                  :          1  ( 50.0%)"));
        assert!(disp.contains("  Peak Complex               :          1  ( 50.0%)"));
        assert!(disp.contains("Max simultaneous partitions  :     3.500 +/- "));
        assert!(disp.contains("Max partition size           :     3.500 +/- "));
        assert!(disp.contains("Partitions created           :     0.500 +/- "));
        assert!(disp.contains("Neighbor visits              :     1.500 +/- "));
        assert!(disp.contains("Guesses                      :     0.500 +/- "));
        assert!(disp.contains("Total time on solve          :  175.00µs +/- "));
        assert!(disp.contains("  ├─ Basic solve             :  150.00µs +/- "));
        assert!(disp.contains("(1.50x) (min/max:  100.00µs /  200.00µs)"));
    }

    #[test]
    fn test_metrics_difficulty_level_and_score_sync() {
        use crate::MineField;
        let mut field = MineField::from_spec("1.1\n...\n@1@");
        assert_eq!(field.metrics().peak_difficulty_level(), None);
        assert_eq!(field.metrics().difficulty_score(), 0.0);

        field.solve();
        assert_eq!(
            field.metrics().peak_difficulty_level(),
            field.inference_stats().peak_level()
        );
        assert!(field.metrics().peak_difficulty_level().is_some());
        assert!(
            (field.metrics().difficulty_score() - field.inference_stats().difficulty_score(7))
                .abs()
                < 1e-9
        );

        let disp = format!("{}", field.metrics());
        assert!(disp.contains("Peak difficulty              :"));
        assert!(disp.contains("Difficulty score             :"));
    }
}
