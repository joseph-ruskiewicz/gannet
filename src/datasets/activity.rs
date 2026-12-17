//! UCI smartphone activity windows. See [`super::UCI_ATTRIBUTION`].
use std::path::Path;

/// Original UCI partition by person.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Split {
    /// 21 participants.
    Train,
    /// Nine held-out participants.
    Test,
}

/// One row per 2.56-second X-axis body acceleration window at 50 Hz.
#[derive(Debug, Clone, PartialEq)]
pub struct ActivityDataset {
    /// Samples in units of gravity.
    pub x: Vec<Vec<f64>>,
    /// Zero-based class per window.
    pub y: Vec<usize>,
    /// Original subject IDs.
    pub subjects: Vec<usize>,
    /// Activity names in class order.
    pub class_names: &'static [&'static str],
}

fn parse<'a>(
    rows: impl Iterator<Item = (&'a str, &'a str, &'a str)>,
) -> Result<ActivityDataset, String> {
    let mut d = ActivityDataset {
        x: vec![],
        y: vec![],
        subjects: vec![],
        class_names: &[
            "walking",
            "walking_upstairs",
            "walking_downstairs",
            "sitting",
            "standing",
            "laying",
        ],
    };
    for (i, (subject, label, signal)) in rows.enumerate() {
        let bad = || format!("invalid HAR window on row {}", i + 1);
        let id = subject.trim().parse::<usize>().map_err(|_| bad())?;
        let class = label.trim().parse::<usize>().map_err(|_| bad())?;
        let samples = signal
            .split_whitespace()
            .map(str::parse::<f64>)
            .collect::<Result<Vec<_>, _>>()
            .map_err(|_| bad())?;
        if !(1..=30).contains(&id)
            || !(1..=6).contains(&class)
            || samples.len() != 128
            || samples.iter().any(|x| !x.is_finite())
        {
            return Err(bad());
        }
        d.x.push(samples);
        d.y.push(class - 1);
        d.subjects.push(id);
    }
    Ok(d)
}

/// Balanced offline sample with one window per subject and activity.
pub fn human_activity(split: Split) -> ActivityDataset {
    let data = match split {
        Split::Train => include_str!("data/har_train.txt"),
        Split::Test => include_str!("data/har_test.txt"),
    };
    parse(data.lines().filter(|l| !l.starts_with('#')).map(|line| {
        let mut fields = line.splitn(3, ' ');
        (
            fields.next().unwrap(),
            fields.next().unwrap(),
            fields.next().unwrap(),
        )
    }))
    .expect("valid bundled activity windows")
}

/// Read all X-axis body acceleration windows from the extracted UCI HAR Dataset directory.
pub fn human_activity_from(
    root: impl AsRef<Path>,
    split: Split,
) -> Result<ActivityDataset, String> {
    let (part, n) = match split {
        Split::Train => ("train", 7352),
        Split::Test => ("test", 2947),
    };
    let read = |key: &str| {
        let file = root.as_ref().join(part).join(format!("{key}_{part}.txt"));
        std::fs::read_to_string(&file).map_err(|e| format!("{}: {e}", file.display()))
    };
    let subjects = read("subject")?;
    let labels = read("y")?;
    let signals = read("Inertial Signals/body_acc_x")?;
    if [&subjects, &labels, &signals]
        .iter()
        .any(|s| s.lines().count() != n)
    {
        return Err(format!("expected {n} rows per HAR {part} file"));
    }
    parse(
        subjects
            .lines()
            .zip(labels.lines())
            .zip(signals.lines())
            .map(|((s, y), x)| (s, y, x)),
    )
}
