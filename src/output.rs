//! Write one complete JSON object at a time. Only the open run for each
//! profile is retained, even when different profiles change at different rates.

use std::{
    collections::{BTreeMap, BTreeSet},
    io::{self, BufWriter, Stdout, Write},
};

use anyhow::{ensure, Result};
use serde::Serialize;
use serde_json::Value;

use crate::Outcome;

#[derive(Default, Serialize)]
struct Batch {
    hashes: BTreeMap<&'static str, Value>,
    #[serde(skip_serializing_if = "BTreeMap::is_empty")]
    errors: BTreeMap<&'static str, String>,
}

#[derive(Clone, Copy, PartialEq, Eq, Serialize)]
pub struct Size {
    pub width: usize,
    pub height: usize,
}

#[derive(Clone, Copy, Serialize)]
pub struct Position {
    pub frame: u64,
    pub time_us: i64,
}

#[derive(PartialEq, Serialize)]
#[serde(rename_all = "snake_case")]
enum Entry {
    Hash(Value),
    Error(String),
}

#[derive(Serialize)]
struct Run {
    algorithm: &'static str,
    #[serde(flatten)]
    size: Size,
    first_frame: u64,
    last_frame: u64,
    first_time_us: i64,
    last_time_us: i64,
    #[serde(flatten)]
    entry: Entry,
}

#[derive(Default)]
pub struct Ranges(BTreeMap<&'static str, Run>);

pub struct Output {
    writer: BufWriter<Stdout>,
    failures: BTreeSet<&'static str>,
}

impl Output {
    pub fn new() -> Self {
        Self {
            writer: BufWriter::new(io::stdout()),
            failures: BTreeSet::new(),
        }
    }

    fn line(&mut self, value: impl Serialize) -> Result<()> {
        serde_json::to_writer(&mut self.writer, &value)?;
        self.writer.write_all(b"\n")?;
        self.writer.flush()?;
        Ok(())
    }

    pub fn batch(
        &mut self,
        kind: &str,
        size: Option<Size>,
        position: Option<Position>,
        outcomes: Vec<Outcome>,
    ) -> Result<()> {
        #[derive(Serialize)]
        struct Record<'a> {
            #[serde(rename = "type")]
            kind: &'a str,
            #[serde(flatten)]
            size: Option<Size>,
            #[serde(flatten)]
            position: Option<Position>,
            #[serde(flatten)]
            batch: Batch,
        }

        let mut batch = Batch::default();
        for (name, outcome) in outcomes {
            match outcome {
                Ok(value) => {
                    batch.hashes.insert(name, value);
                }
                Err(error) => {
                    self.failures.insert(name);
                    batch.errors.insert(name, format!("{error:#}"));
                }
            }
        }
        self.line(Record {
            kind,
            size,
            position,
            batch,
        })
    }

    fn range(&mut self, run: Run) -> Result<()> {
        #[derive(Serialize)]
        #[serde(tag = "type", rename_all = "lowercase")]
        enum Record {
            Range(Run),
        }
        self.line(Record::Range(run))
    }

    pub fn finish(self) -> Result<()> {
        ensure!(
            self.failures.is_empty(),
            "some profiles failed ({}), see the JSON output for details",
            self.failures.into_iter().collect::<Vec<_>>().join(", ")
        );
        Ok(())
    }
}

impl Ranges {
    pub fn push(
        &mut self,
        output: &mut Output,
        size: Size,
        at: Position,
        outcomes: Vec<Outcome>,
    ) -> Result<()> {
        for (algorithm, result) in outcomes {
            let entry = match result {
                Ok(value) => Entry::Hash(value),
                Err(error) => {
                    output.failures.insert(algorithm);
                    Entry::Error(format!("{error:#}"))
                }
            };
            if let Some(run) = self.0.get_mut(algorithm) {
                if run.entry == entry && run.size == size && run.last_frame + 1 == at.frame {
                    run.last_frame = at.frame;
                    run.last_time_us = at.time_us;
                    continue;
                }
            }
            let run = Run {
                algorithm,
                size,
                entry,
                first_frame: at.frame,
                last_frame: at.frame,
                first_time_us: at.time_us,
                last_time_us: at.time_us,
            };
            if let Some(previous) = self.0.insert(algorithm, run) {
                output.range(previous)?;
            }
        }
        Ok(())
    }

    pub fn finish(self, output: &mut Output) -> Result<()> {
        for run in self.0.into_values() {
            output.range(run)?;
        }
        Ok(())
    }
}
