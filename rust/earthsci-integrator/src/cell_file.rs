//! The values of a lifted plan's cells read from a NetCDF file: parameters
//! before each macro step, as [`LiftedSpec::forward_with`] asks for them, and
//! what the cells start from. The file is read through EarthSciIO's reader,
//! which has none for WebAssembly: a host there writes the values itself.
//!
//! A variable has the name of the state or parameter it holds. Its dimensions
//! are the record dimension, the lift axes with the first one last (fastest),
//! and the variable's own, in the order it declares them; one that is the same
//! for every cell leaves the lift axes out.

use crate::lifted::{LiftedSpec, StepCells, StepInputs};
use crate::{Error, Scalar};
use earthsciio::format::{ArrayData, AxisSelect, NativeField, NetcdfReader, Reader};
use earthsciio::format::{Records, Selection};
use serde_json::{Map, Value};
use std::collections::BTreeMap;
use std::ops::Range;
use std::path::{Path, PathBuf};

/// A file of values of a lift's cells.
#[derive(Debug, Clone)]
pub struct CellFile {
    path: PathBuf,
    /// The record dimension, and its length.
    record: (String, usize),
    /// The file's dimension of each lift axis, and its extent.
    axes: Vec<(String, usize)>,
}

/// One variable at one record over a range of rows of the last lift axis.
struct Slab {
    /// Column-major over the variable's own dimensions, cell after cell, or
    /// once for every cell.
    values: Vec<f64>,
    per_cell: bool,
    own: Vec<usize>,
}

impl CellFile {
    /// The file at `path` for the cells of `spec`. `record` names its record
    /// dimension, and `axes` its dimension for each lift axis, in the order of
    /// the lift. A dimension with another extent than its axis is refused.
    pub fn open<T: Scalar>(
        path: &Path,
        record: &str,
        axes: &[String],
        spec: &LiftedSpec<T>,
    ) -> Result<Self, Error> {
        let bad = |m: String| Error::Config(format!("{}: {m}", path.display()));
        let length = |dim: &str| match NetcdfReader::new().dim_length(path, dim) {
            Ok(Some(n)) => Ok(n),
            Ok(None) => Err(bad(format!("no dimension {dim}"))),
            Err(e) => Err(bad(e.to_string())),
        };
        if axes.len() != spec.axes().len() {
            return Err(bad(format!(
                "{} dimensions for the {} lift axes",
                axes.len(),
                spec.axes().len()
            )));
        }
        let axes = axes.iter().zip(spec.axes()).map(|(dim, axis)| {
            let n = length(dim)?;
            if n != axis.size {
                return Err(bad(format!(
                    "the dimension {dim} has {n} elements, and the lift axis {} {}",
                    axis.index_set, axis.size
                )));
            }
            Ok((dim.clone(), n))
        });
        Ok(CellFile {
            path: path.to_path_buf(),
            axes: axes.collect::<Result<_, _>>()?,
            record: (record.to_string(), length(record)?),
        })
    }

    /// The number of records.
    pub fn records(&self) -> usize {
        self.record.1
    }

    /// The number of cells in a row of the last lift axis.
    fn row(&self) -> usize {
        let (_, inner) = self.axes.split_last().expect("a lift axis");
        inner.iter().map(|(_, n)| n).product()
    }

    /// The variables `names` at `record`, for the cells of the rows `rows`.
    fn read(
        &self,
        names: &[String],
        record: usize,
        rows: &Range<usize>,
    ) -> Result<Vec<Slab>, String> {
        let (last, _) = self.axes.last().expect("a lift axis");
        let rows_of = AxisSelect::Range {
            start: rows.start,
            stop: rows.end,
            step: 1,
        };
        let reader = NetcdfReader::new();
        let read = |select| {
            let record = Records::new(self.record.0.clone(), vec![record]);
            let read = reader.read_native_records(&self.path, names, &select, Some(&record));
            read.map_err(|e| format!("{}: {e}", self.path.display()))
        };
        let some = Selection::Named(BTreeMap::from([(last.clone(), rows_of)]));
        let mut data = read(some)?;
        names
            .iter()
            .map(|name| {
                let field = data.variables.remove(name).ok_or("named twice".to_string());
                field
                    .and_then(|f| self.slab(f, rows.len()))
                    .map_err(|m| format!("{}: {name}: {m}", self.path.display()))
            })
            .collect()
    }

    fn slab(&self, field: NativeField, rows: usize) -> Result<Slab, String> {
        let ArrayData::F64(data) = field.data else {
            return Err("not of a floating-point type".into());
        };
        if let Some(x) = data.iter().find(|x| x.is_nan()) {
            return Err(format!("holds a missing value ({x})"));
        }
        let mut dims = &field.dims[..];
        let mut shape = &field.shape[..];
        if dims.first() == Some(&self.record.0) {
            (dims, shape) = (&dims[1..], &shape[1..]);
        }
        let lift: Vec<&String> = self.axes.iter().rev().map(|(d, _)| d).collect();
        let per_cell = dims.len() >= lift.len() && dims.iter().zip(&lift).all(|(a, b)| a == *b);
        if per_cell {
            (dims, shape) = (&dims[lift.len()..], &shape[lift.len()..]);
        }
        if let Some(d) = dims
            .iter()
            .find(|d| **d == self.record.0 || lift.contains(d))
        {
            return Err(format!(
                "its dimensions are {:?}; {d} belongs in the order {}, {lift:?}, then its own",
                field.dims, self.record.0
            ));
        }
        let n: usize = shape.iter().product();
        let cells = if per_cell { rows * self.row() } else { 1 };
        let mut values = data;
        if shape.len() > 1 {
            // The file's last dimension is the fastest, and the runtime's first.
            let from: Vec<usize> = (0..n)
                .map(|mut e| {
                    shape.iter().fold(0, |at, len| {
                        let i = e % len;
                        e /= len;
                        at * len + i
                    })
                })
                .collect();
            let cell = |c: usize| from.iter().map(move |i| c * n + i);
            values = (0..cells).flat_map(cell).map(|i| values[i]).collect();
        }
        Ok(Slab {
            values,
            per_cell,
            own: shape.to_vec(),
        })
    }

    /// The source of the parameters `names` ([`LiftedSpec::step_inputs`] of the
    /// same names) for a run of `spec`, whose first macro step takes the record
    /// `first`.
    pub fn steps<T: Scalar>(
        self,
        spec: &LiftedSpec<T>,
        names: &[String],
        first: usize,
    ) -> Result<CellSteps, Error> {
        let inputs = spec.step_inputs(names)?;
        let (steps, records) = (spec.steps(), self.records());
        if first + steps > records {
            return Err(Error::Config(format!(
                "{}: {steps} steps from record {first} on, and it has {records} records",
                self.path.display()
            )));
        }
        Ok(CellSteps {
            file: self,
            names: names.to_vec(),
            inputs,
            first,
            held: None,
        })
    }
}

/// Variables of a file at one record.
#[derive(Debug, Clone)]
pub struct Start {
    pub file: CellFile,
    pub names: Vec<String>,
    pub record: usize,
}

/// Starts every cell of `spec` from the variables of `parts`, as
/// [`LiftedSpec::set`] does. A variable without a record dimension is the same
/// at every record.
pub fn start<T: Scalar>(spec: &mut LiftedSpec<T>, parts: &[Start]) -> Result<(), Error> {
    let Some(part) = parts.first() else {
        return Ok(());
    };
    let row = part.file.row();
    for y in 0..spec.cells() / row {
        let read = |p: &Start| p.file.read(&p.names, p.record, &(y..y + 1));
        let slabs: Vec<Vec<Slab>> = parts
            .iter()
            .map(read)
            .collect::<Result<_, _>>()
            .map_err(Error::Config)?;
        for x in 0..row {
            let mut values = Map::new();
            for (part, slabs) in parts.iter().zip(&slabs) {
                for (name, s) in part.names.iter().zip(slabs) {
                    let value = nested(s.cell(x), &s.own, 0, 1);
                    if values.insert(name.clone(), value).is_some() {
                        return Err(Error::Config(format!("{name}: given by two files")));
                    }
                }
            }
            spec.set(y * row + x, &values)?;
        }
    }
    Ok(())
}

impl Slab {
    /// The values of the cell `c` of its rows.
    fn cell(&self, c: usize) -> &[f64] {
        let n: usize = self.own.iter().product();
        if self.per_cell {
            &self.values[c * n..][..n]
        } else {
            &self.values
        }
    }
}

/// Column-major `values` as nested arrays with the first index outermost.
fn nested(values: &[f64], shape: &[usize], at: usize, stride: usize) -> Value {
    match shape.split_first() {
        None => values[at].into(),
        Some((n, rest)) => (0..*n)
            .map(|i| nested(values, rest, at + i * stride, stride * n))
            .collect(),
    }
}

/// The parameters of a run's cells at each macro step, from a [`CellFile`].
pub struct CellSteps {
    file: CellFile,
    names: Vec<String>,
    inputs: StepInputs,
    first: usize,
    /// The rows last read, and the macro step they are of.
    held: Option<(usize, Range<usize>, Vec<Slab>)>,
}

impl CellSteps {
    pub fn inputs(&self) -> &StepInputs {
        &self.inputs
    }

    /// What [`LiftedSpec::forward_with`] calls. It reads the whole rows of the
    /// last lift axis in which the cells lie, and keeps them until it is asked
    /// for others.
    pub fn fill(&mut self, at: &StepCells, values: &mut [f64]) -> Result<(), String> {
        let row = self.file.row();
        let rows = at.cells.start / row..at.cells.end.div_ceil(row);
        let held = self.held.as_ref().is_some_and(|(step, have, _)| {
            *step == at.step && have.start <= rows.start && rows.end <= have.end
        });
        if !held {
            self.held = None;
            let slabs = self.file.read(&self.names, self.first + at.step, &rows)?;
            for ((name, slab), n) in self.names.iter().zip(&slabs).zip(self.inputs.lens()) {
                let len = slab.own.iter().product::<usize>();
                if len != n {
                    return Err(format!("{name}: {len} values for {n} elements"));
                }
            }
            self.held = Some((at.step, rows, slabs));
        }
        let (_, rows, slabs) = self.held.as_ref().expect("the rows were read");
        let cells = at
            .cells
            .clone()
            .zip(values.chunks_exact_mut(self.inputs.width()));
        for (c, mut out) in cells {
            for slab in slabs {
                let from = slab.cell(c - rows.start * row);
                let (to, rest) = out.split_at_mut(from.len());
                to.copy_from_slice(from);
                out = rest;
            }
        }
        Ok(())
    }
}
