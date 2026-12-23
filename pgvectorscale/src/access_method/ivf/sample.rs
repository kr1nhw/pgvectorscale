//! Storage for the k-means training sample.
//!
//! The sample must not be sized by "whatever the code felt like".  At 1024
//! dimensions a 30 000-vector reservoir is ~120 MB of heap — more than a small
//! compute instance has to spare, which is how an index build got OOM-killed at
//! a 512 Mi pod limit while the client only saw `unexpected EOF`.
//!
//! Two rules replace the fixed size:
//!
//! * **capacity** comes from the list count ([`training_sample_size`]): points
//!   per centroid is what determines centroid quality, not an absolute total;
//! * **placement** comes from `maintenance_work_mem`: the sample lives in a flat
//!   buffer while it fits the build's training budget
//!   ([`training_budget_bytes`]) and is streamed through a PostgreSQL temp file
//!   (`BufFile`) beyond that, so the build's heap no longer grows with the table
//!   or with the sample.
//!
//! The reservoir is a single-pass Algorithm R (uniform sample of the rows the
//! build scans), and every consumer reads it through [`VectorSource`], so the
//! k-means code has one implementation for both placements.
//!
//! [`training_sample_size`]: crate::access_method::ivf::centroid::training_sample_size
//! [`training_budget_bytes`]: crate::access_method::build::training_budget_bytes

use std::os::raw::c_int;

use pgrx::prelude::*;
use rand::rngs::SmallRng;
use rand::{Rng, SeedableRng};

/// `SEEK_SET` from `<stdio.h>`: POSIX pins it to 0 on every supported platform.
/// pgrx's bindings do not export the macro.
const SEEK_SET: c_int = 0;

/// A row-oriented, read-only view of a training sample.
///
/// Rows are handed out in chunks so the file-backed implementation can read
/// sequentially and the caller can reuse one scratch buffer: a training pass is
/// a single sweep over the sample, and there can be many of them.
pub trait VectorSource {
    /// Number of rows in the sample.
    fn len(&self) -> usize;

    /// Values per row.
    fn dim(&self) -> usize;

    fn is_empty(&self) -> bool {
        self.len() == 0
    }

    /// Copy up to `max_rows` rows starting at `start` into `out`.
    ///
    /// `out` is resized to `visited * dim`; returns the number of rows copied
    /// (0 at end of sample).  `out` is reused across calls by design — see the
    /// trait docs.
    fn read_chunk(&mut self, start: usize, max_rows: usize, out: &mut Vec<f32>) -> usize;

    /// Give PostgreSQL a chance to cancel the build.
    ///
    /// Training is a long pure-Rust loop that never reaches the executor, so a
    /// `pg_cancel_backend` is otherwise ignored until the whole build finishes
    /// (an observed 57-minute build that `pg_terminate_backend` could not stop).
    /// The default is a no-op because a `SliceSource` can also be a unit test,
    /// where there is no backend to service the request.
    fn check_interrupts(&self) {}
}

/// A sample held in one flat allocation (`len * dim` values).
pub struct RamSample {
    dim: usize,
    rows: Vec<f32>,
}

impl RamSample {
    fn new(dim: usize, capacity: usize) -> Self {
        Self {
            dim,
            rows: Vec::with_capacity(capacity * dim),
        }
    }
}

impl VectorSource for RamSample {
    fn len(&self) -> usize {
        if self.dim == 0 {
            0
        } else {
            self.rows.len() / self.dim
        }
    }

    fn dim(&self) -> usize {
        self.dim
    }

    fn read_chunk(&mut self, start: usize, max_rows: usize, out: &mut Vec<f32>) -> usize {
        let len = self.len();
        if start >= len || max_rows == 0 {
            out.clear();
            return 0;
        }
        let rows = max_rows.min(len - start);
        let values = rows * self.dim;
        let from = start * self.dim;
        out.clear();
        out.extend_from_slice(&self.rows[from..from + values]);
        rows
    }
}

/// A sample streamed through a PostgreSQL temp file.
///
/// The file is created with `BufFileCreateTemp(false)`, so PostgreSQL removes it
/// at the end of the transaction (and on error) even if this value is leaked by
/// a longjmp; `Drop` closes it earlier so the temp space is released as soon as
/// training is done.
pub struct FileSample {
    dim: usize,
    rows: usize,
    file: *mut pg_sys::BufFile,
    /// Read buffer, `chunk_rows * dim` values.
    #[allow(dead_code)] // allocated for the reader path but not yet wired in
    scratch: Vec<f32>,
}

// SAFETY: the BufFile pointer is only used from the backend that created it and
// `FileSample` is neither Send nor Sync in practice; the marker documents that
// no cross-thread use is intended (the build is single-threaded here).
unsafe impl Send for FileSample {}

impl FileSample {
    fn row_bytes(&self) -> usize {
        self.dim * std::mem::size_of::<f32>()
    }
}

impl Drop for FileSample {
    fn drop(&mut self) {
        if !self.file.is_null() {
            unsafe { pg_sys::BufFileClose(self.file) };
            self.file = std::ptr::null_mut();
        }
    }
}

impl VectorSource for FileSample {
    fn len(&self) -> usize {
        self.rows
    }

    fn dim(&self) -> usize {
        self.dim
    }

    fn read_chunk(&mut self, start: usize, max_rows: usize, out: &mut Vec<f32>) -> usize {
        if start >= self.rows || max_rows == 0 {
            out.clear();
            return 0;
        }
        let rows = max_rows.min(self.rows - start);
        let values = rows * self.dim;
        out.resize(values, 0.0);
        // Reaching the chunk means one seek, then a sequential read per sweep.
        let offset = (start * self.row_bytes()) as pg_sys::off_t;
        let sought = unsafe { pg_sys::BufFileSeek(self.file, 0, offset, SEEK_SET) };
        if sought != 0 {
            error!("ivf: seeking in the training-sample temp file failed");
        }
        let mut done = 0usize;
        let total = values * std::mem::size_of::<f32>();
        // `BufFileRead` may return a short read; loop until the chunk is in.
        while done < total {
            let read = unsafe {
                pg_sys::BufFileRead(
                    self.file,
                    out.as_mut_ptr().cast::<u8>().add(done).cast(),
                    total - done,
                )
            };
            if read == 0 {
                error!("ivf: training-sample temp file ended early");
            }
            done += read;
        }
        rows
    }
}

/// A source over rows the caller already holds (`Vec<Vec<f32>>`).
///
/// Used by the in-memory API and by the unit tests, so the k-means code has a
/// single implementation.
pub struct SliceSource<'a> {
    rows: &'a [Vec<f32>],
    dim: usize,
}

impl<'a> SliceSource<'a> {
    pub fn new(rows: &'a [Vec<f32>]) -> Self {
        let dim = rows.first().map(|r| r.len()).unwrap_or(0);
        Self { rows, dim }
    }
}

impl VectorSource for SliceSource<'_> {
    fn len(&self) -> usize {
        self.rows.len()
    }

    fn dim(&self) -> usize {
        self.dim
    }

    fn read_chunk(&mut self, start: usize, max_rows: usize, out: &mut Vec<f32>) -> usize {
        if start >= self.rows.len() || max_rows == 0 {
            out.clear();
            return 0;
        }
        let rows = max_rows.min(self.rows.len() - start);
        out.clear();
        out.reserve(rows * self.dim);
        for row in &self.rows[start..start + rows] {
            out.extend_from_slice(row);
        }
        rows
    }
}

/// Where a finished reservoir lives.
pub enum Sample {
    Ram(RamSample),
    File(FileSample),
}

impl VectorSource for Sample {
    fn check_interrupts(&self) {
        pgrx::check_for_interrupts!();
    }

    fn len(&self) -> usize {
        match self {
            Sample::Ram(s) => s.len(),
            Sample::File(s) => s.len(),
        }
    }

    fn dim(&self) -> usize {
        match self {
            Sample::Ram(s) => s.dim(),
            Sample::File(s) => s.dim(),
        }
    }

    fn read_chunk(&mut self, start: usize, max_rows: usize, out: &mut Vec<f32>) -> usize {
        match self {
            Sample::Ram(s) => s.read_chunk(start, max_rows, out),
            Sample::File(s) => s.read_chunk(start, max_rows, out),
        }
    }
}

impl Sample {
    /// Whether this sample is streamed through a temp file.
    pub fn is_file_backed(&self) -> bool {
        matches!(self, Sample::File(_))
    }
}

/// A single-pass uniform reservoir over the rows a build scans.
///
/// The capacity is chosen by the caller (see
/// [`training_sample_size`](crate::access_method::ivf::centroid::training_sample_size));
/// `maintenance_work_mem` decides where it lives.  The reservoir starts in
/// memory with as many rows as the build's training budget can hold and
/// **migrates to a temp file the first time it would exceed that**, so a table
/// smaller than the budget never touches disk and a larger one never allocates
/// more than the budget.
pub struct Reservoir {
    dim: usize,
    /// Logical capacity (`>= ram_rows`).
    capacity: usize,
    /// Rows that fit in the training budget without spilling.
    ram_rows: usize,
    seen: u64,
    rng: SmallRng,
    storage: Storage,
}

/// What to do with an incoming row.
enum Push {
    /// Still filling: append.
    Append,
    /// Replace this slot.
    Replace(usize),
    /// Keep the current sample.
    Skip,
}

enum Storage {
    Ram(RamSample),
    /// `rows` is the number of slots filled so far.
    File {
        file: *mut pg_sys::BufFile,
        rows: usize,
    },
}

impl Reservoir {
    /// Create a reservoir for `capacity` rows of `dim` values.
    ///
    /// `budget_bytes` is the build's training budget (derived from
    /// `maintenance_work_mem`); when the sample does not fit it is streamed
    /// through a PostgreSQL temp file instead of being allocated.
    pub fn new(dim: usize, capacity: usize, budget_bytes: usize, seed: u64) -> Self {
        let capacity = capacity.max(1);
        let row_bytes = dim.max(1) * std::mem::size_of::<f32>();
        // Rows the budget can hold; at least one so a tiny budget still works.
        let ram_rows = (budget_bytes / row_bytes).clamp(1, capacity);
        let storage = if dim == 0 {
            Storage::Ram(RamSample::new(0, 0))
        } else {
            Storage::Ram(RamSample::new(dim, ram_rows))
        };
        Self {
            dim,
            capacity,
            ram_rows,
            seen: 0,
            rng: SmallRng::seed_from_u64(seed),
            storage,
        }
    }

    /// Rows held in memory before the sample spills to a temp file.
    pub fn ram_rows(&self) -> usize {
        self.ram_rows
    }

    /// Move the sample so far into a temp file (called when it outgrows the
    /// training budget).
    fn migrate_to_file(&mut self) {
        let Storage::Ram(sample) = &mut self.storage else {
            return;
        };
        let file = unsafe { pg_sys::BufFileCreateTemp(false) };
        if file.is_null() {
            error!("ivf: could not create the training-sample temp file");
        }
        if !sample.rows.is_empty() {
            let bytes = sample.rows.len() * std::mem::size_of::<f32>();
            unsafe { pg_sys::BufFileWrite(file, sample.rows.as_ptr().cast(), bytes) };
        }
        let rows = sample.len();
        // Free the in-memory rows as soon as the temp file owns them.
        sample.rows = Vec::new();
        self.storage = Storage::File { file, rows };
    }

    /// Number of rows held (≤ capacity).
    pub fn len(&self) -> usize {
        match &self.storage {
            Storage::Ram(s) => s.len(),
            Storage::File { rows, .. } => *rows,
        }
    }

    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }

    /// Configured capacity.
    pub fn capacity(&self) -> usize {
        self.capacity
    }

    /// Whether the sample is being streamed through a temp file.
    pub fn is_file_backed(&self) -> bool {
        matches!(self.storage, Storage::File { .. })
    }

    /// Bytes the sample occupies (heap or temp space).
    pub fn size_bytes(&self) -> usize {
        self.capacity.saturating_mul(self.dim).saturating_mul(4)
    }

    /// Offer one row to the reservoir (Algorithm R).
    ///
    /// Rows are kept uniformly: the first `capacity` rows are stored, and each
    /// later row replaces a uniformly chosen slot with probability
    /// `capacity / seen`.
    pub fn push(&mut self, row: &[f32]) {
        let index = self.seen;
        self.seen += 1;
        if self.dim == 0 || row.len() != self.dim {
            return;
        }
        // Past the in-memory budget the sample moves to a temp file, so a large
        // training sample costs disk instead of heap.
        if index < self.capacity as u64
            && index as usize >= self.ram_rows
            && matches!(self.storage, Storage::Ram(_))
        {
            self.migrate_to_file();
        }

        // Filling the reservoir is a plain append; past the capacity a row either
        // replaces a uniformly chosen slot or is dropped.  Decide that before
        // borrowing the storage, so the draw does not need `self` while storage
        // is borrowed.
        let action = if index < self.capacity as u64 {
            Push::Append
        } else {
            match self.draw_slot(index as usize) {
                Some(slot) => Push::Replace(slot),
                None => Push::Skip,
            }
        };
        let bytes = self.dim * std::mem::size_of::<f32>();

        match &mut self.storage {
            Storage::Ram(sample) => match action {
                Push::Append => sample.rows.extend_from_slice(row),
                Push::Replace(slot) => {
                    let at = slot * self.dim;
                    sample.rows[at..at + self.dim].copy_from_slice(row);
                }
                Push::Skip => {}
            },
            Storage::File { file, rows } => match action {
                Push::Append => {
                    // Rows arrive in order while filling: append sequentially.
                    unsafe { pg_sys::BufFileWrite(*file, row.as_ptr().cast(), bytes) };
                    *rows += 1;
                }
                Push::Replace(slot) => {
                    let offset = (slot * bytes) as pg_sys::off_t;
                    if unsafe { pg_sys::BufFileSeek(*file, 0, offset, SEEK_SET) } != 0 {
                        error!("ivf: seeking in the training-sample temp file failed");
                    }
                    unsafe { pg_sys::BufFileWrite(*file, row.as_ptr().cast(), bytes) };
                }
                Push::Skip => {}
            },
        }
    }

    /// `Some(slot)` when this row replaces an existing one.
    fn draw_slot(&mut self, index: usize) -> Option<usize> {
        let j = self.rng.gen_range(0..=index);
        (j < self.capacity).then_some(j)
    }

    /// Finish sampling and hand the sample to the k-means code.
    pub fn finish(self) -> Sample {
        match self.storage {
            Storage::Ram(sample) => Sample::Ram(sample),
            Storage::File { file, rows } => Sample::File(FileSample {
                dim: self.dim,
                rows,
                file,
                scratch: Vec::new(),
            }),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The reservoir must keep a uniform `capacity`-sized sample: every row it
    /// retains comes from the input, and the retained set differs once the input
    /// grows past the capacity.
    #[test]
    fn reservoir_keeps_capacity_rows_from_the_input() {
        let dim = 4usize;
        let capacity = 16usize;
        let mut reservoir = Reservoir::new(dim, capacity, usize::MAX, 7);
        let rows: Vec<Vec<f32>> = (0..500u32)
            .map(|i| vec![i as f32, i as f32 + 0.5, -(i as f32), 0.0])
            .collect();
        for row in &rows {
            reservoir.push(row);
        }
        assert!(!reservoir.is_file_backed());
        assert_eq!(reservoir.len(), capacity);

        let mut sample = reservoir.finish();
        let mut buf = Vec::new();
        let mut kept = Vec::new();
        let mut start = 0usize;
        while sample.read_chunk(start, 5, &mut buf) > 0 {
            kept.extend(buf.chunks(dim).map(|r| r[0]));
            start += buf.len() / dim;
        }
        assert_eq!(kept.len(), capacity);
        for value in &kept {
            assert!(
                rows.iter().any(|r| r[0] == *value),
                "sample row {value} is not from the input"
            );
        }
        // Rows past the capacity must have replaced some of the first ones.
        assert!(
            kept.iter().any(|value| *value >= capacity as f32),
            "no row past the capacity was retained: {kept:?}"
        );
    }

    /// A sample smaller than the capacity keeps every row, in order.
    #[test]
    fn reservoir_keeps_every_small_row() {
        let dim = 2usize;
        let mut reservoir = Reservoir::new(dim, 100, usize::MAX, 11);
        for i in 0..10u32 {
            reservoir.push(&[i as f32, i as f32]);
        }
        assert_eq!(reservoir.len(), 10);
        let mut sample = reservoir.finish();
        let mut buf = Vec::new();
        assert_eq!(sample.read_chunk(0, 100, &mut buf), 10);
        assert_eq!(buf.len(), 20);
        assert_eq!(buf[0], 0.0);
        assert_eq!(buf[18], 9.0);
    }

    /// A source over rows the caller owns must report the same shape.
    #[test]
    fn slice_source_reads_rows_in_chunks() {
        let rows: Vec<Vec<f32>> = (0..7u32).map(|i| vec![i as f32; 3]).collect();
        let mut source = SliceSource::new(&rows);
        assert_eq!(source.len(), 7);
        assert_eq!(source.dim(), 3);
        let mut buf = Vec::new();
        assert_eq!(source.read_chunk(0, 4, &mut buf), 4);
        assert_eq!(buf.len(), 12);
        assert_eq!(buf[11], 3.0);
        assert_eq!(source.read_chunk(4, 4, &mut buf), 3);
        assert_eq!(buf.len(), 9);
        assert_eq!(source.read_chunk(7, 4, &mut buf), 0);
        assert!(buf.is_empty());
    }
}
