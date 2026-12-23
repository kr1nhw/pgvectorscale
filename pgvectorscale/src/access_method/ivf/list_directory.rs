//! IVF list directory management.
//!
//! The list directory (Page 1) stores metadata for each inverted list including
//! pointers to entry pages and tuple counts.

use pgrx::pg_sys::BlockNumber;
use pgrx::*;
use pgvectorscale_derive::{Readable, Writeable};
use rkyv::{Archive, Deserialize, Serialize};

use crate::access_method::ivf::segment::IvfListHeader;
use crate::access_method::node::{ReadableNode, WriteableNode};
use crate::util::chain::{ChainItemReader, ChainTapeWriter};
use crate::util::page::PageType;
use crate::util::*;

#[allow(dead_code)] // standalone-layout constant; embedded segments use load_at
const LIST_DIRECTORY_BLOCK_NUMBER: BlockNumber = 1;
const LIST_DIRECTORY_OFFSET: pgrx::pg_sys::OffsetNumber = 1;

/// Metadata for a single inverted list.
#[derive(Clone, Debug, PartialEq, Archive, Deserialize, Serialize, Readable, Writeable)]
#[archive(check_bytes)]
pub struct IvfListMetadata {
    /// Pointer to this list's header page (atomic publication target).
    pub header: ItemPointer,
    /// Offset into centroids page for this list's centroid
    pub centroid_offset: u32,
    /// Number of tuples in this list
    pub num_tuples: u64,
}

impl IvfListMetadata {
    /// Create new list metadata with default values.
    pub fn new(centroid_offset: u32) -> Self {
        Self {
            header: ItemPointer::new_invalid(),
            centroid_offset,
            num_tuples: 0,
        }
    }

    /// Check if this list has any entries.
    pub fn is_empty(&self) -> bool {
        self.num_tuples == 0
    }
}

/// IVF list directory containing metadata for all inverted lists.
/// Stored on Page 1.
#[derive(Clone, Debug, PartialEq, Archive, Deserialize, Serialize, Readable, Writeable)]
#[archive(check_bytes)]
pub struct IvfListDirectory {
    /// Metadata for each inverted list
    pub lists: Vec<IvfListMetadata>,
}

impl IvfListDirectory {
    /// Create a new list directory with the specified number of lists.
    pub fn new(num_lists: u16) -> Self {
        let lists = (0..num_lists)
            .map(|i| IvfListMetadata::new(i as u32))
            .collect();
        Self { lists }
    }

    /// Get the number of lists.
    pub fn num_lists(&self) -> usize {
        self.lists.len()
    }

    /// Get metadata for a specific list.
    pub fn get_list(&self, list_id: u16) -> Option<&IvfListMetadata> {
        self.lists.get(list_id as usize)
    }

    /// Get mutable metadata for a specific list.
    pub fn get_list_mut(&mut self, list_id: u16) -> Option<&mut IvfListMetadata> {
        self.lists.get_mut(list_id as usize)
    }

    /// Occupancy mask for probe selection, indexed by list id.
    ///
    /// `num_tuples` is maintained by every writer (bulk build, embedded build,
    /// consolidation, vacuum) and is free to read, so a healthy index costs no
    /// I/O at all.  The one gap is a list whose entries are still in the
    /// unpublished active buffer: the standalone IVF AM appends there without
    /// bumping `num_tuples`, so a list that reports zero tuples gets its header
    /// checked before it is demoted to "empty".  The checks stop as soon as
    /// `min_live` populated lists are known, so the extra I/O is bounded by the
    /// probe budget.
    pub fn live_lists(&self, index: &PgRelation, min_live: usize) -> Vec<bool> {
        let mut live: Vec<bool> = self.lists.iter().map(|l| l.num_tuples > 0).collect();
        let mut count = live.iter().filter(|l| **l).count();
        if count >= min_live {
            return live;
        }
        for (i, list) in self.lists.iter().enumerate() {
            if live[i] || !list.header.is_valid() {
                continue;
            }
            let header = IvfListHeader::load(index, list.header);
            let pending = header
                .active
                .as_ref()
                .map(|a| a.num_entries > 0)
                .unwrap_or(false);
            if pending {
                live[i] = true;
                count += 1;
                if count >= min_live {
                    break;
                }
            }
        }
        live
    }

    /// Store the list directory at the AM's fixed slot (`base + 1`).
    pub unsafe fn store(&self, index: &PgRelation, base: pg_sys::BlockNumber, first_time: bool) {
        let mut stats = crate::access_method::stats::WriteStats::default();
        let mut tape = if first_time {
            ChainTapeWriter::new(index, PageType::IvfListDirectory, &mut stats)
        } else {
            ChainTapeWriter::reinit(index, PageType::IvfListDirectory, &mut stats, base + 1)
        };

        let bytes = self.serialize_to_vec();
        let off = tape.write(&bytes);
        assert_eq!(off, ItemPointer::new(base + 1, LIST_DIRECTORY_OFFSET));
    }

    /// Store the list directory anywhere (embedded segments), returning its
    /// pointer and block count.
    pub unsafe fn store_new(&self, index: &PgRelation) -> (crate::util::ItemPointer, u32) {
        let _ext_lock = crate::util::buffer::LockRelationForExtension::new(index);
        let mut stats = crate::access_method::stats::WriteStats::default();
        let mut tape = ChainTapeWriter::new(index, PageType::IvfListDirectory, &mut stats);
        tape.write_counted(&self.serialize_to_vec())
    }

    /// Load the list directory from the AM's fixed slot (`base + 1`).
    pub fn load(index: &PgRelation, base: pg_sys::BlockNumber) -> IvfListDirectory {
        Self::load_at(
            index,
            crate::util::ItemPointer::new(base + 1, LIST_DIRECTORY_OFFSET),
        )
    }

    /// Load a list directory from an arbitrary pointer (embedded segments).
    pub fn load_at(index: &PgRelation, pointer: crate::util::ItemPointer) -> IvfListDirectory {
        let mut stats = crate::access_method::stats::WriteStats::default();
        let mut tape = ChainItemReader::new(index, PageType::IvfListDirectory, &mut stats);

        let mut buf: Vec<u8> = Vec::new();
        for item in tape.read(pointer) {
            buf.extend_from_slice(item.get_data_slice());
        }
        rkyv::from_bytes::<IvfListDirectory>(&buf).unwrap_or_else(|e| {
            crate::util::corrupt_data(format!(
                "IVF: list-directory parse failed ({} bytes): {:?}",
                buf.len(),
                e
            ))
        })
    }
}
