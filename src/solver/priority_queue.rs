use std::fmt::Display;

use crate::solver::{
    bitset::{BitIndex, BitSet, BitWord, IndexArray, define_u8_idx},
    partition::{UnsolvedCell, UnsolvedIdx},
};

define_u8_idx! {
    struct BucketIdx;
}

impl BucketIdx {
    const NONE: Self = Self(u8::MAX);
}

#[derive(Clone)]
pub(super) struct SolutionCountQueue<T: BitWord> {
    table: IndexArray<BucketIdx, BitSet<T, UnsolvedIdx>, 16>,
    id_to_bucket: T::WordArray<BucketIdx>,
    len: u8,
    non_empty_buckets: BitSet<u16, BucketIdx>,
}

impl<T: BitWord> Default for SolutionCountQueue<T> {
    #[inline]
    fn default() -> Self {
        Self {
            table: IndexArray::default(),
            id_to_bucket: T::word_array(BucketIdx::NONE),
            len: 0,
            non_empty_buckets: BitSet::default(),
        }
    }
}

const SOLUTION_COUNTS: IndexArray<BucketIdx, u8, 16> =
    IndexArray::new([1, 2, 3, 4, 5, 6, 7, 8, 10, 15, 20, 21, 28, 35, 56, 70]);

impl<T: BitWord> SolutionCountQueue<T> {
    #[inline]
    fn bucket_index(solution_count: u8) -> BucketIdx {
        // these are the unique values of all nCk values for 1 <= k <= n <= 8
        static SOL_COUNT_TO_BUCKET: [BucketIdx; 71] = const {
            let mut result = [BucketIdx::NONE; 71];
            let counts = SOLUTION_COUNTS.as_array();
            let mut i = 0;
            while i < counts.len() {
                result[counts[i] as usize] = BucketIdx(i as u8);
                i += 1;
            }
            result
        };

        debug_assert!(
            (solution_count as usize) < SOL_COUNT_TO_BUCKET.len()
                && SOL_COUNT_TO_BUCKET[solution_count as usize] != BucketIdx::NONE,
            "invalid solution_count {solution_count}: expected valid C(n, k) in 1..=70"
        );
        SOL_COUNT_TO_BUCKET[solution_count as usize]
    }

    pub(super) fn new(unsolved_cells: &[UnsolvedCell<T>]) -> Self {
        debug_assert!(unsolved_cells.len() <= T::BITS as usize);
        let mut id_to_bucket = T::word_array(BucketIdx::NONE);
        let id_to_bucket_slice = id_to_bucket.as_mut();
        let mut table = IndexArray::new([BitSet::<T, UnsolvedIdx>::ZERO; 16]);
        let mut non_empty_buckets = BitSet::ZERO;

        for (raw_i, unsolved) in unsolved_cells.iter().enumerate() {
            let i = UnsolvedIdx::from_u8(raw_i as u8);
            let bucket = Self::bucket_index(unsolved.solution_count());
            id_to_bucket_slice[i.index()] = bucket;
            table[bucket].set_bit(i);
            non_empty_buckets.set_bit(bucket);
        }

        SolutionCountQueue {
            table,
            id_to_bucket,
            len: unsolved_cells.len() as u8,
            non_empty_buckets,
        }
    }

    pub(super) fn pop_min(&mut self) -> Option<IndexedSolutionCount> {
        let min_bucket = self.non_empty_buckets.min_bit()?;
        let min_cells = &mut self.table[min_bucket];
        let min_cell_idx = min_cells.pop_min_bit().unwrap();
        self.id_to_bucket.as_mut()[min_cell_idx.index()] = BucketIdx::NONE;
        if min_cells.is_empty() {
            self.non_empty_buckets.clear_bit(min_bucket);
        }
        Some(IndexedSolutionCount {
            id: min_cell_idx,
            solution_count: SOLUTION_COUNTS[min_bucket],
        })
    }

    pub(super) fn update(&mut self, i: UnsolvedIdx, solution_count: u8) {
        let new_bucket = Self::bucket_index(solution_count);
        let old_bucket = self.id_to_bucket.as_ref()[i.index()];
        if old_bucket != BucketIdx::NONE {
            self.table[old_bucket].clear_bit(i);
            if self.table[old_bucket].is_empty() {
                self.non_empty_buckets.clear_bit(old_bucket);
            }
        }
        self.id_to_bucket.as_mut()[i.index()] = new_bucket;
        self.table[new_bucket].set_bit(i);
        self.non_empty_buckets.set_bit(new_bucket);
    }

    pub(super) fn iter(&self) -> impl Iterator<Item = IndexedSolutionCount> {
        SolutionCountQueueIter::new(self)
    }
}

impl<T: BitWord> Display for SolutionCountQueue<T> {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        let spacer = if f.alternate() { "\n  " } else { " " };
        let spacer2 = if f.alternate() { "\n    " } else { " " };
        write!(f, "{{")?;
        write!(f, "{spacer}non_empty_buckets: {},", self.non_empty_buckets)?;
        write!(f, "{spacer}id_lookup: [")?;
        for (i, &id) in self.id_to_bucket.as_ref()[..self.len as usize]
            .iter()
            .enumerate()
        {
            write!(f, "{spacer2}[{i}]: {id},")?;
        }
        write!(f, "{spacer}table: [")?;
        for (i, &cells) in self.table.enumerate_idx() {
            write!(f, "{spacer2}[{i}]: {cells},")?;
        }
        write!(f, "{spacer}]")?;
        if f.alternate() {
            writeln!(f)?;
        }
        write!(f, "}}")
    }
}

#[derive(Debug, Copy, Clone, Eq, PartialEq)]
pub(super) struct IndexedSolutionCount {
    pub(super) id: UnsolvedIdx,
    pub(super) solution_count: u8,
}

#[derive(Copy, Clone)]
struct SolutionCountQueueIter<'a, T: BitWord> {
    remaining_buckets: BitSet<u16, BucketIdx>,
    remaining_bits: BitSet<T, UnsolvedIdx>,
    solution_count: u8,
    queue: &'a SolutionCountQueue<T>,
}

impl<'a, T: BitWord> SolutionCountQueueIter<'a, T> {
    fn new(queue: &'a SolutionCountQueue<T>) -> Self {
        Self {
            remaining_buckets: queue.non_empty_buckets,
            remaining_bits: BitSet::<T, UnsolvedIdx>::ZERO,
            solution_count: 0u8,
            queue,
        }
    }
}

impl<'a, T: BitWord> Iterator for SolutionCountQueueIter<'a, T> {
    type Item = IndexedSolutionCount;

    fn next(&mut self) -> Option<Self::Item> {
        if self.remaining_bits.is_empty() {
            let bucket = self.remaining_buckets.pop_min_bit()?;
            self.solution_count = SOLUTION_COUNTS[bucket];
            self.remaining_bits = self.queue.table[bucket];
        }
        let cell_id = self.remaining_bits.pop_min_bit().unwrap();
        Some(IndexedSolutionCount {
            id: cell_id,
            solution_count: self.solution_count,
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::solver::bitset::BitIndex;

    fn idx(i: u8) -> UnsolvedIdx {
        UnsolvedIdx::from_u8(i)
    }

    #[test]
    fn test_solution_count_queue_pop_update_and_iter() {
        let cells = [
            UnsolvedCell::<u64>::with_solution_count(70),
            UnsolvedCell::<u64>::with_solution_count(6),
            UnsolvedCell::<u64>::with_solution_count(2),
            UnsolvedCell::<u64>::with_solution_count(6),
            UnsolvedCell::<u64>::with_solution_count(1),
        ];
        let mut queue = SolutionCountQueue::new(&cells);

        // Iterating returns all entries ordered by (solution_count, id) without mutating queue
        let initial: Vec<_> = queue.iter().collect();
        assert_eq!(
            initial,
            vec![
                IndexedSolutionCount {
                    id: idx(4),
                    solution_count: 1
                },
                IndexedSolutionCount {
                    id: idx(2),
                    solution_count: 2
                },
                IndexedSolutionCount {
                    id: idx(1),
                    solution_count: 6
                },
                IndexedSolutionCount {
                    id: idx(3),
                    solution_count: 6
                },
                IndexedSolutionCount {
                    id: idx(0),
                    solution_count: 70
                },
            ]
        );

        // Pop minimum (id 4, count 1) and (id 2, count 2)
        assert_eq!(
            queue.pop_min(),
            Some(IndexedSolutionCount {
                id: idx(4),
                solution_count: 1
            })
        );
        assert_eq!(
            queue.pop_min(),
            Some(IndexedSolutionCount {
                id: idx(2),
                solution_count: 2
            })
        );

        // Update remaining items down (70 -> 3) and up (6 -> 28)
        queue.update(idx(0), 3);
        queue.update(idx(1), 28);
        assert_eq!(
            queue.iter().collect::<Vec<_>>(),
            vec![
                IndexedSolutionCount {
                    id: idx(0),
                    solution_count: 3
                },
                IndexedSolutionCount {
                    id: idx(3),
                    solution_count: 6
                },
                IndexedSolutionCount {
                    id: idx(1),
                    solution_count: 28
                },
            ]
        );

        // Updating a popped id (backtrack restore) re-inserts it into the queue
        queue.update(idx(2), 2);
        assert_eq!(
            queue.pop_min(),
            Some(IndexedSolutionCount {
                id: idx(2),
                solution_count: 2
            })
        );
        assert_eq!(
            queue.pop_min(),
            Some(IndexedSolutionCount {
                id: idx(0),
                solution_count: 3
            })
        );
        assert_eq!(
            queue.pop_min(),
            Some(IndexedSolutionCount {
                id: idx(3),
                solution_count: 6
            })
        );
        assert_eq!(
            queue.pop_min(),
            Some(IndexedSolutionCount {
                id: idx(1),
                solution_count: 28
            })
        );
        assert_eq!(queue.pop_min(), None);
    }

    #[test]
    fn test_solution_count_queue_n2_over_64() {
        let mut cells = [UnsolvedCell::<u128>::with_solution_count(56); 128];
        cells[0] = UnsolvedCell::<u128>::with_solution_count(10);
        cells[63] = UnsolvedCell::<u128>::with_solution_count(4);
        cells[64] = UnsolvedCell::<u128>::with_solution_count(8);
        cells[127] = UnsolvedCell::<u128>::with_solution_count(2);

        let mut queue = SolutionCountQueue::new(&cells);
        assert_eq!(
            queue.pop_min(),
            Some(IndexedSolutionCount {
                id: idx(127),
                solution_count: 2
            })
        );
        assert_eq!(
            queue.pop_min(),
            Some(IndexedSolutionCount {
                id: idx(63),
                solution_count: 4
            })
        );

        // Move id 64 down to priority 1 and id 120 down to priority 3
        queue.update(idx(64), 1);
        queue.update(idx(120), 3);
        assert_eq!(
            queue.pop_min(),
            Some(IndexedSolutionCount {
                id: idx(64),
                solution_count: 1
            })
        );
        assert_eq!(
            queue.pop_min(),
            Some(IndexedSolutionCount {
                id: idx(120),
                solution_count: 3
            })
        );
        assert_eq!(
            queue.pop_min(),
            Some(IndexedSolutionCount {
                id: idx(0),
                solution_count: 10
            })
        );
        // Restore id 127 back at priority 2 and confirm it comes out next
        queue.update(idx(127), 2);
        assert_eq!(
            queue.pop_min(),
            Some(IndexedSolutionCount {
                id: idx(127),
                solution_count: 2
            })
        );
    }

    #[test]
    fn test_solution_count_queue_edge_cases_and_display() {
        let empty = SolutionCountQueue::<u64>::new(&[]);
        assert_eq!(empty.iter().count(), 0);
        let mut empty_mut = empty.clone();
        assert_eq!(empty_mut.pop_min(), None);
        assert!(empty.to_string().contains("non_empty_buckets: []"));

        // Exercise remaining SOLUTION_COUNTS buckets and same-bucket no-op updates.
        let remaining_counts = [5u8, 7, 15, 20, 21, 35];
        let mut cells = [UnsolvedCell::<u64>::default(); 6];
        for (i, &cnt) in remaining_counts.iter().enumerate() {
            cells[i] = UnsolvedCell::<u64>::with_solution_count(cnt);
        }
        let mut queue = SolutionCountQueue::new(&cells);
        let disp = format!("{queue}");
        assert!(disp.contains("id_lookup: ["));
        assert!(format!("{queue:#}").contains("table: ["));

        queue.update(idx(0), 5);
        for (i, &cnt) in remaining_counts.iter().enumerate() {
            assert_eq!(
                queue.pop_min(),
                Some(IndexedSolutionCount {
                    id: idx(i as u8),
                    solution_count: cnt
                })
            );
        }
        assert_eq!(queue.pop_min(), None);

        #[cfg(debug_assertions)]
        for bad in [0u8, 9, 71] {
            let mut q = queue.clone();
            assert!(std::panic::catch_unwind(move || q.update(idx(0), bad)).is_err());
        }
    }
}
