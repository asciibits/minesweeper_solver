use std::fmt::Display;

use crate::solver::{
    bitset::{BitSet, BitWord},
    partition::UnsolvedCell,
};

#[derive(Debug, Clone, Default)]
pub(super) struct SolutionCountQueue<T> {
    table: [BitSet<T>; 16],
    id_to_bucket: Box<[u8]>,
    non_empty_buckets: u16,
}

const SOLUTION_COUNTS: [u8; 16] = [1, 2, 3, 4, 5, 6, 7, 8, 10, 15, 20, 21, 28, 35, 56, 70];
impl<T: BitWord> SolutionCountQueue<T> {
    // these are the unique values of all nCk values for 1 <= k <= n <= 8
    const SOL_COUNT_TO_BUCKET: [u8; 71] = {
        let mut result = [u8::MAX; 71];
        let mut i = 0;
        while i < SOLUTION_COUNTS.len() as u8 {
            result[SOLUTION_COUNTS[i as usize] as usize] = i;
            i += 1;
        }
        result
    };

    #[inline]
    fn bucket_index(solution_count: u8) -> usize {
        debug_assert!(
            (solution_count as usize) < Self::SOL_COUNT_TO_BUCKET.len()
                && Self::SOL_COUNT_TO_BUCKET[solution_count as usize] != u8::MAX,
            "invalid solution_count {solution_count}: expected valid C(n, k) in 1..=70"
        );
        Self::SOL_COUNT_TO_BUCKET[solution_count as usize] as usize
    }

    pub(super) fn new(unsolved_cells: &[UnsolvedCell<T>]) -> Self {
        let mut id_to_bucket = Vec::with_capacity(unsolved_cells.len());
        let mut table = [BitSet::<T>::ZERO; 16];
        let mut non_empty_buckets = 0u16;

        for (i, unsolved) in unsolved_cells.iter().enumerate() {
            let bucket = Self::bucket_index(unsolved.solution_count());
            id_to_bucket.push(bucket as u8);
            table[bucket].set_bit(i as u8);
            non_empty_buckets |= 1 << bucket;
        }

        SolutionCountQueue {
            table,
            id_to_bucket: id_to_bucket.into_boxed_slice(),
            non_empty_buckets,
        }
    }

    pub(super) fn pop_min(&mut self) -> Option<IndexedSolutionCount> {
        if self.non_empty_buckets == 0 {
            return None;
        }
        let min_bucket = self.non_empty_buckets.trailing_zeros() as usize;
        let min_cells = &mut self.table[min_bucket];
        let min_cell_idx = min_cells.pop_min_bit().unwrap();
        self.id_to_bucket[min_cell_idx as usize] = u8::MAX;
        if *min_cells == BitSet::<T>::ZERO {
            self.non_empty_buckets &= !(1 << min_bucket);
        }
        Some(IndexedSolutionCount {
            id: min_cell_idx,
            solution_count: SOLUTION_COUNTS[min_bucket],
        })
    }

    pub(super) fn update(&mut self, i: u8, solution_count: u8) {
        let new_bucket = Self::bucket_index(solution_count);
        let old_bucket = self.id_to_bucket[i as usize] as usize;
        if old_bucket < self.table.len() {
            self.table[old_bucket].clear_bit(i);
            if self.table[old_bucket] == BitSet::<T>::ZERO {
                self.non_empty_buckets &= !(1 << old_bucket);
            }
        }
        self.id_to_bucket[i as usize] = new_bucket as u8;
        self.table[new_bucket].set_bit(i);
        self.non_empty_buckets |= 1 << new_bucket;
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
        write!(f, "{spacer}table_row_mask: {:b},", self.non_empty_buckets)?;
        write!(f, "{spacer}id_lookup: [")?;
        for (i, &id) in self.id_to_bucket.iter().enumerate() {
            write!(f, "{spacer2}[{i}]: {id},")?;
        }
        write!(f, "{spacer}table: [")?;
        for (i, &cells) in self.table.iter().enumerate() {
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
    pub(super) id: u8,
    pub(super) solution_count: u8,
}

#[derive(Debug, Copy, Clone)]
struct SolutionCountQueueIter<'a, T> {
    remaining_buckets: u16,
    remaining_bits: BitSet<T>,
    solution_count: u8,
    queue: &'a SolutionCountQueue<T>,
}

impl<'a, T: BitWord> SolutionCountQueueIter<'a, T> {
    fn new(queue: &'a SolutionCountQueue<T>) -> Self {
        Self {
            remaining_buckets: queue.non_empty_buckets,
            remaining_bits: BitSet::<T>::ZERO,
            solution_count: 0u8,
            queue,
        }
    }
}

impl<'a, T: BitWord> Iterator for SolutionCountQueueIter<'a, T> {
    type Item = IndexedSolutionCount;

    fn next(&mut self) -> Option<Self::Item> {
        if self.remaining_bits == BitSet::<T>::ZERO {
            if self.remaining_buckets == 0 {
                return None;
            }
            let bucket = self.remaining_buckets.trailing_zeros();
            self.solution_count = SOLUTION_COUNTS[bucket as usize];
            self.remaining_buckets &= self.remaining_buckets - 1;
            self.remaining_bits = self.queue.table[bucket as usize];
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
                    id: 4,
                    solution_count: 1
                },
                IndexedSolutionCount {
                    id: 2,
                    solution_count: 2
                },
                IndexedSolutionCount {
                    id: 1,
                    solution_count: 6
                },
                IndexedSolutionCount {
                    id: 3,
                    solution_count: 6
                },
                IndexedSolutionCount {
                    id: 0,
                    solution_count: 70
                },
            ]
        );

        // Pop minimum (id 4, count 1) and (id 2, count 2)
        assert_eq!(
            queue.pop_min(),
            Some(IndexedSolutionCount {
                id: 4,
                solution_count: 1
            })
        );
        assert_eq!(
            queue.pop_min(),
            Some(IndexedSolutionCount {
                id: 2,
                solution_count: 2
            })
        );

        // Update remaining items down (70 -> 3) and up (6 -> 28)
        queue.update(0, 3);
        queue.update(1, 28);
        assert_eq!(
            queue.iter().collect::<Vec<_>>(),
            vec![
                IndexedSolutionCount {
                    id: 0,
                    solution_count: 3
                },
                IndexedSolutionCount {
                    id: 3,
                    solution_count: 6
                },
                IndexedSolutionCount {
                    id: 1,
                    solution_count: 28
                },
            ]
        );

        // Updating a popped id (backtrack restore) re-inserts it into the queue
        queue.update(2, 2);
        assert_eq!(
            queue.pop_min(),
            Some(IndexedSolutionCount {
                id: 2,
                solution_count: 2
            })
        );
        assert_eq!(
            queue.pop_min(),
            Some(IndexedSolutionCount {
                id: 0,
                solution_count: 3
            })
        );
        assert_eq!(
            queue.pop_min(),
            Some(IndexedSolutionCount {
                id: 3,
                solution_count: 6
            })
        );
        assert_eq!(
            queue.pop_min(),
            Some(IndexedSolutionCount {
                id: 1,
                solution_count: 28
            })
        );
        assert_eq!(queue.pop_min(), None);
    }

    #[test]
    fn test_solution_count_queue_n2_over_64() {
        let mut cells = vec![UnsolvedCell::<u128>::with_solution_count(56); 128];
        cells[0] = UnsolvedCell::<u128>::with_solution_count(10);
        cells[63] = UnsolvedCell::<u128>::with_solution_count(4);
        cells[64] = UnsolvedCell::<u128>::with_solution_count(8);
        cells[127] = UnsolvedCell::<u128>::with_solution_count(2);

        let mut queue = SolutionCountQueue::new(&cells);
        assert_eq!(
            queue.pop_min(),
            Some(IndexedSolutionCount {
                id: 127,
                solution_count: 2
            })
        );
        assert_eq!(
            queue.pop_min(),
            Some(IndexedSolutionCount {
                id: 63,
                solution_count: 4
            })
        );

        // Move id 64 down to priority 1 and id 120 down to priority 3
        queue.update(64, 1);
        queue.update(120, 3);
        assert_eq!(
            queue.pop_min(),
            Some(IndexedSolutionCount {
                id: 64,
                solution_count: 1
            })
        );
        assert_eq!(
            queue.pop_min(),
            Some(IndexedSolutionCount {
                id: 120,
                solution_count: 3
            })
        );
        assert_eq!(
            queue.pop_min(),
            Some(IndexedSolutionCount {
                id: 0,
                solution_count: 10
            })
        );
        // Restore id 127 back at priority 2 and confirm it comes out next
        queue.update(127, 2);
        assert_eq!(
            queue.pop_min(),
            Some(IndexedSolutionCount {
                id: 127,
                solution_count: 2
            })
        );
    }
}
