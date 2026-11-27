#![allow(dead_code)]

use std::{
    array,
    cmp::Ordering,
    collections::{BTreeSet, HashMap},
    fmt::{self, Display, Formatter},
    ops::{
        Add, AddAssign, BitAnd, BitAndAssign, BitOr, BitOrAssign, BitXor, BitXorAssign, Not, Shl,
        ShlAssign, Shr, ShrAssign, Sub, SubAssign,
    },
};

use crate::solver::{
    Cell, CellIdx, FastNumberHasherBuilder, cell::IndexedNeighbors, grid::BinaryIterator,
    stats::choose,
};

#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord)]
struct BitSet<const N: usize>([u64; N]);

impl<const N: usize> BitSet<N> {
    const SIZE: usize = N * 64;
    const ZERO: Self = Self([0u64; N]);
    const ONE: Self = const {
        let mut val = Self::ZERO;
        val.0[0] = 1;
        val
    };
    const ONES: Self = Self([u64::MAX; N]);

    fn from_u64(bits: u64) -> BitSet<N> {
        let mut bitset = Self::ZERO;
        bitset.0[0] = bits;
        bitset
    }

    fn bit(&self, bit: usize) -> bool {
        self.0[bit >> 6] & 1 << (bit & 0x3f) != 0
    }

    fn set_bit(&mut self, bit: usize) {
        self.0[bit >> 6] |= 1 << (bit & 0x3f);
    }

    fn clear_bit(&mut self, bit: usize) {
        self.0[bit >> 6] &= !(1 << (bit & 0x3f));
    }

    fn clear_trailing_one(&mut self) {
        for el in self.0.iter_mut() {
            if *el != 0 {
                *el &= *el - 1;
                return;
            }
        }
    }

    fn len(&self) -> u32 {
        self.0.iter().fold(0, |acc, v| acc + v.count_ones())
    }

    fn iter(&self) -> impl Iterator<Item = u32> {
        self.0
            .iter()
            .enumerate()
            .flat_map(|(i, &v)| BinaryIterator(v).map(move |vi| vi + i as u32 * 64))
    }

    fn bit_iter(&self) -> impl Iterator<Item = BitSet<N>> {
        unimplemented!();

        // the following works, but it would be faster to just return the set bits directly
        #[allow(unreachable_code)]
        self.iter().map(|i| {
            let mut bitset = Self::ZERO;
            bitset.set_bit(i as usize);
            bitset
        })
    }

    fn permutate(&self, element_count: u8) -> impl Iterator<Item = Self> {
        BitSetPermutationIterator::<N>::new(*self, element_count)
    }
}

impl<const N: usize> Default for BitSet<N> {
    fn default() -> Self {
        Self::ZERO
    }
}

impl<const N: usize> BitXor for BitSet<N> {
    type Output = BitSet<N>;

    fn bitxor(self, rhs: Self) -> Self::Output {
        Self(array::from_fn(|i| self.0[i] ^ rhs.0[i]))
    }
}

impl<const N: usize> BitXorAssign for BitSet<N> {
    fn bitxor_assign(&mut self, rhs: Self) {
        for i in 0..N {
            self.0[i] ^= rhs.0[i];
        }
    }
}

impl<const N: usize> BitOr for BitSet<N> {
    type Output = BitSet<N>;

    fn bitor(self, rhs: Self) -> Self::Output {
        Self(array::from_fn(|i| self.0[i] | rhs.0[i]))
    }
}

impl<const N: usize> BitOrAssign for BitSet<N> {
    fn bitor_assign(&mut self, rhs: Self) {
        for i in 0..N {
            self.0[i] |= rhs.0[i];
        }
    }
}

impl<const N: usize> BitAnd for BitSet<N> {
    type Output = BitSet<N>;

    fn bitand(self, rhs: Self) -> Self::Output {
        Self(array::from_fn(|i| self.0[i] & rhs.0[i]))
    }
}

impl<const N: usize> BitAndAssign for BitSet<N> {
    fn bitand_assign(&mut self, rhs: Self) {
        for i in 0..N {
            self.0[i] &= rhs.0[i];
        }
    }
}

impl<const N: usize> Not for BitSet<N> {
    type Output = BitSet<N>;

    fn not(self) -> Self::Output {
        Self(array::from_fn(|i| !self.0[i]))
    }
}

impl<const N: usize> Add for BitSet<N> {
    type Output = Self;
    fn add(self, rhs: Self) -> Self::Output {
        let mut result = [0u64; N];
        let mut carry = false;
        for i in 0..N {
            (result[i], carry) = self.0[i].carrying_add(rhs.0[i], carry);
        }
        Self(result)
    }
}

impl<const N: usize> AddAssign for BitSet<N> {
    fn add_assign(&mut self, rhs: Self) {
        let mut carry = false;
        for i in 0..N {
            (self.0[i], carry) = self.0[i].carrying_add(rhs.0[i], carry);
        }
    }
}

impl<const N: usize> Sub for BitSet<N> {
    type Output = Self;
    fn sub(self, rhs: Self) -> Self::Output {
        let mut result = [0u64; N];
        let mut borrow = false;
        for i in 0..N {
            (result[i], borrow) = self.0[i].borrowing_sub(rhs.0[i], borrow);
        }
        Self(result)
    }
}

impl<const N: usize> SubAssign for BitSet<N> {
    fn sub_assign(&mut self, rhs: Self) {
        let mut borrow = false;
        for i in 0..N {
            (self.0[i], borrow) = self.0[i].borrowing_sub(rhs.0[i], borrow);
        }
    }
}

impl<const N: usize> Shr<usize> for BitSet<N> {
    type Output = Self;
    fn shr(self, rhs: usize) -> Self::Output {
        let skip = rhs >> 6;
        let shift = rhs & 0x3f;

        let mut result = [0u64; N];
        for i in skip..N - 1 {
            result[i - skip] = self.0[i + 1].funnel_shr(self.0[i], shift as u32);
        }
        result[N - skip - 1] = self.0[N - 1] >> shift;

        Self(result)
    }
}

impl<const N: usize> ShrAssign<usize> for BitSet<N> {
    fn shr_assign(&mut self, rhs: usize) {
        let skip = rhs >> 6;
        let shift = rhs & 0x3f;

        for i in skip..N - 1 {
            self.0[i - skip] = self.0[i + 1].funnel_shr(self.0[i], shift as u32);
        }
        self.0[N - skip - 1] = self.0[N - 1] >> shift;
        for v in self.0.iter_mut().skip(N - skip) {
            *v = 0;
        }
    }
}

impl<const N: usize> Shl<usize> for BitSet<N> {
    type Output = Self;
    fn shl(self, rhs: usize) -> Self::Output {
        let skip = rhs >> 6;
        let shift = rhs & 0x3f;

        let mut result = [0u64; N];
        for i in (skip + 1..N).rev() {
            result[i] = self.0[i - skip].funnel_shl(self.0[i - skip - 1], shift as u32);
        }
        result[skip] = self.0[0] << shift;

        Self(result)
    }
}

impl<const N: usize> ShlAssign<usize> for BitSet<N> {
    fn shl_assign(&mut self, rhs: usize) {
        let skip = rhs >> 6;
        let shift = rhs & 0x3f;

        for i in (skip + 1..N).rev() {
            self.0[i] = self.0[i - skip].funnel_shl(self.0[i - skip - 1], shift as u32);
        }
        self.0[skip] = self.0[0] << shift;
        for v in self.0.iter_mut().take(skip) {
            *v = 0;
        }
    }
}

impl<const N: usize> Display for BitSet<N> {
    fn fmt(&self, f: &mut Formatter<'_>) -> fmt::Result {
        write!(f, "[")?;
        let mut first = true;
        for id in self.iter() {
            if !first {
                write!(f, ",")?;
            }
            first = false;
            write!(f, "{id}")?;
        }
        write!(f, "]")
    }
}

#[derive(Debug, Copy, Clone)]
struct BitSetPermutationIterator<const N: usize> {
    mask: BitSet<N>,
    bits: BitSet<N>,
    done: bool,
}

impl<const N: usize> BitSetPermutationIterator<N> {
    fn new(mask: BitSet<N>, element_count: u8) -> Self {
        let bit_count = mask.len() as u8;
        if element_count == 0 {
            BitSetPermutationIterator {
                mask,
                bits: BitSet::<N>::ZERO,
                done: false,
            }
        } else if bit_count == element_count {
            BitSetPermutationIterator {
                mask,
                bits: mask,
                done: false,
            }
        } else if bit_count < element_count {
            BitSetPermutationIterator {
                mask,
                bits: mask,
                done: true,
            }
        } else {
            let mut bits = mask;
            // clear the first bit_count - element_count bits
            for _ in 0..bit_count - element_count {
                bits.clear_trailing_one();
            }
            BitSetPermutationIterator {
                mask,
                bits,
                done: false,
            }
        }
    }
}

impl<const N: usize> Iterator for BitSetPermutationIterator<N> {
    type Item = BitSet<N>;

    fn next(&mut self) -> Option<Self::Item> {
        if self.done {
            return None;
        }
        let result = self.bits;

        // clear the leading 1-bits
        let clear_leading_ones = ((!self.mask | self.bits) + BitSet::<N>::ONE) & self.bits;
        if clear_leading_ones == BitSet::<N>::ZERO {
            self.done = true;
        } else {
            let element_count = self.bits.len();
            let fill_ones = clear_leading_ones - BitSet::<N>::ONE;
            self.bits = fill_ones & self.mask;
            for _ in 0..self.bits.len() - element_count {
                self.bits.clear_trailing_one();
            }
        }

        Some(result)
    }
}

#[derive(Debug, Copy, Clone)]
struct UnsolvedCell<const N: usize> {
    unknown_set: BitSet<N>,
    opened_siblings: BitSet<N>,
    idx: CellIdx,
    missing_mine_count: u8,
    solution_count: u8,
}

impl<const N: usize> Display for UnsolvedCell<N> {
    fn fmt(&self, f: &mut Formatter<'_>) -> fmt::Result {
        write!(f, "{{")?;
        write!(f, "idx: {}, ", self.idx)?;
        write!(f, "missing_mine_count: {}, ", self.missing_mine_count)?;
        write!(f, "unknown_set: {}, ", self.unknown_set)?;
        write!(f, "opened_siblings: {}, ", self.opened_siblings)?;
        write!(f, "solution_count: {}", self.solution_count)?;
        write!(f, "}}")
    }
}

#[derive(Debug, Copy, Clone, Eq, PartialEq)]
struct CellOrdering {
    id: u16,
    solution_count: u8,
}

impl PartialOrd for CellOrdering {
    fn partial_cmp(&self, other: &Self) -> Option<Ordering> {
        Some(self.cmp(other))
    }
}

impl Ord for CellOrdering {
    fn cmp(&self, other: &Self) -> Ordering {
        self.solution_count
            .cmp(&other.solution_count)
            .then(self.id.cmp(&other.id))
    }
}

#[derive(Debug, Clone)]
struct BitSetPartitionSolver<const N: usize> {
    unsolved: Box<[UnsolvedCell<N>]>,
    unknown_members: Box<[CellIdx]>,
    mines_set: BitSet<N>,
    mines_locked: BitSet<N>,
    opened_locked: BitSet<N>,
    // A bitset identifying which unknown cells can be treated as a single group (i.e. cells that
    // share the exact same set of opened neighbors). For each bit set, the corresponding entry in
    // `unknown_members` belongs to the same group as the preceeding entry.
    unknown_group_set: BitSet<N>,
    ordered_by_solutions: BTreeSet<CellOrdering>,
    solution_tallies: Vec<(u16, PartitionStats)>,
}

impl<const N: usize> BitSetPartitionSolver<N> {
    fn new(
        cells: &[Cell],
        offsets: &[i32; 8],
        width: u32,
        opened_members: &[CellIdx],
        unknown_members: &[CellIdx],
    ) -> BitSetPartitionSolver<N> {
        // A reference from an opened CellIdx to its position in opened_members
        let mut opened_map =
            HashMap::with_capacity_and_hasher(opened_members.len(), FastNumberHasherBuilder);
        opened_map.extend(opened_members.iter().enumerate().map(|(k, &v)| (v, k)));

        // sort unknown_members to keep the unknown cells that share the same set of opened
        // neighbors together. (They can be grouped during the solve phase to reduce the number of
        // combinations counted)
        let opened_id_map = unknown_members
            .iter()
            .map(|&idx| {
                (
                    idx,
                    IndexedNeighbors {
                        idx,
                        neighbors: cells[idx].neighbors.opened(),
                    }
                    .normalized(width)
                    .id(),
                )
            })
            .collect::<HashMap<_, _>>();
        let mut unknown_members: Box<[CellIdx]> = unknown_members.into();
        unknown_members.sort_unstable_by_key(|i| opened_id_map[i]);
        let mut unknown_group_set = BitSet::<N>::ZERO;
        let mut last_opened_id = 0u32;
        for (i, idx) in unknown_members.iter().enumerate() {
            let opened_id = opened_id_map[idx];
            if opened_id == last_opened_id {
                unknown_group_set.set_bit(i);
            }
            last_opened_id = opened_id;
        }

        let mut unknown_map =
            HashMap::with_capacity_and_hasher(unknown_members.len(), FastNumberHasherBuilder);
        unknown_map.extend(unknown_members.iter().enumerate().map(|(k, &v)| (v, k)));
        let mut ordered_by_solutions = BTreeSet::new();

        let mut unsolved = Vec::with_capacity(opened_members.len());
        for (id, &opened_idx) in opened_members.iter().enumerate() {
            let cell = cells[opened_idx];
            let missing_mine_count = cell.value.remaining_mines(cell.neighbors) as u8;

            let mut unknown_set = BitSet::<N>::ZERO;
            let mut opened_siblings = BitSet::<N>::ZERO;
            for unknown_idx in opened_idx.neighbor_iter(offsets, cell.neighbors.unknown()) {
                unknown_set.set_bit(unknown_map[&unknown_idx]);
                let unknown_cell = cells[unknown_idx];
                for sibling_opened_idx in
                    unknown_idx.neighbor_iter(offsets, unknown_cell.neighbors.opened())
                {
                    if sibling_opened_idx != opened_idx {
                        opened_siblings.set_bit(opened_map[&sibling_opened_idx]);
                    }
                }
            }

            let solution_count = choose(cell.neighbors.unknown().len(), missing_mine_count);

            unsolved.push(UnsolvedCell {
                unknown_set,
                idx: opened_idx,
                opened_siblings,
                missing_mine_count,
                solution_count,
            });

            ordered_by_solutions.insert(CellOrdering {
                id: id as u16,
                solution_count,
            });
        }

        Self {
            mines_set: BitSet::<N>::default(),
            mines_locked: BitSet::<N>::default(),
            opened_locked: BitSet::<N>::default(),
            unknown_members,
            unknown_group_set,
            unsolved: unsolved.into(),
            solution_tallies: Vec::with_capacity(5),
            ordered_by_solutions,
        }
    }

    fn solve_partition(&mut self) -> PartitionStatsByMineCount {
        self.solve_helper(1);

        let mut stats_by_mine_count = self.solution_tallies.clone();
        stats_by_mine_count.sort_unstable_by_key(|(mine_count, _)| *mine_count);

        PartitionStatsByMineCount {
            unknown_members: self.unknown_members.clone(),
            stats_by_mine_count,
        }
    }

    fn solve_helper(&mut self, multiplier: u64) {
        if let Some(CellOrdering { id, solution_count }) = self.ordered_by_solutions.pop_first() {
            self.opened_locked.set_bit(id as usize);
            let unsolved = self.unsolved[id as usize];
            let mine_count = (unsolved.unknown_set & self.mines_set).len() as u8;
            let remaining_mines = unsolved.missing_mine_count - mine_count;
            let unknown = unsolved.unknown_set & !self.mines_locked;
            // iterate over all solutions
            let old_mines_locked = self.mines_locked;
            self.mines_locked |= unsolved.unknown_set;
            let old_mines_set = self.mines_set;
            let unlocked_siblings = unsolved.opened_siblings & !self.opened_locked;
            'mine_permutations: for solution_set in unknown.permutate(remaining_mines) {
                self.mines_set = old_mines_set | solution_set;

                // remove siblings with old count
                for sibling_id in unlocked_siblings.iter() {
                    let sibling = &mut self.unsolved[sibling_id as usize];
                    let sibling_unknown_count =
                        (sibling.unknown_set & !self.mines_locked).len() as u8;
                    let sibling_mine_count = (sibling.unknown_set & self.mines_set).len() as u8;
                    if sibling_mine_count > sibling.missing_mine_count {
                        // invalid solution path (too many mines) - abort
                        continue 'mine_permutations;
                    }
                    let sibling_remaining_mines = sibling.missing_mine_count - sibling_mine_count;
                    if sibling_remaining_mines > sibling_unknown_count {
                        // invalid solution path (not enough unknown cells) - abort
                        continue 'mine_permutations;
                    }
                    let new_solution_count = choose(sibling_unknown_count, sibling_remaining_mines);
                    if new_solution_count != sibling.solution_count {
                        self.ordered_by_solutions.remove(&CellOrdering {
                            id: sibling_id as u16,
                            solution_count: sibling.solution_count,
                        });
                        sibling.solution_count = new_solution_count;
                        self.ordered_by_solutions.insert(CellOrdering {
                            id: sibling_id as u16,
                            solution_count: new_solution_count,
                        });
                    }
                }
                self.solve_helper(multiplier);
            }
            self.mines_set = old_mines_set;
            self.mines_locked = old_mines_locked;
            // restore siblings
            for sibling_id in unlocked_siblings.iter() {
                let sibling = &mut self.unsolved[sibling_id as usize];
                let sibling_unknown_count = (sibling.unknown_set & !self.mines_locked).len() as u8;
                let sibling_mine_count = (sibling.unknown_set & self.mines_set).len() as u8;
                let sibling_remaining_mines = sibling.missing_mine_count - sibling_mine_count;
                let new_solution_count = choose(sibling_unknown_count, sibling_remaining_mines);
                if new_solution_count != sibling.solution_count {
                    self.ordered_by_solutions.remove(&CellOrdering {
                        id: sibling_id as u16,
                        solution_count: sibling.solution_count,
                    });
                    sibling.solution_count = new_solution_count;
                    self.ordered_by_solutions.insert(CellOrdering {
                        id: sibling_id as u16,
                        solution_count: new_solution_count,
                    });
                }
            }

            // replace the cell and return
            self.ordered_by_solutions
                .insert(CellOrdering { id, solution_count });
            self.opened_locked.clear_bit(id as usize);
        } else {
            self.record_tally(multiplier);
        }
    }

    fn record_tally(&mut self, count: u64) {
        let mine_count = self.mines_set.len() as u16;
        #[cfg(feature = "debug")]
        {
            eprintln!(
                "Recording tally: count: {count}, mine_count: {mine_count}, mines: {}",
                self.mines_set
            );
        }

        let tallies = self
            .solution_tallies
            .iter_mut()
            .find(|(mc, _)| *mc == mine_count)
            .map(|(_, tallies)| tallies);
        let tallies = if let Some(tallies) = tallies {
            tallies
        } else {
            self.solution_tallies.push((
                mine_count,
                PartitionStats {
                    n: 0,
                    cell_mine_tally: vec![0; self.unknown_members.len()].into(),
                },
            ));
            &mut self.solution_tallies.last_mut().unwrap().1
        };

        tallies.n += count;
        for i in self.mines_set.iter() {
            tallies.cell_mine_tally[i as usize] += count;
        }
    }
}

impl<const N: usize> Display for BitSetPartitionSolver<N> {
    fn fmt(&self, f: &mut Formatter<'_>) -> fmt::Result {
        let spacer = if f.alternate() { "\n    " } else { " " };
        let spacer2 = if f.alternate() { "\n      " } else { " " };
        let spacer3 = if f.alternate() { "\n        " } else { " " };
        write!(f, "MaskedPartitionSolver {{")?;
        write!(
            f,
            "{spacer}unknown_members: [{}],",
            self.unknown_members
                .iter()
                .map(|i| i.to_string())
                .collect::<Vec<_>>()
                .join(",")
        )?;
        write!(f, "{spacer}mines_locked: {},", self.mines_locked)?;
        write!(f, "{spacer}opened_locked: {},", self.opened_locked)?;
        write!(f, "{spacer}mines_set: {},", self.mines_set)?;
        write!(f, "{spacer}unknown_group_set: {},", self.unknown_group_set)?;
        write!(f, "{spacer}ordered_by_solutions: [")?;
        for CellOrdering { id, solution_count } in self.ordered_by_solutions.iter() {
            write!(f, "{spacer2}{id}: {solution_count},")?;
        }
        write!(f, "{spacer}],")?;
        write!(f, "{spacer}unsolved: [")?;
        for (i, unsolved) in self.unsolved.iter().enumerate() {
            write!(f, "{spacer2}{i}: {unsolved},")?;
        }
        write!(f, "{spacer}],")?;
        write!(f, "{spacer}solution_tallies: [")?;
        for (mine_count, solver_partition_stats) in self.solution_tallies.iter() {
            write!(
                f,
                "{spacer2}mine_count: {mine_count} (total count: {}): [",
                solver_partition_stats.n
            )?;
            for (i, tally) in solver_partition_stats.cell_mine_tally.iter().enumerate() {
                write!(f, "{spacer3}{i}: {tally}")?;
            }
            write!(f, "{spacer2}],")?;
        }
        write!(f, "{spacer}],")?;
        if f.alternate() {
            writeln!(f)?;
        }
        write!(f, "}}")
    }
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub(super) struct PartitionStats {
    pub(super) n: u64,
    pub(super) cell_mine_tally: Box<[u64]>,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub(super) struct PartitionStatsByMineCount {
    pub(super) unknown_members: Box<[CellIdx]>,
    pub(super) stats_by_mine_count: Vec<(u16, PartitionStats)>,
}

impl PartitionStatsByMineCount {
    pub(super) fn get(&self, mine_count: u16) -> Option<&PartitionStats> {
        let idx = self
            .stats_by_mine_count
            .binary_search_by_key(&mine_count, |(mc, _)| *mc)
            .ok()?;
        Some(&self.stats_by_mine_count[idx].1)
    }
}

#[derive(Debug, Default, Clone)]
pub(super) struct Partition {
    opened_members: Box<[CellIdx]>,
    unknown_members: Box<[CellIdx]>,
    stats: Option<PartitionStatsByMineCount>,
}

impl Partition {
    pub(super) fn new(
        opened_members: impl Into<Box<[CellIdx]>>,
        unknown_members: impl Into<Box<[CellIdx]>>,
    ) -> Partition {
        Partition {
            opened_members: opened_members.into(),
            unknown_members: unknown_members.into(),
            stats: None,
        }
    }

    #[cfg(test)]
    pub(super) fn members(&self) -> impl Iterator<Item = CellIdx> {
        self.opened_members
            .iter()
            .copied()
            .chain(self.unknown_members.iter().copied())
    }

    pub(super) fn opened_members(&self) -> impl Iterator<Item = CellIdx> {
        self.opened_members.iter().copied()
    }

    pub(super) fn unknown_members(&self) -> impl Iterator<Item = CellIdx> {
        self.unknown_members.iter().copied()
    }

    pub(super) fn len(&self) -> u16 {
        let len = self.opened_members.len() + self.unknown_members.len();
        debug_assert!(len < u16::MAX as usize);
        len as u16
    }

    pub(super) fn solve(
        &mut self,
        cells: &[Cell],
        offsets: &[i32; 8],
        width: u32,
    ) -> &PartitionStatsByMineCount {
        self.stats.get_or_insert_with(|| {
            if self.opened_members.len() <= 64 && self.unknown_members.len() <= 64 {
                BitSetPartitionSolver::<1>::new(
                    cells,
                    offsets,
                    width,
                    &self.opened_members,
                    &self.unknown_members,
                )
                .solve_partition()
            } else if self.opened_members.len() <= 128 && self.unknown_members.len() <= 128 {
                BitSetPartitionSolver::<2>::new(
                    cells,
                    offsets,
                    width,
                    &self.opened_members,
                    &self.unknown_members,
                )
                .solve_partition()
            } else {
                unimplemented!()
            }
        })
    }
}

impl Display for Partition {
    fn fmt(&self, f: &mut Formatter<'_>) -> fmt::Result {
        write!(
            f,
            "Partition {{opened_members: [{}], unknown_members: [{}]}}",
            self.opened_members
                .iter()
                .map(|&i| i.val().to_string())
                .collect::<Vec<_>>()
                .join(","),
            self.unknown_members
                .iter()
                .map(|&i| i.val().to_string())
                .collect::<Vec<_>>()
                .join(","),
        )
    }
}

#[derive(Debug, Copy, Clone, Default, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub(super) struct PartitionId(u16);

impl PartitionId {
    pub(super) const ZERO: PartitionId = PartitionId(0);
    pub(super) const ONE: PartitionId = PartitionId(1);
    #[cfg(test)]
    pub(super) const MAX: PartitionId = PartitionId(u16::MAX);
    pub(super) const COMPACT_THRESHOLD: PartitionId = PartitionId(u16::MAX >> 1);

    #[inline]
    #[must_use]
    pub(super) fn inc(&self) -> PartitionId {
        PartitionId(
            self.0
                .checked_add(1)
                .expect("PartitionId overflow: too many partitions"),
        )
    }

    #[inline]
    #[must_use]
    #[cfg(any(test, feature = "debug"))]
    pub(super) fn val(&self) -> u16 {
        self.0
    }
}

impl Display for PartitionId {
    fn fmt(&self, f: &mut Formatter<'_>) -> fmt::Result {
        write!(f, "{}", self.0)
    }
}

#[cfg(test)]
mod tests {
    use crate::{
        MineField, Point,
        solver::{
            display::ColoredMineField,
            partition::{BitSet, BitSetPartitionSolver, PartitionId},
        },
    };

    #[test]
    fn test_partition_id_ops() {
        let mut pid = PartitionId::ZERO;
        assert_eq!(pid.to_string(), "0");
        pid = pid.inc();
        assert_eq!(pid, PartitionId(1));
        pid.0 = PartitionId::COMPACT_THRESHOLD.0;
        assert_eq!(pid, PartitionId::COMPACT_THRESHOLD);
        assert_eq!(PartitionId::COMPACT_THRESHOLD.0, u16::MAX >> 1);

        let overflow = std::panic::catch_unwind(|| {
            let max_pid = PartitionId::MAX;
            _ = max_pid.inc();
        });
        assert!(overflow.is_err());
    }

    #[test]
    fn test_compact_partition_ids() {
        let spec = "1...1
                    .....
                    1...1";
        let mut field = MineField::create(spec);
        assert!(!field.partitions.is_empty());
        let orig_partition_count = field.partitions.len();

        // Artificially elevate next_partition_id to u16::MAX
        field.next_partition_id = PartitionId::MAX;
        // Inject an obsolete cell partition_id that is NOT in field.partitions
        field.cells[9].partition_id.0 = PartitionId::COMPACT_THRESHOLD.0 + 155;

        field.compact_partition();

        assert_eq!(field.partitions.len(), orig_partition_count);
        assert_eq!(field.next_partition_id.0, orig_partition_count as u16 + 1);
        // Dangling partition ID on cell 9 was reset
        assert_eq!(field.cells[9].partition_id.0, 0);

        // All active partition members have IDs <= orig_partition_count
        for &pid in field.partitions.keys() {
            assert!(pid.0 <= orig_partition_count as u16);
        }

        // Solving further when next_partition_id > COMPACT_THRESHOLD automatically triggers
        // compaction
        field.next_partition_id = PartitionId(PartitionId::COMPACT_THRESHOLD.0 + 911);
        field
            .set_cell(crate::Cell {
                point: Point { x: 0, y: 1 },
                value: crate::CellValue::Opened(2),
            })
            .unwrap();

        assert_eq!(field.next_partition_id.0, orig_partition_count as u16 + 2);
    }

    #[test]
    fn masked_partition_solve_n1() {
        let mut field = MineField::create(
            "11.
             ...",
        );
        assert_eq!(field.partitions.len(), 1);

        let partition = field.partitions.values_mut().next().unwrap();

        let mut solver = BitSetPartitionSolver::<1>::new(
            &field.cells,
            &field.neighbor_offsets,
            field.width_with_border,
            &partition.opened_members,
            &partition.unknown_members,
        );

        ColoredMineField::eprintln(&field);
        eprintln!("{solver:#}");

        // there are two distinct unknown-groups: [9,10] and [7,11]. Regardless of the sorting order
        // of unknown_group, this should yield a BitSet of: 0b1010
        assert_eq!(solver.unknown_group_set, BitSet::<1>::from_u64(0b1010));

        // there are two opened cells, both with a missing_mine_count of 1, and both should be
        // referring to each other via their opened_siblings
        assert_eq!(solver.unsolved.len(), 2);
        assert_eq!(solver.unsolved[0].missing_mine_count, 1);
        assert_eq!(solver.unsolved[0].opened_siblings.len(), 1);
        assert_eq!(solver.unsolved[0].opened_siblings.iter().next().unwrap(), 1);
        assert_eq!(solver.unsolved[1].missing_mine_count, 1);
        assert_eq!(solver.unsolved[1].opened_siblings.len(), 1);
        assert_eq!(solver.unsolved[1].opened_siblings.iter().next().unwrap(), 0);

        // The upper left cell has two members in its unknown_set (S | SE), while the upper middle
        // has four (E|SW|S|SW). Due to the group sorting, the upper left's two members *must* be in
        // either positions [0, 1] or [2, 3].
        let ul_idx = if solver.unsolved[0].unknown_set.len() == 2 {
            0
        } else {
            1
        };
        let um_idx = ul_idx ^ 1;

        assert_eq!(solver.unsolved[ul_idx].unknown_set.len(), 2);
        assert!(
            solver.unsolved[ul_idx]
                .unknown_set
                .iter()
                .collect::<Vec<_>>()
                == vec![0, 1]
                || solver.unsolved[ul_idx]
                    .unknown_set
                    .iter()
                    .collect::<Vec<_>>()
                    == vec![2, 3]
        );
        assert_eq!(solver.unsolved[um_idx].unknown_set.len(), 4);
        assert_eq!(
            solver.unsolved[um_idx]
                .unknown_set
                .iter()
                .collect::<Vec<_>>(),
            vec![0, 1, 2, 3]
        );

        let stats = solver.solve_partition();
        eprintln!("{solver:#}");
        assert_eq!(stats.stats_by_mine_count.len(), 1);
        assert_eq!(stats.get(1).unwrap().n, 2);
    }

    /// Exhaustive oracle over all `2^U` mine assignments for a partition, returning
    /// `(mine_count -> (n, cell_mine_tally))` keyed by `CellIdx`.
    fn oracle_solve_partition(
        field: &MineField,
        opened_members: &[crate::solver::CellIdx],
        unknown_members: &[crate::solver::CellIdx],
    ) -> std::collections::BTreeMap<
        u16,
        (
            u128,
            std::collections::HashMap<crate::solver::CellIdx, u128>,
        ),
    > {
        use std::collections::{BTreeMap, HashMap};

        let u = unknown_members.len();
        assert!(u <= 20, "oracle is only intended for small partitions");
        let unknown_pos: HashMap<_, _> = unknown_members
            .iter()
            .enumerate()
            .map(|(i, &idx)| (idx, i))
            .collect();

        let constraints: Vec<(u32, u8)> = opened_members
            .iter()
            .map(|&opened_idx| {
                let cell = field.cells[opened_idx];
                let missing = cell.value.remaining_mines(cell.neighbors) as u8;
                let mut mask = 0u32;
                for n_idx in
                    opened_idx.neighbor_iter(&field.neighbor_offsets, cell.neighbors.unknown())
                {
                    mask |= 1u32 << unknown_pos[&n_idx];
                }
                (mask, missing)
            })
            .collect();

        let mut expected: BTreeMap<u16, (u128, HashMap<crate::solver::CellIdx, u128>)> =
            BTreeMap::new();
        for assign in 0u32..(1u32 << u) {
            if constraints
                .iter()
                .all(|&(mask, target)| (assign & mask).count_ones() as u8 == target)
            {
                let mc = assign.count_ones() as u16;
                let entry = expected.entry(mc).or_insert_with(|| {
                    (0, unknown_members.iter().map(|&idx| (idx, 0u128)).collect())
                });
                entry.0 += 1;
                for (bit, &idx) in unknown_members.iter().enumerate() {
                    if (assign >> bit) & 1 != 0 {
                        *entry.1.get_mut(&idx).unwrap() += 1;
                    }
                }
            }
        }
        expected
    }

    fn assert_partition_matches_oracle(field: &mut MineField) {
        use std::collections::{BTreeMap, HashSet};

        let mut partitions = std::mem::take(&mut field.partitions);
        assert!(
            !partitions.is_empty(),
            "expected at least one unsolved partition on board:\n{field}"
        );

        for partition in partitions.values_mut() {
            let opened: Vec<_> = partition.opened_members().collect();
            let unknown: Vec<_> = partition.unknown_members().collect();
            let expected = oracle_solve_partition(field, &opened, &unknown);

            let stats = partition.solve(
                &field.cells,
                &field.neighbor_offsets,
                field.width_with_border,
            );

            let solver_unknown_set: HashSet<_> = stats.unknown_members.iter().copied().collect();
            let part_unknown_set: HashSet<_> = unknown.iter().copied().collect();
            assert_eq!(stats.unknown_members.len(), unknown.len());
            assert_eq!(solver_unknown_set, part_unknown_set);

            let mut actual: BTreeMap<u16, (u128, std::collections::HashMap<_, u128>)> =
                BTreeMap::new();
            let mut prev_mc = None;
            for (mc, pstats) in &stats.stats_by_mine_count {
                if let Some(prev) = prev_mc {
                    assert!(prev < *mc, "stats_by_mine_count must be strictly sorted");
                }
                prev_mc = Some(*mc);
                assert!(
                    pstats.n > 0,
                    "zero-solution mine count bucket must not be recorded"
                );
                assert_eq!(pstats.cell_mine_tally.len(), stats.unknown_members.len());
                let tallies = stats
                    .unknown_members
                    .iter()
                    .copied()
                    .zip(pstats.cell_mine_tally.iter().map(|&t| u128::from(t)))
                    .collect();
                actual.insert(*mc, (u128::from(pstats.n), tallies));
            }

            assert_eq!(actual, expected, "mismatch on board:\n{field}");
        }

        field.partitions = partitions;
    }

    #[test]
    fn test_bitset_and_permutation_iterator_edge_cases() {
        let mut bs2 = BitSet::<2>::ZERO;
        assert!(!bs2.bit(0));
        assert!(!bs2.bit(63));
        assert!(!bs2.bit(64));
        assert!(!bs2.bit(127));

        bs2.set_bit(3);
        bs2.set_bit(63);
        bs2.set_bit(64);
        bs2.set_bit(127);
        assert!(bs2.bit(3));
        assert!(bs2.bit(63));
        assert!(bs2.bit(64));
        assert!(bs2.bit(127));
        assert!(!bs2.bit(65));
        assert_eq!(bs2.len(), 4);
        assert_eq!(bs2.iter().collect::<Vec<_>>(), vec![3, 63, 64, 127]);

        bs2.clear_bit(64);
        assert!(!bs2.bit(64));
        assert_eq!(bs2.iter().collect::<Vec<_>>(), vec![3, 63, 127]);

        // Empty mask with k = 0 yields 1 empty set; k > 0 yields 0 sets
        assert_eq!(
            BitSet::<1>::ZERO.permutate(0).collect::<Vec<_>>(),
            vec![BitSet::<1>::ZERO]
        );
        assert_eq!(BitSet::<1>::ZERO.permutate(1).count(), 0);

        // k == popcount yields mask once; k > popcount yields 0 sets
        let m1 = BitSet::<1>::from_u64(0b10110);
        assert_eq!(m1.permutate(3).collect::<Vec<_>>(), vec![m1]);
        assert_eq!(m1.permutate(4).count(), 0);

        // Permutations crossing 64-bit word boundary (bits [62, 63, 64, 65] choose 2 => 6 unique
        // sets)
        let mut boundary = BitSet::<2>::ZERO;
        for b in [62, 63, 64, 65] {
            boundary.set_bit(b);
        }
        let perms: Vec<_> = boundary.permutate(2).collect();
        assert_eq!(perms.len(), 6);
        let unique: std::collections::BTreeSet<_> = perms.iter().copied().collect();
        assert_eq!(unique.len(), 6);
        for p in perms {
            assert_eq!(p.len(), 2);
            assert_eq!(p & boundary, p);
        }
    }

    #[test]
    fn test_bitset_partition_solver_matches_oracle_across_patterns() {
        let specs = [
            // Single shared pair + wing
            "11.
             ...",
            // 1-2-1 edge frontier (single unique solution at 2 mines, unforced per-cell)
            "121
             ...",
            // 1-2-2-1 edge frontier
            "1221
             ....",
            // Multiple valid mine counts & unknown equivalence groups (corners + interior)
            "1...1
             .....
             1...1",
            // Asymmetric multi-group L/pocket with multiple valid mine counts
            "12.
             1..
             ...",
            // Interior wall breaking symmetry + known pre-flagged mine
            "1@2.
             ..*.
             ....",
            // 3x3 ring around a center unknown, multiple mine counts (1, 2, 3, ...)
            ".1.
             1.1
             .1.",
            // Larger diamond frontier (12+ unknowns) with 1/2/3 constraints
            "..1..
             .121.
             12.21
             .121.
             ..1..",
        ];

        for spec in specs {
            let mut field = MineField::create(spec);
            assert_partition_matches_oracle(&mut field);
        }
    }

    #[test]
    fn test_bitset_partition_solver_unsatisfiable_partition_has_no_solutions() {
        // Every clue is locally consistent (1<3, 1<3, 1<3, 2<3) so basic solving makes no progress,
        // yet N+S = 3 != W+E = 2 has zero valid global solutions.
        let mut field = MineField::create(
            ".1.
             1.1
             .2.",
        );
        assert_eq!(field.partitions.len(), 1);
        assert_partition_matches_oracle(&mut field);
        let stats = field.partitions.values_mut().next().unwrap().solve(
            &field.cells,
            &field.neighbor_offsets,
            field.width_with_border,
        );
        assert!(stats.stats_by_mine_count.is_empty());
        assert!(stats.get(0).is_none());
    }

    #[test]
    fn test_bitset_partition_solver_n2_over_64_members() {
        // 71x2 board with row 0 all '1's and row 1 all unknown:
        // 71 % 3 == 2 gives 71 opened clues (>64) and 71 unknown cells (>64), forcing
        // BitSetPartitionSolver<2>, with two valid 24-mine solutions: {i % 3 == 0} and {i % 3 ==
        // 1}.
        let width = 71usize;
        let spec = format!("{}\n{}", "1".repeat(width), ".".repeat(width));
        let mut field = MineField::create(&spec);
        assert_eq!(field.partitions.len(), 1);

        let partition = field.partitions.values_mut().next().unwrap();
        assert_eq!(partition.opened_members.len(), width);
        assert_eq!(partition.unknown_members.len(), width);

        let stats = partition.solve(
            &field.cells,
            &field.neighbor_offsets,
            field.width_with_border,
        );
        assert_eq!(stats.stats_by_mine_count.len(), 1);
        let pstats = stats.get(24).expect("expected 24-mine bucket");
        assert_eq!(pstats.n, 2);
        assert_eq!(pstats.cell_mine_tally.len(), width);

        for (i, &cell_idx) in stats.unknown_members.iter().enumerate() {
            let x = (cell_idx.val() % field.width_with_border - 1) as usize;
            let expected_tally = if x % 3 == 2 { 0 } else { 1 };
            assert_eq!(
                pstats.cell_mine_tally[i], expected_tally,
                "unexpected tally at col {x}"
            );
        }
    }

    #[test]
    fn test_bitset_shifts() {
        // N = 1
        let a = BitSet::<1>::from_u64(0x1234_5678_9abc_def0);
        assert_eq!(a << 0, a);
        assert_eq!(a >> 0, a);
        assert_eq!(a << 4, BitSet::<1>::from_u64(0x2345_6789_abcd_ef00));
        assert_eq!(a >> 4, BitSet::<1>::from_u64(0x0123_4567_89ab_cdef));
        // assert_eq!(a << 64, BitSet::<1>::ZERO);
        // assert_eq!(a >> 64, BitSet::<1>::ZERO);

        let mut ma = a;
        ma <<= 4;
        assert_eq!(ma, BitSet::<1>::from_u64(0x2345_6789_abcd_ef00));
        ma >>= 4;
        assert_eq!(ma, BitSet::<1>::from_u64(0x0234_5678_9abc_def0));

        // N = 2 across 64-bit word boundary
        let b = BitSet::<2>([0x8000_0000_0000_0001, 0x0000_0000_0000_0003]);
        assert_eq!(b << 0, b);
        assert_eq!(b >> 0, b);
        assert_eq!(
            b << 1,
            BitSet::<2>([0x0000_0000_0000_0002, 0x0000_0000_0000_0007])
        );
        assert_eq!(
            b >> 1,
            BitSet::<2>([0xc000_0000_0000_0000, 0x0000_0000_0000_0001])
        );
        assert_eq!(b << 64, BitSet::<2>([0, 0x8000_0000_0000_0001]));
        assert_eq!(b >> 64, BitSet::<2>([0x0000_0000_0000_0003, 0]));
        assert_eq!(b << 65, BitSet::<2>([0, 0x0000_0000_0000_0002]));
        assert_eq!(b >> 65, BitSet::<2>([0x0000_0000_0000_0001, 0]));
        // assert_eq!(b << 128, BitSet::<2>::ZERO);
        // assert_eq!(b >> 128, BitSet::<2>::ZERO);

        let mut mb = b;
        mb <<= 1;
        assert_eq!(
            mb,
            BitSet::<2>([0x0000_0000_0000_0002, 0x0000_0000_0000_0007])
        );
        mb = b;
        mb >>= 1;
        assert_eq!(
            mb,
            BitSet::<2>([0xc000_0000_0000_0000, 0x0000_0000_0000_0001])
        );
        mb = b;
        mb <<= 64;
        assert_eq!(mb, BitSet::<2>([0, 0x8000_0000_0000_0001]));
        mb = b;
        mb >>= 64;
        assert_eq!(mb, BitSet::<2>([0x0000_0000_0000_0003, 0]));

        // N = 3 chained multi-word shift (must not overwrite adjacent source words)
        let c = BitSet::<3>([
            0x8000_0000_0000_0000,
            0x8000_0000_0000_0001,
            0x0000_0000_0000_0002,
        ]);
        assert_eq!(
            c << 1,
            BitSet::<3>([0, 0x0000_0000_0000_0003, 0x0000_0000_0000_0005])
        );
        assert_eq!(
            c >> 1,
            BitSet::<3>([
                0xc000_0000_0000_0000,
                0x4000_0000_0000_0000,
                0x0000_0000_0000_0001
            ])
        );
        let mut mc = c;
        mc <<= 1;
        assert_eq!(
            mc,
            BitSet::<3>([0, 0x0000_0000_0000_0003, 0x0000_0000_0000_0005])
        );
        mc = c;
        mc >>= 1;
        assert_eq!(
            mc,
            BitSet::<3>([
                0xc000_0000_0000_0000,
                0x4000_0000_0000_0000,
                0x0000_0000_0000_0001
            ])
        );
    }

    #[test]
    #[ignore = "requires #2 (canonical group permutations) and #3 (group tally averaging)"]
    fn test_bitset_partition_solver_unknown_groups_size3_plus() {
        let specs = [
            // Single clue touching a size-3 unknown group
            "1.
             ..",
            // Two coupled clues forming a size-2 group and a size-5 group
            "1..
             .2.
             ...",
        ];

        for spec in specs {
            let mut field = MineField::create(spec);
            assert_partition_matches_oracle(&mut field);
        }
    }
}
