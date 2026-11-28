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

#[derive(Debug, Default, Copy, Clone)]
struct UnsolvedCell<const N: usize> {
    idx: CellIdx,
    remaining_mines: u8,
    unknown_groups: BitSet<N>,
    opened_siblings: BitSet<N>,
    solution_count: u8,
    unknown_count: u8,
}

impl<const N: usize> Display for UnsolvedCell<N> {
    fn fmt(&self, f: &mut Formatter<'_>) -> fmt::Result {
        write!(f, "{{")?;
        write!(f, "idx: {}, ", self.idx)?;
        write!(f, "remaining_mines: {}, ", self.remaining_mines)?;
        write!(f, "unknown_count: {}, ", self.unknown_count)?;
        write!(f, "unknown_groups: {}, ", self.unknown_groups)?;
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
    groups_locked: BitSet<N>,
    opened_locked: BitSet<N>,
    // A bitset identifying which unknown cells can be treated as a single group (i.e. cells that
    // share the exact same set of opened neighbors). For each bit set, the corresponding entry in
    // `unknown_members` belongs to the same group as the preceeding entry.
    unknown_groups: Box<[UnknownGroup]>,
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

        let mut unknown_to_group_map =
            HashMap::with_capacity_and_hasher(unknown_members.len(), FastNumberHasherBuilder);
        let mut unknown_groups = Vec::with_capacity(unknown_members.len());

        let mut last_opened_id = 0u32;
        for (i, idx) in unknown_members.iter().enumerate() {
            let opened_id = opened_id_map[idx];
            if opened_id != last_opened_id {
                unknown_to_group_map.insert(idx, unknown_groups.len());
                unknown_groups.push(UnknownGroup {
                    start: i as u8,
                    len: 1,
                });
                last_opened_id = opened_id;
            } else {
                unknown_to_group_map.insert(idx, unknown_groups.len() - 1);
                let unknown_group = unknown_groups.last_mut().unwrap();
                unknown_group.len += 1;
            };
        }

        let mut ordered_by_solutions = BTreeSet::new();

        let mut unsolved = Vec::with_capacity(opened_members.len());
        for (id, &opened_idx) in opened_members.iter().enumerate() {
            let cell = cells[opened_idx];
            let remaining_mines = cell.value.remaining_mines(cell.neighbors) as u8;
            let unknown_count = cell.neighbors.unknown().len();

            let mut unknown_groups = BitSet::<N>::ZERO;
            let mut opened_siblings = BitSet::<N>::ZERO;
            for unknown_idx in opened_idx.neighbor_iter(offsets, cell.neighbors.unknown()) {
                // Note: this work is being duplicated for all members in an unknown_group
                unknown_groups.set_bit(unknown_to_group_map[&unknown_idx]);
                let unknown_cell = cells[unknown_idx];
                for sibling_opened_idx in
                    unknown_idx.neighbor_iter(offsets, unknown_cell.neighbors.opened())
                {
                    if sibling_opened_idx != opened_idx {
                        opened_siblings.set_bit(opened_map[&sibling_opened_idx]);
                    }
                }
            }

            let solution_count = choose(cell.neighbors.unknown().len(), remaining_mines);

            unsolved.push(UnsolvedCell {
                idx: opened_idx,
                unknown_groups,
                opened_siblings,
                remaining_mines,
                solution_count,
                unknown_count,
            });

            ordered_by_solutions.insert(CellOrdering {
                id: id as u16,
                solution_count,
            });
        }

        Self {
            groups_locked: BitSet::<N>::default(),
            opened_locked: BitSet::<N>::default(),
            unknown_members,
            unsolved: unsolved.into(),
            unknown_groups: unknown_groups.into(),
            solution_tallies: Vec::with_capacity(5),
            ordered_by_solutions,
        }
    }

    fn solve_partition(&mut self) -> PartitionStatsByMineCount {
        #[cfg(feature = "debug")]
        {
            eprintln!("Solving partition:\n{self:#}");
        }
        self.solve_helper(BitSet::<N>::ZERO, 1);
        #[cfg(feature = "debug")]
        {
            eprintln!("Solved partition:\n{self:#}");
        }

        // distribute unknown_group mines
        for UnknownGroup { start, len } in self.unknown_groups.iter().filter(|g| g.len > 1).copied()
        {
            for (
                _,
                PartitionStats {
                    cell_mine_tally, ..
                },
            ) in self.solution_tallies.iter_mut()
            {
                let start = start as usize;
                let len = len as usize;
                let mut tally = 0;
                for &mine_tally in &cell_mine_tally[start..start + len] {
                    tally += mine_tally;
                }
                tally /= len as u64;
                for mine_tally in &mut cell_mine_tally[start..start + len] {
                    *mine_tally = tally;
                }
            }
        }

        let mut stats_by_mine_count = self.solution_tallies.clone();
        stats_by_mine_count.sort_unstable_by_key(|(mine_count, _)| *mine_count);

        PartitionStatsByMineCount {
            unknown_members: self.unknown_members.clone(),
            stats_by_mine_count,
        }
    }

    fn solve_helper(&mut self, mines: BitSet<N>, multiplier: u64) {
        // local processing caches
        let mut groups = [UnknownGroup::default(); 9];
        let mut suffix_caps = [0u8; 9];
        let mut siblings = [(0u16, 0u8, 0u8, 0u8); 20];

        if let Some(CellOrdering { id, solution_count }) = self.ordered_by_solutions.pop_first() {
            #[cfg(feature = "debug")]
            {
                eprintln!(
                    "Solving - pop opened: id: {id}, multiplier: {multiplier}, mines: {mines}"
                );
            }
            self.opened_locked.set_bit(id as usize);

            let unsolved = &self.unsolved[id as usize];

            let mut group_len = 0;
            let unknown_groups = unsolved.unknown_groups & !self.groups_locked;
            for (i, group_idx) in unknown_groups.iter().enumerate() {
                group_len += 1;
                groups[i] = self.unknown_groups[group_idx as usize];
                self.groups_locked.set_bit(group_idx as usize);
            }

            if group_len == 0 {
                // nothing more to do on this path
                self.solve_helper(mines, multiplier);
                self.ordered_by_solutions
                    .insert(CellOrdering { id, solution_count });
                self.opened_locked.clear_bit(id as usize);
                return;
            }

            suffix_caps[group_len - 1] = 0;
            for i in (0..group_len - 1).rev() {
                suffix_caps[i] = suffix_caps[i + 1] + groups[i + 1].len;
            }

            let mut sibling_count = 0;
            for sibling_idx in (unsolved.opened_siblings & !self.opened_locked).iter() {
                let sibling = self.unsolved[sibling_idx as usize];
                siblings[sibling_count] = (
                    sibling_idx as u16,
                    sibling.remaining_mines,
                    sibling.unknown_count,
                    sibling.solution_count,
                );
                sibling_count += 1;
            }
            let siblings = &siblings[..sibling_count];

            Self::visit_group_assignments(
                &groups[..group_len],
                &suffix_caps[..group_len],
                0,
                unsolved.remaining_mines,
                mines,
                multiplier,
                &mut |mines, multiplier: u64| {
                    for &(sibling_idx, remaining_mines, unknown_count, _) in siblings.iter() {
                        let sibling = &mut self.unsolved[sibling_idx as usize];
                        sibling.remaining_mines = remaining_mines;
                        sibling.unknown_count = unknown_count;
                        for unknown_group_idx in (sibling.unknown_groups & unknown_groups).iter() {
                            let unknown_group = self.unknown_groups[unknown_group_idx as usize];
                            let group_mine_count = (unknown_group.as_mask() & mines).len() as u8;
                            if group_mine_count > sibling.remaining_mines {
                                // too many mines - this is an invalid path
                                return;
                            }
                            sibling.remaining_mines -= group_mine_count;
                            sibling.unknown_count -= unknown_group.len;
                        }
                        if sibling.unknown_count < sibling.remaining_mines {
                            // not enough spaces for remaining mines - invalid path
                            return;
                        }

                        // TODO: optimize path for remaining_mines == 0 || remaining_mines ==
                        // unknown_count

                        let old_solution_count = sibling.solution_count;
                        sibling.solution_count =
                            choose(sibling.unknown_count, sibling.remaining_mines);
                        if old_solution_count != sibling.solution_count {
                            self.ordered_by_solutions.remove(&CellOrdering {
                                id: sibling_idx,
                                solution_count: old_solution_count,
                            });
                            self.ordered_by_solutions.insert(CellOrdering {
                                id: sibling_idx,
                                solution_count: sibling.solution_count,
                            });
                        }
                    }
                    self.solve_helper(mines, multiplier);
                },
            );

            // restore siblings
            for &(sibling_idx, remaining_mines, unknown_count, solution_count) in siblings.iter() {
                let sibling = &mut self.unsolved[sibling_idx as usize];
                let old_solution_count = sibling.solution_count;
                sibling.remaining_mines = remaining_mines;
                sibling.unknown_count = unknown_count;
                sibling.solution_count = solution_count;
                if sibling.solution_count != old_solution_count {
                    self.ordered_by_solutions.remove(&CellOrdering {
                        id: sibling_idx,
                        solution_count: old_solution_count,
                    });
                    self.ordered_by_solutions.insert(CellOrdering {
                        id: sibling_idx,
                        solution_count: sibling.solution_count,
                    });
                }
            }

            for i in unknown_groups.iter() {
                self.groups_locked.clear_bit(i as usize);
            }

            self.ordered_by_solutions
                .insert(CellOrdering { id, solution_count });
            self.opened_locked.clear_bit(id as usize);
        } else {
            self.record_tally(multiplier, mines);
        }
    }

    // Given the <= 8 unlocked groups `[(start_bit, group_len)]` for this clue:
    // Precompute suffix_cap[g] = 0; suffix_cap[j] = suffix_cap[j + 1] + groups[j].len
    fn visit_group_assignments(
        groups: &[UnknownGroup], // (start_bit, group_len), len <= 8
        suffix_cap: &[u8],       // remaining max capacity from j..g
        j: usize,
        rem_mines: u8,
        cur_set: BitSet<N>,
        cur_mult: u64,
        on_assignment: &mut impl FnMut(BitSet<N>, u64),
    ) {
        #[cfg(feature = "debug")]
        {
            eprintln!("Visiting group assignments:");
            eprintln!(
                "  groups: [{}],",
                groups
                    .iter()
                    .map(|i| i.to_string())
                    .collect::<Vec<_>>()
                    .join(",")
            );
            eprintln!(
                "  suffix_caps: [{}],",
                suffix_cap
                    .iter()
                    .map(|i| i.to_string())
                    .collect::<Vec<_>>()
                    .join(",")
            );
            eprintln!("  j: {j},");
            eprintln!("  rem_mines: {rem_mines},");
            eprintln!("  cur_set: {cur_set},");
            eprintln!("  cur_mult: {cur_mult}");
        }
        if j == groups.len() {
            on_assignment(cur_set, cur_mult);
            return;
        }
        let UnknownGroup { start, len } = groups[j];
        let min_c = rem_mines.saturating_sub(suffix_cap[j]);
        let max_c = rem_mines.min(len);
        for c in min_c..=max_c {
            let mut next_set = cur_set;
            // Set first `c` bits starting at `start` (for len <= 8; or read precomputed prefix[c])
            for offset in 0..c {
                next_set.set_bit((start + offset) as usize);
            }
            Self::visit_group_assignments(
                groups,
                suffix_cap,
                j + 1,
                rem_mines - c,
                next_set,
                cur_mult * choose(len, c) as u64,
                on_assignment,
            );
        }
    }

    fn record_tally(&mut self, count: u64, mines: BitSet<N>) {
        let mine_count = mines.len() as u16;
        #[cfg(feature = "debug")]
        {
            eprintln!(
                "Recording tally: count: {count}, mine_count: {mine_count}, mines: {}",
                mines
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
        for i in mines.iter() {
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
        write!(f, "{spacer}groups_locked: {},", self.groups_locked)?;
        write!(f, "{spacer}opened_locked: {},", self.opened_locked)?;
        write!(
            f,
            "{spacer}unknown_groups: [{}],",
            self.unknown_groups
                .iter()
                .map(|i| i.to_string())
                .collect::<Vec<_>>()
                .join(",")
        )?;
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

#[derive(Debug, Default, Clone, Copy)]
struct UnknownGroup {
    start: u8,
    len: u8,
}

impl UnknownGroup {
    fn as_mask<const N: usize>(&self) -> BitSet<N> {
        ((BitSet::<N>::ONE << self.len as usize) - BitSet::<N>::ONE) << self.start as usize
    }
}

impl Display for UnknownGroup {
    fn fmt(&self, f: &mut Formatter<'_>) -> fmt::Result {
        write!(f, "{{start: {}, len: {}}}", self.start, self.len)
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
        solver::partition::{BitSet, PartitionId},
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
        assert!(std::panic::catch_unwind(|| a << 64).is_err());
        assert!(std::panic::catch_unwind(|| a >> 64).is_err());

        let mut ma = a;
        ma <<= 4;
        assert_eq!(ma, BitSet::<1>::from_u64(0x2345_6789_abcd_ef00));
        ma >>= 4;
        assert_eq!(ma, BitSet::<1>::from_u64(0x0234_5678_9abc_def0));
        assert!(
            std::panic::catch_unwind(|| {
                let mut x = a;
                x <<= 64;
            })
            .is_err()
        );
        assert!(
            std::panic::catch_unwind(|| {
                let mut x = a;
                x >>= 64;
            })
            .is_err()
        );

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
        assert!(std::panic::catch_unwind(|| b << 128).is_err());
        assert!(std::panic::catch_unwind(|| b >> 128).is_err());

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

    #[test]
    fn test_bitset_partition_solver_deep_tree_and_max_siblings() {
        let deep_specs = [
            // Multi-level branching chain with overlapping clues and backtracks
            "12221
             .....",
            // Coupled 4x3 frontier exercising multi-branch sibling restore + group_len == 0
            "12.1
             ....
             .12.",
            // 5x3 pocket with multiple mine counts and branching depth >= 3
            ".121.
             1...1
             .....",
            // Interlocking 4x3 loop of 1s and 2s
            "1.2.
             .2.1
             1.1.",
        ];

        for spec in deep_specs {
            let mut field = MineField::create(spec);
            assert_partition_matches_oracle(&mut field);
        }

        // Center (3,3)=2 has 4 unknown corners (NW, NE, SW, SE) adjacent to 20 opened siblings
        // (the geometric maximum in 2D Minesweeper), all left unsolved by basic propagation.
        let mut max_sibling_field = MineField::create(
            "*.*.*.*
             .42324.
             *2.1.2*
             .31213.
             *2.1.2*
             .42324.
             *.*.*.*",
        );
        assert_eq!(max_sibling_field.partitions.len(), 1);
        let center_idx = max_sibling_field.cell_idx(Point { x: 3, y: 3 });
        let partition = max_sibling_field.partitions.values().next().unwrap();
        let solver = super::BitSetPartitionSolver::<1>::new(
            &max_sibling_field.cells,
            &max_sibling_field.neighbor_offsets,
            max_sibling_field.width_with_border,
            &partition.opened_members,
            &partition.unknown_members,
        );
        let center_unsolved = solver
            .unsolved
            .iter()
            .find(|u| u.idx == center_idx)
            .expect("center clue must be in partition");
        assert_eq!(center_unsolved.opened_siblings.len(), 20);
        assert_partition_matches_oracle(&mut max_sibling_field);
    }
}
