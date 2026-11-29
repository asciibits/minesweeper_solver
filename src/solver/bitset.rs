use std::{
    array,
    fmt::{self, Display, Formatter},
    ops::{
        Add, AddAssign, BitAnd, BitAndAssign, BitOr, BitOrAssign, BitXor, BitXorAssign, Not, Shl,
        ShlAssign, Shr, ShrAssign, Sub, SubAssign,
    },
};

use crate::solver::grid::BinaryIterator;

#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord)]
pub(super) struct BitSet<const N: usize>([u64; N]);

impl<const N: usize> BitSet<N> {
    pub(super) const ZERO: Self = Self([0u64; N]);
    pub(super) const ONE: Self = const {
        let mut val = Self::ZERO;
        val.0[0] = 1;
        val
    };
    #[cfg(test)]
    pub(super) fn from_u64(bits: u64) -> BitSet<N> {
        let mut bitset = Self::ZERO;
        bitset.0[0] = bits;
        bitset
    }

    #[cfg(test)]
    pub(super) fn bit(&self, bit: usize) -> bool {
        self.0[bit >> 6] & 1 << (bit & 0x3f) != 0
    }

    pub(super) fn set_bit(&mut self, bit: usize) {
        self.0[bit >> 6] |= 1 << (bit & 0x3f);
    }

    pub(super) fn clear_bit(&mut self, bit: usize) {
        self.0[bit >> 6] &= !(1 << (bit & 0x3f));
    }

    pub(super) fn len(&self) -> u32 {
        self.0.iter().fold(0, |acc, v| acc + v.count_ones())
    }

    pub(super) fn pop_min_bit(&mut self) -> Option<u8> {
        let mut skip = 0;
        while skip < N && self.0[skip] == 0 {
            skip += 1;
        }
        if skip == N {
            None
        } else {
            let t = self.0[skip];
            self.0[skip] &= t - 1;
            Some(skip as u8 * 64 + t.trailing_zeros() as u8)
        }
    }

    pub(super) fn iter(&self) -> impl Iterator<Item = u32> {
        self.0
            .iter()
            .enumerate()
            .flat_map(|(i, &v)| BinaryIterator(v).map(move |vi| vi + i as u32 * 64))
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

#[cfg(test)]
mod test {
    use crate::solver::bitset::BitSet;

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
}
