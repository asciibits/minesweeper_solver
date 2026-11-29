use std::{
    fmt::{self, Display, Formatter},
    ops::{
        Add, AddAssign, BitAnd, BitAndAssign, BitOr, BitOrAssign, BitXor, BitXorAssign, Not, Shl,
        ShlAssign, Shr, ShrAssign, Sub, SubAssign,
    },
};

pub(super) trait BitWord:
    Copy
    + Eq
    + Default
    + BitAnd<Output = Self>
    + BitAndAssign
    + BitOr<Output = Self>
    + BitOrAssign
    + BitXor<Output = Self>
    + BitXorAssign
    + Not<Output = Self>
    + Shl<u8, Output = Self>
    + ShlAssign<u8>
    + Shr<u8, Output = Self>
    + ShrAssign<u8>
    + Add<Output = Self>
    + AddAssign
    + Sub<Output = Self>
    + SubAssign
{
    const ZERO: Self;
    const ONE: Self;
    fn count_ones(self) -> u8;
    fn trailing_zeros(self) -> u8;
}

macro_rules! impl_bit_word {
    ($($ty:ty),+ $(,)?) => {
        $(
            impl BitWord for $ty {
                const ZERO: Self = 0;
                const ONE: Self = 1;

                #[inline]
                fn count_ones(self) -> u8 {
                    <$ty>::count_ones(self) as u8
                }

                #[inline]
                fn trailing_zeros(self) -> u8 {
                    <$ty>::trailing_zeros(self) as u8
                }
            }
        )+
    };
}

impl_bit_word!(u8, u16, u32, u64, u128);

#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub(super) struct BitSet<T>(T);

impl<T: BitWord> BitSet<T> {
    pub(super) const ZERO: Self = Self(T::ZERO);
    pub(super) const ONE: Self = Self(T::ONE);

    #[cfg(test)]
    #[inline]
    pub(super) fn bit(&self, bit: u8) -> bool {
        (self.0 & (T::ONE << bit)) != T::ZERO
    }

    #[inline]
    pub(super) fn set_bit(&mut self, bit: u8) {
        self.0 |= T::ONE << bit;
    }

    #[inline]
    pub(super) fn clear_bit(&mut self, bit: u8) {
        self.0 &= !(T::ONE << bit);
    }

    #[inline]
    pub(super) fn len(&self) -> u8 {
        self.0.count_ones()
    }

    #[inline]
    pub(super) fn pop_min_bit(&mut self) -> Option<u8> {
        if self.0 == T::ZERO {
            None
        } else {
            let bit = self.0.trailing_zeros();
            self.0 &= self.0 - T::ONE;
            Some(bit)
        }
    }

    #[inline]
    pub(super) fn iter(&self) -> BitSetIterator<T> {
        BitSetIterator(self.0)
    }
}

macro_rules! define_bit_op_fn {
    ($trait_name:ident, $fn_name:ident, $assign_trait_name:ident, $assign_fn_name: ident) => {
        impl<T: BitWord> $trait_name for BitSet<T> {
            type Output = Self;

            #[inline]
            fn $fn_name(self, rhs: Self) -> Self::Output {
                Self(self.0.$fn_name(rhs.0))
            }
        }

        impl<T: BitWord> $assign_trait_name for BitSet<T> {
            #[inline]
            fn $assign_fn_name(&mut self, rhs: Self) {
                self.0.$assign_fn_name(rhs.0);
            }
        }
    };
}
macro_rules! define_shift_op_fn {
    ($trait_name:ident, $fn_name:ident, $assign_trait_name:ident, $assign_fn_name: ident) => {
        impl<T: BitWord> $trait_name<u8> for BitSet<T> {
            type Output = Self;

            #[inline]
            fn $fn_name(self, rhs: u8) -> Self::Output {
                Self(self.0.$fn_name(rhs))
            }
        }

        impl<T: BitWord> $assign_trait_name<u8> for BitSet<T> {
            #[inline]
            fn $assign_fn_name(&mut self, rhs: u8) {
                self.0.$assign_fn_name(rhs);
            }
        }
    };
}

define_bit_op_fn!(BitXor, bitxor, BitXorAssign, bitxor_assign);
define_bit_op_fn!(BitOr, bitor, BitOrAssign, bitor_assign);
define_bit_op_fn!(BitAnd, bitand, BitAndAssign, bitand_assign);
define_bit_op_fn!(Add, add, AddAssign, add_assign);
define_bit_op_fn!(Sub, sub, SubAssign, sub_assign);
define_shift_op_fn!(Shr, shr, ShrAssign, shr_assign);
define_shift_op_fn!(Shl, shl, ShlAssign, shl_assign);

impl<T: BitWord> Not for BitSet<T> {
    type Output = BitSet<T>;

    fn not(self) -> Self::Output {
        Self(!self.0)
    }
}

impl<T: BitWord> Display for BitSet<T> {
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

/// An iterator that yields the 0-based bit indices of all `1` bits in a binary number,
/// from least significant to most significant bit.
///
/// For example, `11` (`0b1011`) yields `0`, `1`, `3`.
#[derive(Debug, Clone, Copy)]
pub(super) struct BitSetIterator<T>(pub(super) T);

impl<T: BitWord> Iterator for BitSetIterator<T> {
    type Item = u8;

    #[inline]
    fn next(&mut self) -> Option<Self::Item> {
        if self.0 == T::ZERO {
            return None;
        }
        let t = self.0;
        self.0 &= t - T::ONE;
        Some(t.trailing_zeros())
    }
    fn size_hint(&self) -> (usize, Option<usize>) {
        let len = self.0.count_ones() as usize;
        (len, Some(len))
    }
}

impl<T: BitWord> ExactSizeIterator for BitSetIterator<T> {}

#[cfg(test)]
mod test {
    use super::BitSet;

    #[test]
    fn test_bitset_bit_ops_pop_and_iter() {
        // u64 edge bits (0 and 63)
        let mut s64 = BitSet::<u64>::ZERO;
        assert_eq!(s64.len(), 0);
        assert_eq!(s64.pop_min_bit(), None);
        assert_eq!(s64.to_string(), "[]");

        s64.set_bit(63);
        s64.set_bit(0);
        assert!(s64.bit(0));
        assert!(s64.bit(63));
        assert!(!s64.bit(1));
        assert_eq!(s64.len(), 2);
        assert_eq!(s64.to_string(), "[0,63]");

        let iter64 = s64.iter();
        assert_eq!(iter64.collect::<Vec<_>>(), vec![0, 63]);

        assert_eq!(s64.pop_min_bit(), Some(0));
        assert_eq!(s64.pop_min_bit(), Some(63));
        assert_eq!(s64.pop_min_bit(), None);

        // u128 across the 64-bit word boundary (0, 63, 64, 127)
        let mut s128 = BitSet::<u128>::ZERO;
        for b in [127, 64, 63, 0] {
            s128.set_bit(b);
        }
        assert_eq!(s128.len(), 4);
        assert_eq!(s128.to_string(), "[0,63,64,127]");
        assert_eq!(s128.iter().collect::<Vec<_>>(), vec![0, 63, 64, 127]);

        s128.clear_bit(63);
        assert!(!s128.bit(63));
        assert_eq!(s128.pop_min_bit(), Some(0));
        assert_eq!(s128.pop_min_bit(), Some(64));
        assert_eq!(s128.pop_min_bit(), Some(127));
        assert_eq!(s128.pop_min_bit(), None);
    }

    #[test]
    fn test_bitset_iterator_exact_size() {
        let mut s = BitSet::<u128>::ZERO;
        s.set_bit(5);
        s.set_bit(64);
        s.set_bit(120);

        let mut iter = super::BitSetIterator(s.0);
        assert_eq!(iter.len(), 3);
        assert_eq!(iter.next(), Some(5));
        assert_eq!(iter.len(), 2);
        assert_eq!(iter.next(), Some(64));
        assert_eq!(iter.len(), 1);
        assert_eq!(iter.next(), Some(120));
        assert_eq!(iter.len(), 0);
        assert_eq!(iter.next(), None);
    }

    #[test]
    fn test_bitset_shifts_and_bounds() {
        // u64 boundary shifts
        let a = BitSet(0x8000_0000_0000_0001u64);
        assert_eq!(a << 0, a);
        assert_eq!(a >> 0, a);
        assert_eq!(a << 63, BitSet(0x8000_0000_0000_0000u64));
        assert_eq!(a >> 63, BitSet(1u64));

        let mut ma = a;
        ma <<= 1;
        assert_eq!(ma, BitSet(2u64));
        ma >>= 1;
        assert_eq!(ma, BitSet(1u64));

        // u128 boundary shifts across bits 63/64 and 127
        let b = BitSet((0x0000_0000_0000_0003u128 << 64) | 0x8000_0000_0000_0001u128);
        assert_eq!(b << 1, BitSet((0x7u128 << 64) | 0x2u128));
        assert_eq!(b >> 1, BitSet((0x1u128 << 64) | 0xc000_0000_0000_0000u128));
        assert_eq!(b << 64, BitSet(0x8000_0000_0000_0001u128 << 64));
        assert_eq!(b >> 64, BitSet(0x3u128));
        assert_eq!(b << 127, BitSet(1u128 << 127));
        assert_eq!(b >> 65, BitSet(0x1u128));

        #[cfg(debug_assertions)]
        {
            assert!(std::panic::catch_unwind(|| a << 64).is_err());
            assert!(std::panic::catch_unwind(|| a >> 64).is_err());
            assert!(
                std::panic::catch_unwind(|| {
                    let mut x = a;
                    x.set_bit(64);
                })
                .is_err()
            );

            assert!(std::panic::catch_unwind(|| b << 128).is_err());
            assert!(std::panic::catch_unwind(|| b >> 128).is_err());
            assert!(
                std::panic::catch_unwind(|| {
                    let mut x = b;
                    x.set_bit(128);
                })
                .is_err()
            );
        }
    }
}
