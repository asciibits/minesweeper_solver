use std::{
    fmt::{self, Display, Formatter},
    marker::PhantomData,
    ops::{
        Add, AddAssign, BitAnd, BitAndAssign, BitOr, BitOrAssign, BitXor, BitXorAssign, Index,
        IndexMut, Not, Range, Shl, ShlAssign, Shr, ShrAssign, Sub, SubAssign,
    },
    slice,
};

pub(super) trait BitIndex: Copy + Eq + Default + fmt::Debug + Display {
    fn from_u8(v: u8) -> Self;
    fn as_u8(self) -> u8;

    #[inline]
    fn index(self) -> usize {
        self.as_u8() as usize
    }
}

impl BitIndex for u8 {
    #[inline]
    fn from_u8(v: u8) -> Self {
        v
    }

    #[inline]
    fn as_u8(self) -> u8 {
        self
    }
}

macro_rules! define_u8_idx {
    ($($vis:vis struct $name:ident;)+) => {
        $(
            #[derive(Debug, Clone, Copy, Default, PartialEq, Eq, PartialOrd, Ord, Hash)]
            #[repr(transparent)]
            $vis struct $name(u8);

            impl $name {
                #[inline]
                #[allow(dead_code)]
                $vis const fn offset(self, delta: u8) -> Self {
                    Self(self.0 + delta)
                }
            }

            impl ::std::fmt::Display for $name {
                fn fmt(&self, f: &mut ::std::fmt::Formatter<'_>) -> ::std::fmt::Result {
                    self.0.fmt(f)
                }
            }

            impl $crate::solver::bitset::BitIndex for $name {
                #[inline]
                fn from_u8(v: u8) -> Self {
                    Self(v)
                }

                #[inline]
                fn as_u8(self) -> u8 {
                    self.0
                }
            }
        )+
    };
}

pub(super) use define_u8_idx;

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
    const BITS: u8;
    const ZERO: Self;
    const ONE: Self;
    fn count_ones(self) -> u8;
    fn trailing_zeros(self) -> u8;
}

macro_rules! impl_bit_word {
    ($($ty:ty),+ $(,)?) => {
        $(
            impl BitWord for $ty {
                const BITS: u8 = <$ty>::BITS as u8;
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

#[derive(PartialEq, Eq)]
#[repr(transparent)]
pub(super) struct BitSet<T, I = u8>(T, PhantomData<fn() -> I>);

impl<T: fmt::Debug, I> fmt::Debug for BitSet<T, I> {
    fn fmt(&self, f: &mut Formatter<'_>) -> fmt::Result {
        f.debug_tuple("BitSet").field(&self.0).finish()
    }
}

impl<T: Clone, I> Clone for BitSet<T, I> {
    #[inline]
    fn clone(&self) -> Self {
        Self(self.0.clone(), PhantomData)
    }
}

impl<T: Copy, I> Copy for BitSet<T, I> {}

impl<T: Default, I> Default for BitSet<T, I> {
    #[inline]
    fn default() -> Self {
        Self(T::default(), PhantomData)
    }
}

impl<T: BitWord, I: BitIndex> BitSet<T, I> {
    pub(super) const ZERO: Self = Self(T::ZERO, PhantomData);

    #[cfg(test)]
    #[inline]
    pub(super) const fn from_raw(bits: T) -> Self {
        Self(bits, PhantomData)
    }

    #[inline]
    pub(super) fn range_mask(start: I, len: u8) -> Self {
        debug_assert!(
            start.as_u8().saturating_add(len) <= T::BITS,
            "range_mask out of bounds: start={start}, len={len}, width={}",
            T::BITS
        );
        if len == 0 {
            Self::ZERO
        } else {
            ((!Self::ZERO) >> (T::BITS - len)) << start.as_u8()
        }
    }

    #[cfg(test)]
    #[inline]
    pub(super) fn bit(&self, bit: I) -> bool {
        (self.0 & (T::ONE << bit.as_u8())) != T::ZERO
    }

    #[inline]
    pub(super) fn is_empty(&self) -> bool {
        self.0 == T::ZERO
    }

    #[inline]
    pub(super) fn set_bit(&mut self, bit: I) {
        self.0 |= T::ONE << bit.as_u8();
    }

    #[inline]
    pub(super) fn clear_bit(&mut self, bit: I) {
        self.0 &= !(T::ONE << bit.as_u8());
    }

    #[inline]
    pub(super) fn len(&self) -> u8 {
        self.0.count_ones()
    }

    #[inline]
    pub(super) fn min_bit(&self) -> Option<I> {
        if self.0 == T::ZERO {
            None
        } else {
            Some(I::from_u8(self.0.trailing_zeros()))
        }
    }

    #[inline]
    pub(super) fn pop_min_bit(&mut self) -> Option<I> {
        if self.0 == T::ZERO {
            None
        } else {
            let bit = self.0.trailing_zeros();
            self.0 &= self.0 - T::ONE;
            Some(I::from_u8(bit))
        }
    }

    #[inline]
    pub(super) fn iter(&self) -> BitSetIndexIterator<T, I> {
        BitSetIndexIterator(BitSetIterator(self.0), PhantomData)
    }
}

macro_rules! define_bit_op_fn {
    ($trait_name:ident, $fn_name:ident, $assign_trait_name:ident, $assign_fn_name: ident) => {
        impl<T: BitWord, I> $trait_name for BitSet<T, I> {
            type Output = Self;

            #[inline]
            fn $fn_name(self, rhs: Self) -> Self::Output {
                Self(self.0.$fn_name(rhs.0), PhantomData)
            }
        }

        impl<T: BitWord, I> $assign_trait_name for BitSet<T, I> {
            #[inline]
            fn $assign_fn_name(&mut self, rhs: Self) {
                self.0.$assign_fn_name(rhs.0);
            }
        }
    };
}
macro_rules! define_shift_op_fn {
    ($trait_name:ident, $fn_name:ident, $assign_trait_name:ident, $assign_fn_name: ident) => {
        impl<T: BitWord, I> $trait_name<u8> for BitSet<T, I> {
            type Output = Self;

            #[inline]
            fn $fn_name(self, rhs: u8) -> Self::Output {
                Self(self.0.$fn_name(rhs), PhantomData)
            }
        }

        impl<T: BitWord, I> $assign_trait_name<u8> for BitSet<T, I> {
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

impl<T: BitWord, I> Not for BitSet<T, I> {
    type Output = Self;

    #[inline]
    fn not(self) -> Self::Output {
        Self(!self.0, PhantomData)
    }
}

impl<T: BitWord, I: BitIndex> Display for BitSet<T, I> {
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

    #[inline]
    fn size_hint(&self) -> (usize, Option<usize>) {
        let len = self.0.count_ones() as usize;
        (len, Some(len))
    }
}

impl<T: BitWord> ExactSizeIterator for BitSetIterator<T> {}

pub(super) struct BitSetIndexIterator<T, I>(BitSetIterator<T>, PhantomData<fn() -> I>);

impl<T: fmt::Debug, I> fmt::Debug for BitSetIndexIterator<T, I> {
    fn fmt(&self, f: &mut Formatter<'_>) -> fmt::Result {
        f.debug_tuple("BitSetIndexIterator").field(&self.0).finish()
    }
}

impl<T: Clone, I> Clone for BitSetIndexIterator<T, I> {
    #[inline]
    fn clone(&self) -> Self {
        Self(self.0.clone(), PhantomData)
    }
}

impl<T: Copy, I> Copy for BitSetIndexIterator<T, I> {}

impl<T: BitWord, I: BitIndex> Iterator for BitSetIndexIterator<T, I> {
    type Item = I;

    #[inline]
    fn next(&mut self) -> Option<Self::Item> {
        self.0.next().map(I::from_u8)
    }

    #[inline]
    fn size_hint(&self) -> (usize, Option<usize>) {
        self.0.size_hint()
    }
}

impl<T: BitWord, I: BitIndex> ExactSizeIterator for BitSetIndexIterator<T, I> {}

#[derive(Debug, Clone, PartialEq, Eq)]
#[repr(transparent)]
pub(super) struct IndexBox<I, T>(Box<[T]>, PhantomData<fn() -> I>);

impl<I, T> Default for IndexBox<I, T> {
    #[inline]
    fn default() -> Self {
        Self(Box::default(), PhantomData)
    }
}

impl<I: BitIndex, T> IndexBox<I, T> {
    #[inline]
    pub(super) fn filled(value: T, len: usize) -> Self
    where
        T: Clone,
    {
        Self(vec![value; len].into_boxed_slice(), PhantomData)
    }
}

impl<I, T> From<Vec<T>> for IndexBox<I, T> {
    #[inline]
    fn from(vec: Vec<T>) -> Self {
        Self(vec.into_boxed_slice(), PhantomData)
    }
}

impl<I, T, const N: usize> From<[T; N]> for IndexBox<I, T> {
    #[inline]
    fn from(arr: [T; N]) -> Self {
        Self(Box::from(arr), PhantomData)
    }
}

impl<I, T: Clone> From<&[T]> for IndexBox<I, T> {
    #[inline]
    fn from(slice: &[T]) -> Self {
        Self(Box::from(slice), PhantomData)
    }
}

impl<I: BitIndex, T> Index<Range<I>> for IndexBox<I, T> {
    type Output = [T];

    #[inline]
    fn index(&self, range: Range<I>) -> &Self::Output {
        &self.0[range.start.index()..range.end.index()]
    }
}

impl<I: BitIndex, T> IndexMut<Range<I>> for IndexBox<I, T> {
    #[inline]
    fn index_mut(&mut self, range: Range<I>) -> &mut Self::Output {
        &mut self.0[range.start.index()..range.end.index()]
    }
}

#[derive(Debug, PartialEq, Eq)]
#[repr(transparent)]
pub(super) struct IndexArray<I, T, const N: usize>([T; N], PhantomData<fn() -> I>);

impl<I, T: Clone, const N: usize> Clone for IndexArray<I, T, N> {
    #[inline]
    fn clone(&self) -> Self {
        Self(self.0.clone(), PhantomData)
    }
}

impl<I, T: Copy, const N: usize> Copy for IndexArray<I, T, N> {}

impl<I, T: Default, const N: usize> Default for IndexArray<I, T, N> {
    #[inline]
    fn default() -> Self {
        Self(std::array::from_fn(|_| T::default()), PhantomData)
    }
}

impl<I, T, const N: usize> IndexArray<I, T, N> {
    #[inline]
    pub(super) const fn new(data: [T; N]) -> Self {
        Self(data, PhantomData)
    }

    #[inline]
    pub(super) const fn as_array(&self) -> &[T; N] {
        &self.0
    }
}

macro_rules! impl_indexed_container {
    ($name:ident $(, const $len:ident: usize)?) => {
        impl<I: BitIndex, T $(, const $len: usize)?> $name<I, T $(, $len)?> {
            #[inline]
            #[allow(dead_code)]
            pub(super) fn len(&self) -> usize {
                self.0.len()
            }

            #[inline]
            #[allow(dead_code)]
            pub(super) fn iter(&self) -> slice::Iter<'_, T> {
                self.0.iter()
            }

            #[inline]
            #[allow(dead_code)]
            pub(super) fn iter_mut(&mut self) -> slice::IterMut<'_, T> {
                self.0.iter_mut()
            }

            #[inline]
            #[allow(dead_code)]
            pub(super) fn enumerate_idx(&self) -> impl Iterator<Item = (I, &T)> {
                debug_assert!(self.0.len() <= u8::MAX as usize + 1);
                self.0
                    .iter()
                    .enumerate()
                    .map(|(i, v)| (I::from_u8(i as u8), v))
            }

            #[inline]
            #[allow(dead_code)]
            pub(super) fn enumerate_idx_mut(&mut self) -> impl Iterator<Item = (I, &mut T)> {
                debug_assert!(self.0.len() <= u8::MAX as usize + 1);
                self.0
                    .iter_mut()
                    .enumerate()
                    .map(|(i, v)| (I::from_u8(i as u8), v))
            }
        }

        impl<I: BitIndex, T $(, const $len: usize)?> Index<I> for $name<I, T $(, $len)?> {
            type Output = T;

            #[inline]
            fn index(&self, idx: I) -> &Self::Output {
                &self.0[idx.index()]
            }
        }

        impl<I: BitIndex, T $(, const $len: usize)?> IndexMut<I> for $name<I, T $(, $len)?> {
            #[inline]
            fn index_mut(&mut self, idx: I) -> &mut Self::Output {
                &mut self.0[idx.index()]
            }
        }
    };
}

impl_indexed_container!(IndexBox);
impl_indexed_container!(IndexArray, const N: usize);

#[cfg(test)]
mod test {
    use super::BitSet;

    #[test]
    fn test_bitset_bit_ops_pop_and_iter() {
        // u64 edge bits (0 and 63)
        let mut s64 = BitSet::<u64>::ZERO;
        assert_eq!(s64.len(), 0);
        assert_eq!(s64.min_bit(), None);
        assert_eq!(s64.pop_min_bit(), None);
        assert_eq!(s64.to_string(), "[]");

        s64.set_bit(63);
        s64.set_bit(0);
        assert!(s64.bit(0));
        assert!(s64.bit(63));
        assert!(!s64.bit(1));
        assert_eq!(s64.len(), 2);
        assert_eq!(s64.min_bit(), Some(0));
        assert_eq!(s64.to_string(), "[0,63]");

        let iter64 = s64.iter();
        assert_eq!(iter64.collect::<Vec<_>>(), vec![0, 63]);

        assert_eq!(s64.pop_min_bit(), Some(0));
        assert_eq!(s64.min_bit(), Some(63));
        assert_eq!(s64.pop_min_bit(), Some(63));
        assert_eq!(s64.min_bit(), None);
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

        let mut iter = s.iter();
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
        let a = BitSet::<u64>::from_raw(0x8000_0000_0000_0001u64);
        assert_eq!(a << 0, a);
        assert_eq!(a >> 0, a);
        assert_eq!(a << 63, BitSet::from_raw(0x8000_0000_0000_0000u64));
        assert_eq!(a >> 63, BitSet::from_raw(1u64));

        let mut ma = a;
        ma <<= 1;
        assert_eq!(ma, BitSet::from_raw(2u64));
        ma >>= 1;
        assert_eq!(ma, BitSet::from_raw(1u64));

        // u128 boundary shifts across bits 63/64 and 127
        let b =
            BitSet::<u128>::from_raw((0x0000_0000_0000_0003u128 << 64) | 0x8000_0000_0000_0001u128);
        assert_eq!(b << 1, BitSet::from_raw((0x7u128 << 64) | 0x2u128));
        assert_eq!(
            b >> 1,
            BitSet::from_raw((0x1u128 << 64) | 0xc000_0000_0000_0000u128)
        );
        assert_eq!(b << 64, BitSet::from_raw(0x8000_0000_0000_0001u128 << 64));
        assert_eq!(b >> 64, BitSet::from_raw(0x3u128));
        assert_eq!(b << 127, BitSet::from_raw(1u128 << 127));
        assert_eq!(b >> 65, BitSet::from_raw(0x1u128));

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

    #[test]
    fn test_typed_indices_and_containers() {
        use super::{IndexArray, IndexBox};

        define_u8_idx! {
            struct ItemIdx;
        }

        let (i0, i1, i2) = (ItemIdx(0), ItemIdx(1), ItemIdx(2));
        let mut boxed = IndexBox::<ItemIdx, &str>::from(["a", "b", "c"]);
        assert_eq!(boxed[i1], "b");
        assert_eq!(&boxed[i0..i2], &["a", "b"]);
        boxed[i1] = "bb";
        assert_eq!(
            boxed
                .enumerate_idx()
                .map(|(i, v)| (i, *v))
                .collect::<Vec<_>>(),
            vec![(i0, "a"), (i1, "bb"), (i2, "c")]
        );

        let mut set = BitSet::<u64, ItemIdx>::ZERO;
        set.set_bit(i2);
        set.set_bit(i0);
        assert_eq!(set.iter().collect::<Vec<_>>(), vec![i0, i2]);
        assert_eq!(set.pop_min_bit(), Some(i0));
        assert_eq!(set.pop_min_bit(), Some(i2));

        let arr = IndexArray::<ItemIdx, u8, 2>::new([10, 20]);
        assert_eq!(arr[i0], 10);
        assert_eq!(arr[i1], 20);

        assert_eq!(BitSet::<u64, ItemIdx>::range_mask(i1, 0), BitSet::ZERO);
        assert_eq!(
            BitSet::<u64, ItemIdx>::range_mask(ItemIdx(3), 4)
                .iter()
                .collect::<Vec<_>>(),
            vec![ItemIdx(3), ItemIdx(4), ItemIdx(5), ItemIdx(6)]
        );
        assert_eq!(BitSet::<u64>::range_mask(0, 64), BitSet::from_raw(u64::MAX));
        assert_eq!(
            BitSet::<u128>::range_mask(62, 4).iter().collect::<Vec<_>>(),
            vec![62, 63, 64, 65]
        );
        assert_eq!(
            BitSet::<u128>::range_mask(0, 128),
            BitSet::from_raw(u128::MAX)
        );
        assert_eq!(BitSet::<u64>::range_mask(64, 0), BitSet::ZERO);
        assert_eq!(BitSet::<u128>::range_mask(128, 0), BitSet::ZERO);
        assert_eq!(
            BitSet::<u128>::range_mask(64, 64),
            BitSet::from_raw(u128::MAX << 64)
        );

        let mut filled = IndexBox::<ItemIdx, u8>::filled(7, 3);
        assert_eq!(filled.len(), 3);
        assert_eq!(filled.iter().copied().collect::<Vec<_>>(), vec![7, 7, 7]);
        for (idx, val) in filled.enumerate_idx_mut() {
            *val = idx.0;
        }
        assert_eq!(filled.iter().copied().collect::<Vec<_>>(), vec![0, 1, 2]);
        for val in filled.iter_mut() {
            *val += 10;
        }
        let from_vec = IndexBox::<ItemIdx, u8>::from(vec![10, 11, 12]);
        assert_eq!(filled, from_vec);
        assert_eq!(i0.offset(2), i2);

        let def_arr = IndexArray::<ItemIdx, u8, 3>::default();
        assert_eq!(def_arr.as_array(), &[0, 0, 0]);
    }

    #[test]
    fn test_bitset_operators_and_small_words() {
        let a = BitSet::<u8>::from_raw(0b1010_0101);
        let b = BitSet::<u8>::from_raw(0b0011_1100);
        assert!(!a.is_empty());
        assert!(BitSet::<u8>::ZERO.is_empty());
        assert_eq!(a & b, BitSet::from_raw(0b0010_0100));
        assert_eq!(a | b, BitSet::from_raw(0b1011_1101));
        assert_eq!(a ^ b, BitSet::from_raw(0b1001_1001));
        assert_eq!(!a, BitSet::from_raw(0b0101_1010));
        assert_eq!(
            BitSet::<u8>::from_raw(1) + BitSet::<u8>::from_raw(2),
            BitSet::from_raw(3)
        );
        assert_eq!(
            BitSet::<u8>::from_raw(5) - BitSet::<u8>::from_raw(2),
            BitSet::from_raw(3)
        );

        let mut x = a;
        x &= b;
        assert_eq!(x, a & b);
        x |= b;
        assert_eq!(x, (a & b) | b);
        x ^= BitSet::from_raw(0b0000_1111);
        assert_eq!(x, ((a & b) | b) ^ BitSet::from_raw(0b0000_1111));
        x += BitSet::from_raw(1);
        x -= BitSet::from_raw(1);
        assert_eq!(x, ((a & b) | b) ^ BitSet::from_raw(0b0000_1111));

        let mut s16 = BitSet::<u16>::ZERO;
        s16.set_bit(15);
        assert_eq!(s16.min_bit(), Some(15));
        let mut s32 = BitSet::<u32>::ZERO;
        s32.set_bit(31);
        assert_eq!(s32.min_bit(), Some(31));

        #[cfg(debug_assertions)]
        {
            assert!(std::panic::catch_unwind(|| BitSet::<u64>::range_mask(64, 1)).is_err());
            assert!(std::panic::catch_unwind(|| BitSet::<u128>::range_mask(128, 1)).is_err());
        }
    }
}
