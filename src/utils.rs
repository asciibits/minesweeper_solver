//! Combinatorial utilities for computing solution counts on cell neighborhoods.

/// Returns the binomial coefficient `C(n, k)` ("`n` choose `k`") for up to `n, k = 8`.
///
/// Returns `0` if `k > n` within bounds.
///
/// # Panics
///
/// Panics if `n >= 9` or `k >= 9`.
#[inline]
pub(crate) fn choose(n: u8, k: u8) -> u8 {
    /// Maximum size of the precomputed Pascal's triangle (`0..=8` neighbors).
    const TRIANGLE_SIZE: usize = 9;

    /// Compile-time lookup table of binomial coefficients `C(n, k)` for `0 <= n, k <= 8`.
    static PASCAL_TRIANGLE: [[u8; TRIANGLE_SIZE]; TRIANGLE_SIZE] = const {
        let mut triangle = [[0u8; TRIANGLE_SIZE]; TRIANGLE_SIZE];
        let mut n = 0;
        while n < triangle.len() {
            triangle[n][0] = 1;
            let mut k = 1;
            while k < n {
                triangle[n][k] = triangle[n - 1][k - 1] + triangle[n - 1][k];
                k += 1;
            }
            triangle[n][n] = 1;

            n += 1;
        }
        triangle
    };

    PASCAL_TRIANGLE[n as usize][k as usize]
}

/// Generates a deterministic 64-bit pseudo-random value and advances `state`.
#[inline]
pub(crate) fn splitmix64(state: &mut u64) -> u64 {
    *state = state.wrapping_add(0x9e37_79b9_7f4a_7c15);
    let mut z = *state;
    z = (z ^ (z >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
    z = (z ^ (z >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
    z ^ (z >> 31)
}

/// Starting-position constraint for random board generation and hunting.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default)]
pub enum StartConstraint {
    /// No cells are reserved; mines may be placed anywhere on the playable grid.
    #[default]
    Unconstrained,
    /// The given cell is guaranteed not to contain a mine.
    SafeCell(crate::Point),
    /// The given cell and all of its playable neighbors are guaranteed not to contain mines
    /// (opening a `0`-clue region when possible).
    ZeroRegion(crate::Point),
}

/// Unit marker selecting OS-backed random entropy (`getrandom`) for board generation and hunting.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Hash)]
pub struct OsRandom;

/// Source of 64-bit pseudo-random words for [`Board::random`](crate::Board::random),
/// [`Game::random`](crate::Game::random), and [`BoardHunter::hunt`](crate::BoardHunter::hunt).
///
/// Implemented for:
/// - `u64` (deterministic SplitMix64 seeded with the given value),
/// - [`OsRandom`] (OS-backed `getrandom` entropy), and
/// - any `F: FnMut() -> u64` closure.
pub trait EntropySource {
    /// Advances the entropy source and returns the next 64-bit random word.
    fn next_u64(&mut self) -> u64;
}

impl EntropySource for u64 {
    #[inline]
    fn next_u64(&mut self) -> u64 {
        splitmix64(self)
    }
}

impl EntropySource for OsRandom {
    #[inline]
    fn next_u64(&mut self) -> u64 {
        use std::hash::{BuildHasher, Hasher};
        std::collections::hash_map::RandomState::new()
            .build_hasher()
            .finish()
    }
}

impl<F: FnMut() -> u64> EntropySource for F {
    #[inline]
    fn next_u64(&mut self) -> u64 {
        self()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_choose_known_values() {
        assert_eq!(choose(0, 0), 1);
        assert_eq!(choose(7, 3), 35);
        let row_8: Vec<u8> = (0..=8).map(|k| choose(8, k)).collect();
        assert_eq!(row_8, vec![1, 8, 28, 56, 70, 56, 28, 8, 1]);
    }

    #[test]
    fn test_choose_symmetry_and_identities() {
        for n in 0..=8 {
            assert_eq!(choose(n, 0), 1);
            assert_eq!(choose(n, n), 1);
            for k in 0..=n {
                assert_eq!(choose(n, k), choose(n, n - k));
            }
        }
        for n in 2..=8 {
            for k in 1..n {
                assert_eq!(choose(n, k), choose(n - 1, k - 1) + choose(n - 1, k));
            }
        }
    }

    #[test]
    fn test_choose_negative_and_k_gt_n() {
        assert_eq!(choose(0, 2), 0);
        assert_eq!(choose(3, 5), 0);
        assert_eq!(choose(0, 8), 0);
    }

    #[test]
    #[should_panic]
    fn test_choose_out_of_bounds_panics() {
        let _ = choose(9, 1);
    }

    #[test]
    #[should_panic]
    fn test_choose_k_out_of_bounds_panics() {
        let _ = choose(0, 9);
    }

    #[test]
    fn test_splitmix64_deterministic_and_distinct() {
        let mut s1 = 0u64;
        let mut s2 = 0u64;
        let mut prev = None;
        for _ in 0..16 {
            let a = splitmix64(&mut s1);
            let b = splitmix64(&mut s2);
            assert_eq!(a, b);
            assert_ne!(prev, Some(a));
            prev = Some(a);
        }
        assert_eq!(s1, s2);
    }
}
