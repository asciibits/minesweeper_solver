//! Combinatorial utilities for computing solution counts on cell neighborhoods.

use crate::Point;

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

/// Returns a uniform integer in `0..bound` (returns `0` when `bound <= 1`).
#[inline]
pub(crate) fn next_usize_below(entropy: &mut impl EntropySource, bound: usize) -> usize {
    if bound <= 1 {
        return 0;
    }
    let b = bound as u64;
    let zone = u64::MAX - (u64::MAX % b);
    loop {
        let r = entropy.next_u64();
        if r < zone {
            return (r % b) as usize;
        }
    }
}

/// Returns a uniform 128-bit integer in `0..bound` (returns `0` when `bound <= 1`).
#[inline]
pub(crate) fn next_u128_below(entropy: &mut impl EntropySource, bound: u128) -> u128 {
    if bound <= 1 {
        return 0;
    }
    if bound <= u64::MAX as u128 {
        let b = bound as u64;
        let zone = u64::MAX - (u64::MAX % b);
        loop {
            let r = entropy.next_u64();
            if r < zone {
                return (r % b) as u128;
            }
        }
    }
    let zone = u128::MAX - (u128::MAX % bound);
    loop {
        let r = (u128::from(entropy.next_u64()) << 64) | u128::from(entropy.next_u64());
        if r < zone {
            return r % bound;
        }
    }
}

/// Returns a uniform `f64` in `[0.0, 1.0)`.
#[inline]
pub(crate) fn next_f64_unit(entropy: &mut impl EntropySource) -> f64 {
    // Shift down to the 53 significand bits of an IEEE-754 f64 for exact uniform spacing.
    ((entropy.next_u64() >> 11) as f64) * (1.0 / ((1u64 << 53) as f64))
}

/// Partially Fisher-Yates shuffles `items` so the first `k` elements are a uniform sample
/// without replacement.
pub(crate) fn sample_k_in_place<'a, T: Copy>(
    items: &'a mut [T],
    k: usize,
    entropy: &mut impl EntropySource,
) -> &'a [T] {
    let take = k.min(items.len());
    for i in 0..take {
        let j = i + next_usize_below(entropy, items.len() - i);
        items.swap(i, j);
    }
    &items[..take]
}

/// Starting-position constraint for random board generation and hunting.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default)]
pub enum StartConstraint {
    /// No cells are reserved; mines may be placed anywhere on the playable grid.
    #[default]
    Unconstrained,
    /// The given cell is guaranteed not to contain a mine.
    SafeCell(Point),
    /// The given cell and all of its playable neighbors are guaranteed not to contain mines
    /// (opening a `0`-clue region when possible).
    ZeroRegion(Point),
}

#[cfg(not(all(target_arch = "wasm32", target_os = "unknown")))]
/// Unit marker selecting runtime-seeded pseudo-random entropy (via
/// `std::collections::hash_map::RandomState`) for board generation and hunting.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Hash)]
pub struct OsRandom;

/// Source of 64-bit pseudo-random words for [`Board::random`](crate::Board::random),
/// [`Game::random`](crate::Game::random), and [`BoardHunter::hunt`](crate::BoardHunter::hunt).
///
/// Implemented for:
/// - `u64` (deterministic SplitMix64 seeded with the given value),
/// - [`OsRandom`] (runtime-seeded entropy via `RandomState`), and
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

#[cfg(not(all(target_arch = "wasm32", target_os = "unknown")))]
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

/// Fast 256-bit state PRNG (`xoshiro256++`).
#[derive(Debug, Clone)]
struct Xoshiro256PlusPlus {
    state: [u64; 4],
}

impl Xoshiro256PlusPlus {
    #[inline]
    fn from_seed(seed: [u64; 4]) -> Self {
        let state = if seed == [0; 4] {
            let mut s = 0x9E37_79B9_7F4A_7C15;
            [
                splitmix64(&mut s),
                splitmix64(&mut s),
                splitmix64(&mut s),
                splitmix64(&mut s),
            ]
        } else {
            seed
        };
        Self { state }
    }

    #[inline]
    fn next_u64(&mut self) -> u64 {
        let result = (self.state[0].wrapping_add(self.state[3]))
            .rotate_left(23)
            .wrapping_add(self.state[0]);

        let t = self.state[1] << 17;

        self.state[2] ^= self.state[0];
        self.state[3] ^= self.state[1];
        self.state[1] ^= self.state[2];
        self.state[0] ^= self.state[3];

        self.state[2] ^= t;
        self.state[3] = self.state[3].rotate_left(45);

        result
    }
}

/// A buffered [`EntropySource`] that fetches bulk chunks of random `u64`s from an external
/// provider (such as JS `crypto.getRandomValues` in WASM or a remote entropy API) and uses
/// 256-bit chunks (4 `u64`s) to periodically reseed a fast `xoshiro256++` PRNG.
///
/// This keeps expensive host/network crossings rare while giving each reseed full 256-bit state
/// space coverage.
#[derive(Debug, Clone)]
pub struct BufferedEntropySource<F> {
    refill: F,
    buffer: Vec<u64>,
    cursor: usize,
    rng: Xoshiro256PlusPlus,
    reseed_interval: u64,
    pulls_remaining: u64,
}

impl<F: FnMut(&mut [u64])> BufferedEntropySource<F> {
    /// Default number of `u64` words fetched per refill (`512` words = `4 KiB`).
    pub const DEFAULT_CHUNK_SIZE: usize = 512;
    /// Default number of `next_u64()` draws between 256-bit PRNG reseeds.
    pub const DEFAULT_RESEED_INTERVAL: u64 = 256;

    /// Creates a [`BufferedEntropySource`] using [`Self::DEFAULT_CHUNK_SIZE`] and
    /// [`Self::DEFAULT_RESEED_INTERVAL`].
    pub fn with_defaults(refill: F) -> Self {
        Self::new(
            Self::DEFAULT_CHUNK_SIZE,
            Self::DEFAULT_RESEED_INTERVAL,
            refill,
        )
    }

    /// Creates a [`BufferedEntropySource`] that refills `chunk_size` `u64` words at a time
    /// (clamped to at least `4` words) and reseeds the internal 256-bit PRNG every
    /// `reseed_interval` draws (clamped to at least `1`).
    pub fn new(chunk_size: usize, reseed_interval: u64, refill: F) -> Self {
        let chunk_size = chunk_size.max(4);
        Self {
            refill,
            buffer: vec![0; chunk_size],
            cursor: chunk_size,
            rng: Xoshiro256PlusPlus::from_seed([0; 4]),
            reseed_interval: reseed_interval.max(1),
            pulls_remaining: 0,
        }
    }

    fn reseed_from_buffer(&mut self) {
        if self.cursor + 4 > self.buffer.len() {
            (self.refill)(&mut self.buffer);
            self.cursor = 0;
        }
        let seed = [
            self.buffer[self.cursor],
            self.buffer[self.cursor + 1],
            self.buffer[self.cursor + 2],
            self.buffer[self.cursor + 3],
        ];
        self.cursor += 4;
        self.rng = Xoshiro256PlusPlus::from_seed(seed);
        self.pulls_remaining = self.reseed_interval;
    }
}

impl<F: FnMut(&mut [u64])> EntropySource for BufferedEntropySource<F> {
    #[inline]
    fn next_u64(&mut self) -> u64 {
        if self.pulls_remaining == 0 {
            self.reseed_from_buffer();
        }
        self.pulls_remaining -= 1;
        self.rng.next_u64()
    }
}

impl<F: FnMut(&mut [u64])> EntropySource for &mut BufferedEntropySource<F> {
    #[inline]
    fn next_u64(&mut self) -> u64 {
        (**self).next_u64()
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

    #[test]
    fn test_buffered_entropy_source_refill_and_reseed() {
        let refills = std::cell::Cell::new(0usize);
        let mut seed_state = 12345u64;
        let mut source = BufferedEntropySource::new(8, 3, |buf| {
            refills.set(refills.get() + 1);
            for slot in buf.iter_mut() {
                *slot = splitmix64(&mut seed_state);
            }
        });

        // First 3 draws use the first 4-word seed (1 refill of 8 words).
        let a0 = source.next_u64();
        let a1 = source.next_u64();
        let a2 = source.next_u64();
        assert_eq!(refills.get(), 1);
        assert_ne!(a0, a1);
        assert_ne!(a1, a2);

        // Next 3 draws reseed from the remaining 4 words in the buffer (no new refill yet).
        let _ = source.next_u64();
        let _ = source.next_u64();
        let _ = source.next_u64();
        assert_eq!(refills.get(), 1);

        // 7th draw exhausts the buffer and triggers the second refill.
        let _ = source.next_u64();
        assert_eq!(refills.get(), 2);
    }

    #[test]
    fn test_buffered_entropy_source_handles_all_zero_seed_and_board_hunt() {
        use crate::{BoardConfig, BoardHunter};
        let mut source = BufferedEntropySource::with_defaults(|buf| {
            buf.fill(0);
        });
        let v1 = source.next_u64();
        let v2 = source.next_u64();
        assert_ne!(v1, 0);
        assert_ne!(v1, v2);

        let mut hunter = BoardHunter::no_guess(BoardConfig::BEGINNER);
        let hunted = hunter.hunt(&mut source).unwrap();
        assert_eq!(hunted.mines().count(), 10);
    }
}
