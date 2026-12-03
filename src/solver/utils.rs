//! Combinatorial utilities for computing solution counts on cell neighborhoods.

/// Returns the binomial coefficient $\binom{n}{k}$ ("`n` choose `k`") for up to $n, k = 8$.
///
/// Returns `0` if if `k > n` within bounds.
///
/// # Panics
///
/// Panics if `n >= 9` or `k >= 9`.
#[inline]
pub const fn choose(n: u8, k: u8) -> u8 {
    /// Maximum size of the precomputed Pascal's triangle (`0..=8` neighbors).
    const TRIANGLE_SIZE: usize = 9;

    /// Compile-time lookup table of binomial coefficients $\binom{n}{k}$ for $0 \le n, k \le 8$.
    const PASCAL_TRIANGLE: [[u8; TRIANGLE_SIZE]; TRIANGLE_SIZE] = const {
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
pub(super) fn splitmix64(state: &mut u64) -> u64 {
    *state = state.wrapping_add(0x9e37_79b9_7f4a_7c15);
    let mut z = *state;
    z = (z ^ (z >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
    z = (z ^ (z >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
    z ^ (z >> 31)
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
