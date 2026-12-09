use std::{ops::Bound, time::Duration};

use js_sys::{Function, Uint8Array};
use minesweeper_solver::BufferedEntropySource;
use wasm_bindgen::prelude::*;

pub(crate) fn to_js_err(err: impl std::fmt::Display) -> JsError {
    JsError::new(&err.to_string())
}

pub(crate) fn duration_from_ms(ms: f64, label: &str) -> Result<Duration, JsError> {
    if !ms.is_finite() || ms < 0.0 {
        return Err(JsError::new(&format!(
            "{label} must be a non-negative finite number of milliseconds"
        )));
    }
    Ok(Duration::from_secs_f64(ms / 1000.0))
}

pub(crate) fn duration_to_ms(duration: Duration) -> f64 {
    duration.as_secs_f64() * 1000.0
}

pub(crate) fn work_from_f64(work: f64) -> Result<u64, JsError> {
    if !work.is_finite() || work < 0.0 || work > u64::MAX as f64 {
        return Err(JsError::new(
            "max_work must be a non-negative finite number within u64 range",
        ));
    }
    Ok(work as u64)
}

pub(crate) fn u32_range(min: Option<u32>, max: Option<u32>) -> (Bound<u32>, Bound<u32>) {
    (
        min.map_or(Bound::Unbounded, Bound::Included),
        max.map_or(Bound::Unbounded, Bound::Included),
    )
}

pub(crate) fn f64_range(min: Option<f64>, max: Option<f64>) -> (Bound<f64>, Bound<f64>) {
    (
        min.map_or(Bound::Unbounded, Bound::Included),
        max.map_or(Bound::Unbounded, Bound::Included),
    )
}

/// Converts a JS callback `(byteCount: number) => Uint8Array` into a [`BufferedEntropySource`].
///
/// If the callback throws or returns anything smaller than requested, the unfilled tail stays
/// zeroed (still deterministic and non-panicking inside `BufferedEntropySource`).
pub(crate) fn buffered_entropy_from_js(
    fill_random: Function,
) -> BufferedEntropySource<impl FnMut(&mut [u64])> {
    let mut byte_buf = Vec::<u8>::new();
    BufferedEntropySource::with_defaults(move |words| {
        let byte_len = std::mem::size_of_val(words);
        byte_buf.resize(byte_len, 0);
        if let Ok(val) = fill_random.call1(&JsValue::NULL, &JsValue::from(byte_len as u32))
            && let Ok(arr) = val.dyn_into::<Uint8Array>()
        {
            let copy_len = (arr.length() as usize).min(byte_len);
            arr.slice(0, copy_len as u32)
                .copy_to(&mut byte_buf[..copy_len]);
        }
        for (slot, chunk) in words.iter_mut().zip(byte_buf.as_chunks::<8>().0) {
            *slot = u64::from_le_bytes(*chunk);
        }
    })
}
