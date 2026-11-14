//! Comparison of the memory a replayed kernel produced with the recording.
//!
//! The recorder does not know the element types of a buffer, so memory is
//! compared as 32-bit words:
//! * identical words are fine
//! * a word that holds a device pointer is fine if both sides point at the
//!   same offset of the same region (allocations live at different addresses
//!   when replayed)
//! * words that look like integers must be identical
//! * everything else is compared as `f32` with a tolerance, different GPUs and
//!   compilers do not produce bit-identical floating point results

use serde::Serialize;

#[derive(Debug, Clone, Copy)]
pub struct Tolerance {
    pub rtol: f32,
    pub atol: f32,
}

impl Default for Tolerance {
    fn default() -> Self {
        Tolerance {
            rtol: 1e-4,
            atol: 1e-6,
        }
    }
}

impl Tolerance {
    /// Any difference is a mismatch
    pub const EXACT: Tolerance = Tolerance {
        rtol: 0.0,
        atol: 0.0,
    };
}

#[derive(Debug, Clone, Serialize, PartialEq)]
pub struct Sample {
    pub offset: u64,
    pub expected: u32,
    pub actual: u32,
}

#[derive(Debug, Clone, Serialize, Default, PartialEq)]
pub struct RegionDiff {
    pub region: u32,
    pub size: u64,
    /// The recorded launch modified this region
    pub is_output: bool,
    pub differing_bytes: u64,
    /// Words that differ only because allocations moved
    pub words_relocated: u64,
    pub words_within_tolerance: u64,
    pub words_mismatched: u64,
    /// Largest absolute difference among words compared as floats
    pub max_abs_error: f32,
    /// First few mismatched words
    pub samples: Vec<Sample>,
}

const MAX_SAMPLES: usize = 8;

/// Magnitudes below this are assumed to be integers that only look like floats
const TINY: f32 = 1e-30;

fn exponent_bits(word: u32) -> u32 {
    (word >> 23) & 0xff
}

enum WordClass {
    WithinTolerance(f32),
    Mismatch(f32),
}

fn classify(expected: u32, actual: u32, tol: Tolerance) -> WordClass {
    let (e, a) = (f32::from_bits(expected), f32::from_bits(actual));
    // +0.0 and -0.0
    if (expected | actual) & 0x7fff_ffff == 0 {
        return WordClass::WithinTolerance(0.0);
    }
    // NaN, infinity and negative integers
    if !e.is_finite() || !a.is_finite() {
        return WordClass::Mismatch(0.0);
    }
    // Small integers have a zero exponent field, large ones are tiny floats
    if (exponent_bits(expected) == 0 && exponent_bits(actual) == 0)
        || (e.abs() < TINY && a.abs() < TINY)
    {
        return WordClass::Mismatch(0.0);
    }
    let error = (e - a).abs();
    if error <= tol.atol + tol.rtol * e.abs().max(a.abs()) {
        WordClass::WithinTolerance(error)
    } else {
        WordClass::Mismatch(error)
    }
}

/// Compare a recorded snapshot with replayed memory.
///
/// `is_relocated(expected, actual)` must return true when `expected` is a
/// device address in the recording and `actual` is the address of the same
/// byte in the replay. It is called with zero-extended pointer-sized words.
pub fn diff_region(
    expected: &[u8],
    actual: &[u8],
    pointer_size: u8,
    tol: Tolerance,
    is_relocated: &dyn Fn(u64, u64) -> bool,
) -> RegionDiff {
    assert_eq!(expected.len(), actual.len());
    let mut diff = RegionDiff {
        size: expected.len() as u64,
        ..Default::default()
    };
    let word = |data: &[u8], offset: usize| {
        u32::from_le_bytes(data[offset..offset + 4].try_into().unwrap())
    };
    let words = expected.len() / 4;
    let mut index = 0;
    while index < words {
        let offset = index * 4;
        let (e, a) = (word(expected, offset), word(actual, offset));
        // 64-bit pointers span two words
        if pointer_size == 8 && index % 2 == 0 && index + 1 < words {
            let (e_hi, a_hi) = (word(expected, offset + 4), word(actual, offset + 4));
            let (e64, a64) = (
                e as u64 | (e_hi as u64) << 32,
                a as u64 | (a_hi as u64) << 32,
            );
            if e64 != a64 && is_relocated(e64, a64) {
                diff.words_relocated += 2;
                index += 2;
                continue;
            }
        }
        index += 1;
        if e == a {
            continue;
        }
        diff.differing_bytes += e
            .to_le_bytes()
            .iter()
            .zip(a.to_le_bytes())
            .filter(|(x, y)| **x != *y)
            .count() as u64;
        if pointer_size == 4 && is_relocated(e as u64, a as u64) {
            diff.words_relocated += 1;
            continue;
        }
        match classify(e, a, tol) {
            WordClass::WithinTolerance(error) => {
                diff.words_within_tolerance += 1;
                diff.max_abs_error = diff.max_abs_error.max(error);
            }
            WordClass::Mismatch(error) => {
                diff.words_mismatched += 1;
                diff.max_abs_error = diff.max_abs_error.max(error);
                if diff.samples.len() < MAX_SAMPLES {
                    diff.samples.push(Sample {
                        offset: offset as u64,
                        expected: e,
                        actual: a,
                    });
                }
            }
        }
    }
    // Bytes after the last whole word
    for offset in words * 4..expected.len() {
        if expected[offset] != actual[offset] {
            diff.differing_bytes += 1;
            diff.words_mismatched += 1;
            if diff.samples.len() < MAX_SAMPLES {
                diff.samples.push(Sample {
                    offset: offset as u64,
                    expected: expected[offset] as u32,
                    actual: actual[offset] as u32,
                });
            }
        }
    }
    diff
}

#[cfg(test)]
mod tests {
    use super::*;

    fn floats(values: &[f32]) -> Vec<u8> {
        values.iter().flat_map(|v| v.to_le_bytes()).collect()
    }

    fn ints(values: &[u32]) -> Vec<u8> {
        values.iter().flat_map(|v| v.to_le_bytes()).collect()
    }

    fn no_reloc(_: u64, _: u64) -> bool {
        false
    }

    #[test]
    fn identical_memory_has_no_differences() {
        let data = floats(&[1.0, 2.0, 3.5]);
        let diff = diff_region(&data, &data, 4, Tolerance::default(), &no_reloc);
        assert_eq!(diff.differing_bytes, 0);
        assert_eq!(diff.words_mismatched, 0);
    }

    #[test]
    fn small_float_error_is_within_tolerance() {
        let expected = floats(&[100.0, -0.0, 5.0]);
        let actual = floats(&[100.001, 0.0, 5.0]);
        let diff = diff_region(&expected, &actual, 4, Tolerance::default(), &no_reloc);
        assert_eq!(diff.words_within_tolerance, 2);
        assert_eq!(diff.words_mismatched, 0);
        assert!(diff.max_abs_error > 0.0005);
    }

    #[test]
    fn large_float_error_is_a_mismatch() {
        let expected = floats(&[100.0, 1.0]);
        let actual = floats(&[101.0, 1.0]);
        let diff = diff_region(&expected, &actual, 4, Tolerance::default(), &no_reloc);
        assert_eq!(diff.words_mismatched, 1);
        assert_eq!(diff.samples[0].offset, 0);
    }

    #[test]
    fn integers_must_match_exactly() {
        // 5 vs 6 are denormals a float comparison would wave through, and so
        // are large integers and negative ones
        let expected = ints(&[5, 0x0100_0000, 0xffff_fffe, 0]);
        let actual = ints(&[6, 0x0100_0001, 0xffff_ffff, 1]);
        let diff = diff_region(&expected, &actual, 4, Tolerance::default(), &no_reloc);
        assert_eq!(diff.words_mismatched, 4);
    }

    #[test]
    fn exact_tolerance_rejects_any_difference() {
        let expected = floats(&[100.0]);
        let actual = floats(&[100.00001]);
        let diff = diff_region(&expected, &actual, 4, Tolerance::EXACT, &no_reloc);
        assert_eq!(diff.words_mismatched, 1);
    }

    #[test]
    fn relocated_pointers_are_not_differences() {
        let reloc = |e: u64, a: u64| e >= 0x1000 && e < 0x2000 && a == e - 0x1000 + 0x9000;
        let expected = ints(&[0x1010, 7]);
        let actual = ints(&[0x9010, 7]);
        let diff = diff_region(&expected, &actual, 4, Tolerance::default(), &reloc);
        assert_eq!(diff.words_relocated, 1);
        assert_eq!(diff.words_mismatched, 0);

        let expected64 = [0x1010u64.to_le_bytes(), 9u64.to_le_bytes()].concat();
        let actual64 = [0x9010u64.to_le_bytes(), 9u64.to_le_bytes()].concat();
        let diff = diff_region(&expected64, &actual64, 8, Tolerance::default(), &reloc);
        assert_eq!(diff.words_relocated, 2);
        assert_eq!(diff.words_mismatched, 0);
    }

    #[test]
    fn trailing_bytes_are_compared() {
        let diff = diff_region(
            &[0, 0, 0, 0, 1, 2],
            &[0, 0, 0, 0, 1, 3],
            4,
            Tolerance::default(),
            &no_reloc,
        );
        assert_eq!(diff.words_mismatched, 1);
        assert_eq!(diff.samples[0].offset, 5);
    }
}
