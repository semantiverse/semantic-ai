//! Post-processing and serialization of embedding vectors.

use base64::{Engine as _, engine::general_purpose::STANDARD};

/// Scales a vector to unit L2 norm. Leaves a zero vector unchanged.
pub fn l2_normalize(v: &mut [f32]) {
    let norm = v.iter().map(|&x| f64::from(x).powi(2)).sum::<f64>().sqrt();
    if norm > 0.0 {
        for x in v {
            *x = (f64::from(*x) / norm) as f32;
        }
    }
}

/// Keeps the first `dims` coordinates and optionally normalizes the prefix.
/// Requires `0 < dims <= v.len()`. Validate dimensions against the model first.
pub fn truncate_dims(v: &mut Vec<f32>, dims: u32, renormalize: bool) {
    debug_assert!(dims > 0 && dims as usize <= v.len());
    v.truncate(dims as usize);
    if renormalize {
        l2_normalize(v);
    }
}

/// Encodes little-endian f32 bytes as standard base64 for OpenAI-compatible responses.
pub fn encode_base64_f32(v: &[f32]) -> String {
    let bytes: Vec<_> = v.iter().flat_map(|x| x.to_le_bytes()).collect();
    STANDARD.encode(bytes)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn truncation_keeps_the_prefix_and_can_normalize_it() {
        for scale in [1.0, f32::MIN_POSITIVE, f32::MAX / 8.0] {
            let original = vec![3.0 * scale, -4.0 * scale, 7.0 * scale];
            let mut raw = original.clone();
            truncate_dims(&mut raw, 2, false);
            assert_eq!(raw, original[..2]);

            let mut normalized = original;
            truncate_dims(&mut normalized, 2, true);
            assert_eq!(normalized.len(), 2);
            assert!((normalized[0] - 0.6).abs() < 1e-6);
            assert!((normalized[1] + 0.8).abs() < 1e-6);
            assert!((normalized.iter().map(|x| x * x).sum::<f32>() - 1.0).abs() < 1e-6);
        }

        let mut zero = vec![0.0, 0.0, 7.0];
        truncate_dims(&mut zero, 2, true);
        assert_eq!(zero, [0.0, 0.0]);
    }

    #[test]
    fn base64_encodes_little_endian_float_bytes() {
        let encoded = encode_base64_f32(&[1.0, -2.0]);
        assert_eq!(
            STANDARD.decode(encoded).unwrap(),
            [0, 0, 128, 63, 0, 0, 0, 192]
        );
    }
}
