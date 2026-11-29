//! Minimal NumPy `.npy` reader.
//!
//! `.mdaa` packs store captured frames as `frames/regionN.npz`, which is a plain
//! zip archive containing one `.npy` member (`frames`).  Pulling in a full
//! ndarray stack just to read a `(T, H, W, 3)` uint8 tensor is overkill, so this
//! module implements the small (and very stable) NPY container format directly.
//!
//! Supported dtypes: `u1/i1`, `u2/i2`, `u4/i4`, `f4`, `f8` in little-endian
//! order (the only order NumPy produces on x86/ARM).  Fortran-ordered arrays are
//! rejected: AnimaEngine never writes them.

use anyhow::{bail, Context, Result};

/// Maximum size of a `.npy` payload (after the header) accepted from a pack.
pub const MAX_NPY_BYTES: usize = 256 * 1024 * 1024;
/// Maximum number of array elements.  A captured frame stack is normally a few
/// million values at most; this stops crafted shapes from overflowing size
/// calculations or exhausting memory.
pub const MAX_NPY_ELEMENTS: u64 = 64 * 1024 * 1024;
/// Maximum size of the textual `.npy` header.
pub const MAX_NPY_HEADER_BYTES: usize = 1024 * 1024;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum DType {
    U8,
    I8,
    U16,
    I16,
    U32,
    I32,
    F32,
    F64,
}

impl DType {
    pub fn item_size(self) -> usize {
        match self {
            DType::U8 | DType::I8 => 1,
            DType::U16 | DType::I16 => 2,
            DType::U32 | DType::I32 | DType::F32 => 4,
            DType::F64 => 8,
        }
    }
}

#[derive(Debug, Clone)]
pub struct NpyArray {
    pub shape: Vec<usize>,
    pub dtype: DType,
    /// Raw little-endian payload, exactly `numel() * dtype.item_size()` bytes.
    pub data: Vec<u8>,
    pub fortran_order: bool,
}

impl NpyArray {
    pub fn numel(&self) -> usize {
        self.shape.iter().product()
    }

    /// Read element `i` and normalize it to 0..=255.
    pub fn sample_u8(&self, i: usize) -> u8 {
        let off = i * self.dtype.item_size();
        let d = &self.data;
        match self.dtype {
            DType::U8 => d[off],
            DType::I8 => (d[off] as i8).clamp(0, 127) as u8,
            DType::U16 => u16::from_le_bytes([d[off], d[off + 1]]).min(255) as u8,
            DType::I16 => (i16::from_le_bytes([d[off], d[off + 1]]).clamp(0, 255)) as u8,
            DType::U32 => {
                u32::from_le_bytes([d[off], d[off + 1], d[off + 2], d[off + 3]]).min(255) as u8
            }
            DType::I32 => {
                (i32::from_le_bytes([d[off], d[off + 1], d[off + 2], d[off + 3]]).clamp(0, 255))
                    as u8
            }
            DType::F32 => {
                let v = f32::from_le_bytes([d[off], d[off + 1], d[off + 2], d[off + 3]]);
                // NumPy float images are usually 0..1, but tolerate 0..255 too.
                let v = if v.abs() <= 1.0 { v * 255.0 } else { v };
                v.round().clamp(0.0, 255.0) as u8
            }
            DType::F64 => {
                let mut b = [0u8; 8];
                b.copy_from_slice(&d[off..off + 8]);
                let v = f64::from_le_bytes(b);
                let v = if v.abs() <= 1.0 { v * 255.0 } else { v };
                v.round().clamp(0.0, 255.0) as u8
            }
        }
    }
}

pub fn parse_npy(bytes: &[u8]) -> Result<NpyArray> {
    const MAGIC: &[u8] = b"\x93NUMPY";
    if bytes.len() < 10 || &bytes[..6] != MAGIC {
        bail!("not a .npy file (bad magic)");
    }
    let major = bytes[6];
    let (header_len, data_start) = match major {
        1 => (u16::from_le_bytes([bytes[8], bytes[9]]) as usize, 10usize),
        2 | 3 => {
            if bytes.len() < 12 {
                bail!("truncated .npy header");
            }
            (
                u32::from_le_bytes([bytes[8], bytes[9], bytes[10], bytes[11]]) as usize,
                12usize,
            )
        }
        other => bail!("unsupported .npy version {other}"),
    };
    let header_end = data_start
        .checked_add(header_len)
        .context("npy header length overflow")?;
    if header_len > MAX_NPY_HEADER_BYTES {
        bail!("npy header is too large ({header_len} bytes, limit {MAX_NPY_HEADER_BYTES})");
    }
    if header_end > bytes.len() {
        bail!("truncated .npy header");
    }
    let header = std::str::from_utf8(&bytes[data_start..header_end])
        .context("npy header is not valid utf-8")?;
    if !header.trim_start().starts_with('{') {
        bail!("npy header is not a dict literal");
    }

    let descr = extract_descr(header).context("npy header has no 'descr'")?;
    let (dtype, big_endian) =
        parse_descr(&descr).with_context(|| format!("unsupported npy dtype {descr:?}"))?;
    if big_endian && dtype.item_size() > 1 {
        bail!("big-endian npy arrays are not supported");
    }

    let fortran_order = header
        .split("'fortran_order'")
        .nth(1)
        .or_else(|| header.split("\"fortran_order\"").nth(1))
        .map(|rest| rest.contains("True"))
        .unwrap_or(false);
    if fortran_order {
        bail!("Fortran-ordered npy arrays are not supported");
    }

    let shape = extract_shape(header).context("npy header has no 'shape'")?;
    let numel = shape
        .iter()
        .try_fold(1u64, |acc, dim| acc.checked_mul(*dim as u64))
        .context("npy array size overflow")?;
    if numel > MAX_NPY_ELEMENTS {
        bail!("npy array has too many elements ({numel}, limit {MAX_NPY_ELEMENTS})");
    }
    let expected = numel
        .checked_mul(dtype.item_size() as u64)
        .context("npy array size overflow")?;
    if expected > MAX_NPY_BYTES as u64 {
        bail!("npy array is too large ({expected} bytes, limit {MAX_NPY_BYTES})");
    }
    let payload = &bytes[header_end..];
    if payload.len() as u64 > MAX_NPY_BYTES as u64 {
        bail!(
            "npy payload is too large ({} bytes, limit {MAX_NPY_BYTES})",
            payload.len()
        );
    }
    if (payload.len() as u64) < expected {
        bail!(
            "npy payload too short: expected {expected} bytes, got {}",
            payload.len()
        );
    }
    Ok(NpyArray {
        shape,
        dtype,
        data: payload[..expected as usize].to_vec(),
        fortran_order,
    })
}

fn extract_quoted(header: &str, key: &str) -> Option<String> {
    let key_pos = header
        .find(&format!("'{key}'"))
        .or_else(|| header.find(&format!("\"{key}\"")))?;
    let rest = &header[key_pos..];
    let colon = rest.find(':')?;
    let after = &rest[colon + 1..];
    let quote_pos = after.find(['\'', '"'])?;
    let quote = after.as_bytes()[quote_pos] as char;
    let body = &after[quote_pos + 1..];
    let end = body.find(quote)?;
    Some(body[..end].to_string())
}

fn extract_descr(header: &str) -> Option<String> {
    extract_quoted(header, "descr")
}

fn extract_shape(header: &str) -> Option<Vec<usize>> {
    let key_pos = header
        .find("'shape'")
        .or_else(|| header.find("\"shape\""))?;
    let rest = &header[key_pos..];
    let open = rest.find('(')?;
    let close = rest[open..].find(')')? + open;
    let inner = &rest[open + 1..close];
    if inner.trim().is_empty() {
        return Some(Vec::new());
    }
    let mut dims = Vec::new();
    for part in inner.split(',') {
        let part = part.trim().trim_end_matches(',').trim();
        if part.is_empty() {
            continue;
        }
        dims.push(part.parse::<usize>().ok()?);
    }
    Some(dims)
}

fn parse_descr(descr: &str) -> Option<(DType, bool)> {
    let bytes = descr.as_bytes();
    let (endian, rest) = match bytes.first()? {
        b'<' | b'=' | b'|' => (false, &descr[1..]),
        b'>' => (true, &descr[1..]),
        _ => (false, descr),
    };
    let dtype = match rest {
        "u1" | "uint8" => DType::U8,
        "i1" | "int8" => DType::I8,
        "u2" | "uint16" => DType::U16,
        "i2" | "int16" => DType::I16,
        "u4" | "uint32" => DType::U32,
        "i4" | "int32" => DType::I32,
        "f4" | "float32" => DType::F32,
        "f8" | "float64" => DType::F64,
        _ => return None,
    };
    Some((dtype, endian))
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Build an uncompressed .npy image exactly like `np.save` would for a C-order
    /// uint8 tensor.  Handy for tests and for the sample generator.
    pub fn build_npy_u8(shape: &[usize], payload: &[u8]) -> Vec<u8> {
        let mut header = format!(
            "{{'descr': '|u1', 'fortran_order': False, 'shape': ({}), }}",
            shape
                .iter()
                .map(|d| d.to_string())
                .collect::<Vec<_>>()
                .join(", ")
        );
        // NPY v1: total header (10 + len) must be a multiple of 16; last byte '\n'.
        while (10 + header.len() + 1) % 16 != 0 {
            header.push(' ');
        }
        header.push('\n');

        let mut out = Vec::new();
        out.extend_from_slice(b"\x93NUMPY\x01\x00");
        out.extend_from_slice(&(header.len() as u16).to_le_bytes());
        out.extend_from_slice(header.as_bytes());
        out.extend_from_slice(payload);
        out
    }

    #[test]
    fn parses_4d_uint8_tensor() {
        let shape = [2usize, 3, 4, 3];
        let payload: Vec<u8> = (0..2 * 3 * 4 * 3).map(|i| (i % 256) as u8).collect();
        let npy = build_npy_u8(&shape, &payload);
        let arr = parse_npy(&npy).unwrap();
        assert_eq!(arr.shape, shape);
        assert_eq!(arr.dtype, DType::U8);
        assert_eq!(arr.numel(), 2 * 3 * 4 * 3);
        assert_eq!(arr.sample_u8(5), payload[5]);
    }

    #[test]
    fn rejects_garbage() {
        assert!(parse_npy(b"nope").is_err());
    }

    #[test]
    fn rejects_oversized_shapes_and_payloads() {
        // A tiny payload claiming an enormous array must fail before any
        // allocation proportional to the claimed shape.
        let huge = build_npy_u8(&[100_000, 100_000, 100_000], &[]);
        let err = parse_npy(&huge).unwrap_err().to_string();
        assert!(
            err.contains("too many elements") || err.contains("too large"),
            "{err}"
        );

        // A payload larger than the configured limit is rejected even when the
        // shape is small.
        let shape = [1usize, 16, 16, 3];
        let mut npy = build_npy_u8(&shape, &vec![0u8; 16 * 16 * 3]);
        npy.extend_from_slice(&vec![0u8; MAX_NPY_BYTES + 1]);
        assert!(parse_npy(&npy).is_err());
    }
}
