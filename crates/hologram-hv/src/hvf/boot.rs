//! Load an unmodified arm64 distribution kernel: EFI zboot, gzip, or a raw `Image`.

use crate::machine::MachineError;

/// The ARM64 `Image` inside `bytes`.
///
/// # Errors
///
/// [`MachineError::Boot`] when the bytes are not an Image this loader knows.
pub fn image_from(bytes: &[u8]) -> Result<Vec<u8>, MachineError> {
    if bytes.starts_with(b"MZ") {
        return zboot(bytes);
    }
    if bytes.starts_with(&[0x1f, 0x8b]) {
        return gunzip(bytes);
    }
    if is_image(bytes) {
        return Ok(bytes.to_vec());
    }
    Err(MachineError::Boot(
        "the kernel is not an arm64 Image, gzip, or EFI zboot".into(),
    ))
}

fn is_image(b: &[u8]) -> bool {
    b.len() > 64 && b.get(56..60) == Some(b"ARM\x64")
}

fn zboot(bytes: &[u8]) -> Result<Vec<u8>, MachineError> {
    if bytes.get(4..8) != Some(b"zimg") {
        return Err(MachineError::Boot(
            "EFI kernel without a zimg header".into(),
        ));
    }
    let off = u32_at(bytes, 8)? as usize;
    let len = u32_at(bytes, 12)? as usize;
    let payload = bytes
        .get(off..off + len)
        .ok_or_else(|| MachineError::Boot("zboot payload outside the file".into()))?;
    let img = if payload.starts_with(&[0x1f, 0x8b]) {
        gunzip(payload)?
    } else {
        payload.to_vec()
    };
    if !is_image(&img) {
        return Err(MachineError::Boot(
            "zboot payload is not an arm64 Image".into(),
        ));
    }
    Ok(img)
}

fn gunzip(bytes: &[u8]) -> Result<Vec<u8>, MachineError> {
    let mut d = flate2_decode(bytes)?;
    if !is_image(&d) {
        // A gzip of something that is itself gzip, or a raw Image after one layer.
        if d.starts_with(&[0x1f, 0x8b]) {
            d = flate2_decode(&d)?;
        }
    }
    if !is_image(&d) {
        return Err(MachineError::Boot(
            "gzip payload is not an arm64 Image".into(),
        ));
    }
    Ok(d)
}

fn flate2_decode(bytes: &[u8]) -> Result<Vec<u8>, MachineError> {
    miniz_oxide::inflate::decompress_to_vec_with_limit(gzip_deflate(bytes)?, 64 << 20)
        .map_err(|e| MachineError::Boot(format!("gzip: {e:?}")))
}

fn gzip_deflate(bytes: &[u8]) -> Result<&[u8], MachineError> {
    if bytes.len() < 10 || bytes[0] != 0x1f || bytes[1] != 0x8b || bytes[2] != 8 {
        return Err(MachineError::Boot("not a gzip member".into()));
    }
    let mut i = 10usize;
    let flags = bytes[3];
    if flags & 4 != 0 {
        let raw = bytes.get(i..i + 2).ok_or_else(short)?;
        let n = u16::from_le_bytes([raw[0], raw[1]]) as usize;
        i = i + 2 + n;
    }
    if flags & 8 != 0 {
        i = skip_cstr(bytes, i)?;
    }
    if flags & 16 != 0 {
        i = skip_cstr(bytes, i)?;
    }
    if flags & 2 != 0 {
        i += 2;
    }
    bytes
        .get(i..bytes.len().saturating_sub(8))
        .ok_or_else(short)
}

fn skip_cstr(bytes: &[u8], mut i: usize) -> Result<usize, MachineError> {
    while i < bytes.len() && bytes[i] != 0 {
        i += 1;
    }
    if i >= bytes.len() {
        return Err(short());
    }
    Ok(i + 1)
}

fn u32_at(b: &[u8], at: usize) -> Result<u32, MachineError> {
    let s = b.get(at..at + 4).ok_or_else(short)?;
    Ok(u32::from_le_bytes([s[0], s[1], s[2], s[3]]))
}

fn short() -> MachineError {
    MachineError::Boot("kernel header is truncated".into())
}

/// Text offset from the Image header.
#[must_use]
pub fn text_offset(image: &[u8]) -> u64 {
    image
        .get(8..16)
        .and_then(|s| s.try_into().ok())
        .map(u64::from_le_bytes)
        .unwrap_or(0)
}
