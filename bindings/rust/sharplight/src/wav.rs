//! WAV files: PCM 8 / 16 / 24 / 32-bit and 32 / 64-bit float in, 16-bit PCM or 32-bit float out.
use std::fs;
use std::io;
use std::path::Path;

use crate::Audio;

fn invalid(message: impl Into<String>) -> io::Error {
    io::Error::new(io::ErrorKind::InvalidData, message.into())
}

/// Reads a WAV file into interleaved float samples (-1..1).
pub fn read_wav(path: impl AsRef<Path>) -> io::Result<Audio> {
    parse_wav(&fs::read(path)?)
}

/// Parses the bytes of a WAV file.
pub fn parse_wav(bytes: &[u8]) -> io::Result<Audio> {
    if bytes.len() < 12 || &bytes[0..4] != b"RIFF" || &bytes[8..12] != b"WAVE" {
        return Err(invalid("not a RIFF / WAVE file"));
    }
    let u16_at = |i: usize| u16::from_le_bytes([bytes[i], bytes[i + 1]]);
    let u32_at = |i: usize| u32::from_le_bytes([bytes[i], bytes[i + 1], bytes[i + 2], bytes[i + 3]]);
    let mut format = None;
    let mut pos = 12;
    while pos + 8 <= bytes.len() {
        let id = &bytes[pos..pos + 4];
        let size = u32_at(pos + 4) as usize;
        let body = pos + 8;
        let end = body.saturating_add(size).min(bytes.len());
        if id == b"fmt " {
            if size < 16 || body + 16 > bytes.len() {
                return Err(invalid("short fmt chunk"));
            }
            let mut tag = u16_at(body);
            if tag == 0xFFFE && size >= 40 {
                tag = u16_at(body + 24); // WAVE_FORMAT_EXTENSIBLE: the sub-format GUID starts with the tag
            }
            format = Some((tag, u16_at(body + 2) as u32, u32_at(body + 4), u16_at(body + 14)));
        } else if id == b"data" {
            let (tag, channels, sample_rate, bits) = format.ok_or_else(|| invalid("data before fmt"))?;
            if channels == 0 {
                return Err(invalid("no channels"));
            }
            let data = &bytes[body..end];
            let samples: Vec<f32> = match (tag, bits) {
                (1, 8) => data.iter().map(|&b| (b as f32 - 128.0) / 128.0).collect(),
                (1, 16) => data.chunks_exact(2).map(|c| i16::from_le_bytes([c[0], c[1]]) as f32 / 32768.0).collect(),
                (1, 24) => data.chunks_exact(3).map(|c| (i32::from_le_bytes([0, c[0], c[1], c[2]]) >> 8) as f32 / 8_388_608.0).collect(),
                (1, 32) => data.chunks_exact(4).map(|c| i32::from_le_bytes([c[0], c[1], c[2], c[3]]) as f32 / 2_147_483_648.0).collect(),
                (3, 32) => data.chunks_exact(4).map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]])).collect(),
                (3, 64) => data.chunks_exact(8).map(|c| f64::from_le_bytes(c.try_into().unwrap()) as f32).collect(),
                _ => return Err(invalid(format!("unsupported WAV format {tag} with {bits} bits"))),
            };
            return Ok(Audio { samples, sample_rate, channels });
        }
        pos = body + size + (size & 1);
    }
    Err(invalid("no data chunk"))
}

/// Writes audio as a 16-bit PCM WAV file (`float = false`) or a 32-bit float one.
pub fn write_wav(path: impl AsRef<Path>, audio: &Audio, float: bool) -> io::Result<()> {
    let channels = audio.channels.max(1) as u16;
    let bytes_per_sample: u16 = if float { 4 } else { 2 };
    let mut data = Vec::with_capacity(audio.samples.len() * bytes_per_sample as usize);
    for &s in &audio.samples {
        if float {
            data.extend_from_slice(&s.to_le_bytes());
        } else {
            data.extend_from_slice(&((s.clamp(-1.0, 1.0) * 32767.0).round() as i16).to_le_bytes());
        }
    }
    let mut out = Vec::with_capacity(44 + data.len());
    out.extend_from_slice(b"RIFF");
    out.extend_from_slice(&(36 + data.len() as u32).to_le_bytes());
    out.extend_from_slice(b"WAVEfmt ");
    out.extend_from_slice(&16u32.to_le_bytes());
    out.extend_from_slice(&(if float { 3u16 } else { 1u16 }).to_le_bytes());
    out.extend_from_slice(&channels.to_le_bytes());
    out.extend_from_slice(&audio.sample_rate.to_le_bytes());
    out.extend_from_slice(&(audio.sample_rate * channels as u32 * bytes_per_sample as u32).to_le_bytes());
    out.extend_from_slice(&(channels * bytes_per_sample).to_le_bytes());
    out.extend_from_slice(&(bytes_per_sample * 8).to_le_bytes());
    out.extend_from_slice(b"data");
    out.extend_from_slice(&(data.len() as u32).to_le_bytes());
    out.extend_from_slice(&data);
    fs::write(path, out)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn round_trips_16_bit_and_float() {
        let audio = Audio { samples: vec![0.0, 0.5, -0.5, 1.0], sample_rate: 16000, channels: 2 };
        let dir = std::env::temp_dir();
        for float in [false, true] {
            let path = dir.join(format!("sharplight-wav-{}-{float}.wav", std::process::id()));
            write_wav(&path, &audio, float).unwrap();
            let back = read_wav(&path).unwrap();
            std::fs::remove_file(&path).unwrap();
            assert_eq!((back.sample_rate, back.channels, back.frames()), (16000, 2, 2));
            for (a, b) in audio.samples.iter().zip(&back.samples) {
                assert!((a - b).abs() < 1e-4, "{a} vs {b}");
            }
        }
    }

    #[test]
    fn rejects_other_files() {
        assert!(parse_wav(b"not a wave file").is_err());
    }
}
