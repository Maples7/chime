//! Whisper-compatible 128-bin Log-Mel spectrogram extractor (Metal GPU via `mlx-rs`)
//! and lightweight energy-based voice activity detection.

use std::f64::consts::PI;

use mlx_rs::{
    Array,
    fft::rfft,
    ops::{abs, max, maximum},
};

use crate::VoiceError;

/// Target audio sample rate for Qwen3-ASR (`16 kHz` mono).
pub const SAMPLE_RATE: usize = 16_000;
/// FFT window length matching `WhisperFeatureExtractor`.
pub const N_FFT: usize = 400;
/// STFT hop length (`10 ms` at `16 kHz`).
pub const HOP_LENGTH: usize = 160;
/// Number of Mel filterbank bins for Qwen3-ASR.
pub const NUM_MEL_BINS: usize = 128;

/// Precomputed Slaney Mel filterbank and periodic Hann window for `16 kHz` Whisper log-mel.
#[derive(Debug)]
pub struct WhisperMelExtractor {
    hann: Vec<f32>,
    mel_filters: Array, // [201, 128] f32 on Metal
}

impl WhisperMelExtractor {
    /// Builds the 128-bin Slaney Mel filterbank (`n_fft=400`, `sr=16000`) matching
    /// Hugging Face `WhisperFeatureExtractor` (`mel_filter_bank(..., mel_scale="slaney",
    /// norm="slaney")`).
    ///
    /// # Errors
    ///
    /// Returns [`VoiceError::Mlx`] if allocating the filterbank tensor fails.
    pub fn new() -> Result<Self, VoiceError> {
        let mut hann = Vec::with_capacity(N_FFT);
        for n in 0..N_FFT {
            #[allow(clippy::cast_precision_loss)]
            let v = 0.5 * (1.0 - (2.0 * PI * (n as f64) / (N_FFT as f64)).cos());
            #[allow(clippy::cast_possible_truncation)]
            hann.push(v as f32);
        }

        let n_freqs = N_FFT / 2 + 1; // 201
        let filter_flat = build_slaney_mel_filters(n_freqs, NUM_MEL_BINS, 0.0, 8000.0, 16000.0);
        #[allow(clippy::cast_possible_truncation, clippy::cast_possible_wrap)]
        let mel_filters = Array::from_slice(&filter_flat, &[n_freqs as i32, NUM_MEL_BINS as i32]);
        Ok(Self { hann, mel_filters })
    }

    /// Computes `[128, T]` `f32` log-mel spectrogram matching `WhisperFeatureExtractor`.
    ///
    /// # Errors
    ///
    /// Returns [`VoiceError::Mlx`] on tensor operation failure.
    pub fn extract(&self, pcm: &[f32]) -> Result<Array, VoiceError> {
        self.extract_with_max(pcm).map(|(mel, _)| mel)
    }

    /// Computes `([128, T] log-mel, global_log10_max)` so streaming caches can detect if peak
    /// utterance loudness shifted enough to invalidate cached 8.0-second `AuT` windows.
    ///
    /// # Errors
    ///
    /// Returns [`VoiceError::Mlx`] on tensor operation failure.
    pub fn extract_with_max(&self, pcm: &[f32]) -> Result<(Array, f32), VoiceError> {
        if pcm.is_empty() {
            #[allow(clippy::cast_possible_truncation, clippy::cast_possible_wrap)]
            return Ok((
                Array::from_slice::<f32>(&[], &[NUM_MEL_BINS as i32, 0]),
                -10.0,
            ));
        }

        // Reflect-pad by N_FFT / 2 on both sides (matching PyTorch/HF `stft(..., center=True)`).
        let pad = N_FFT / 2;
        let n = pcm.len();
        let mut padded = Vec::with_capacity(n + 2 * pad);
        for i in (1..=pad).rev() {
            let idx = reflect_index(i, n);
            padded.push(pcm[idx]);
        }
        padded.extend_from_slice(pcm);
        for i in 1..=pad {
            let idx = reflect_index_right(n, i);
            padded.push(pcm[idx]);
        }

        // Number of STFT frames, dropping the final frame to match `WhisperFeatureExtractor`
        // (`stft[:, :-1]`).
        let total_frames = (padded.len().saturating_sub(N_FFT)) / HOP_LENGTH + 1;
        let num_frames = total_frames.saturating_sub(1).max(1);

        let mut framed = Vec::with_capacity(num_frames * N_FFT);
        for f in 0..num_frames {
            let start = f * HOP_LENGTH;
            for k in 0..N_FFT {
                framed.push(padded[start + k] * self.hann[k]);
            }
        }

        #[allow(clippy::cast_possible_truncation, clippy::cast_possible_wrap)]
        let (frames_i32, n_fft_i32) = (num_frames as i32, N_FFT as i32);
        let frames_arr = Array::from_slice(&framed, &[frames_i32, n_fft_i32]);
        let spec = rfft(&frames_arr, Some(n_fft_i32), Some(-1))
            .map_err(|e| VoiceError::Mlx(format!("rfft failed: {e}")))?;
        let mag = abs(&spec).map_err(|e| VoiceError::Mlx(format!("abs failed: {e}")))?;
        let power = mag
            .multiply(&mag)
            .map_err(|e| VoiceError::Mlx(format!("power failed: {e}")))?;

        // [num_frames, 201] @ [201, 128] -> [num_frames, 128] -> transpose -> [128, num_frames]
        let mel_t = power
            .matmul(&self.mel_filters)
            .map_err(|e| VoiceError::Mlx(format!("mel matmul failed: {e}")))?;
        let mel = mel_t
            .transpose_axes(&[1, 0])
            .map_err(|e| VoiceError::Mlx(format!("mel transpose failed: {e}")))?;

        let floor = Array::from_f32(1e-10_f32);
        let clamped = maximum(&mel, &floor)
            .map_err(|e| VoiceError::Mlx(format!("mel floor clamp failed: {e}")))?;
        let log10_spec = clamped
            .log10()
            .map_err(|e| VoiceError::Mlx(format!("mel log10 failed: {e}")))?;

        let max_val =
            max(&log10_spec, false).map_err(|e| VoiceError::Mlx(format!("mel max failed: {e}")))?;
        let dyn_floor = max_val
            .subtract(Array::from_f32(8.0_f32))
            .map_err(|e| VoiceError::Mlx(format!("mel dyn floor failed: {e}")))?;
        let log_spec = maximum(&log10_spec, &dyn_floor)
            .map_err(|e| VoiceError::Mlx(format!("mel dyn clamp failed: {e}")))?;

        let normed = log_spec
            .add(Array::from_f32(4.0_f32))
            .and_then(|v| v.divide(Array::from_f32(4.0_f32)))
            .map_err(|e| VoiceError::Mlx(format!("mel norm failed: {e}")))?;
        let max_scalar = max_val.item_cast::<f32>();
        Ok((normed, max_scalar))
    }
}

fn reflect_index(offset: usize, len: usize) -> usize {
    if len <= 1 {
        return 0;
    }
    let period = 2 * (len - 1);
    let m = offset % period;
    if m < len { m } else { period - m }
}

fn reflect_index_right(len: usize, offset: usize) -> usize {
    if len <= 1 {
        return 0;
    }
    let idx = (len - 1) + offset;
    let period = 2 * (len - 1);
    let m = idx % period;
    if m < len { m } else { period - m }
}

/// Slaney Hertz-to-Mel conversion matching `librosa.hz_to_mel(..., htk=False)`.
fn hz_to_mel_slaney(freq: f64) -> f64 {
    let f_min = 0.0;
    let f_sp = 200.0 / 3.0;
    let min_log_hz = 1000.0;
    let min_log_mel = (min_log_hz - f_min) / f_sp;
    let logstep = (6.4_f64).ln() / 27.0;
    if freq >= min_log_hz {
        min_log_mel + (freq / min_log_hz).ln() / logstep
    } else {
        (freq - f_min) / f_sp
    }
}

/// Slaney Mel-to-Hertz conversion matching `librosa.mel_to_hz(..., htk=False)`.
fn mel_to_hz_slaney(mel: f64) -> f64 {
    let f_min = 0.0;
    let f_sp = 200.0 / 3.0;
    let min_log_hz = 1000.0;
    let min_log_mel = (min_log_hz - f_min) / f_sp;
    let logstep = (6.4_f64).ln() / 27.0;
    if mel >= min_log_mel {
        min_log_hz * (logstep * (mel - min_log_mel)).exp()
    } else {
        f_min + f_sp * mel
    }
}

/// Returns a row-major `[n_freqs, n_mels]` Slaney-normalized triangular Mel filterbank.
fn build_slaney_mel_filters(
    n_freqs: usize,
    n_mels: usize,
    min_freq: f64,
    max_freq: f64,
    sample_rate: f64,
) -> Vec<f32> {
    let mel_min = hz_to_mel_slaney(min_freq);
    let mel_max = hz_to_mel_slaney(max_freq);
    let n_pts = n_mels + 2;
    let mut filter_freqs = Vec::with_capacity(n_pts);
    for i in 0..n_pts {
        #[allow(clippy::cast_precision_loss)]
        let m = mel_min + (mel_max - mel_min) * (i as f64) / ((n_pts - 1) as f64);
        filter_freqs.push(mel_to_hz_slaney(m));
    }

    let mut fft_freqs = Vec::with_capacity(n_freqs);
    for i in 0..n_freqs {
        #[allow(clippy::cast_precision_loss)]
        fft_freqs.push((sample_rate / 2.0) * (i as f64) / ((n_freqs - 1) as f64));
    }

    let mut out = vec![0.0_f32; n_freqs * n_mels];
    for m in 0..n_mels {
        let f_left = filter_freqs[m];
        let f_center = filter_freqs[m + 1];
        let f_right = filter_freqs[m + 2];
        let enorm = 2.0 / (f_right - f_left);
        for (k, &f) in fft_freqs.iter().enumerate() {
            let down = (f - f_left) / (f_center - f_left);
            let up = (f_right - f) / (f_right - f_center);
            let w = down.min(up).max(0.0) * enorm;
            #[allow(clippy::cast_possible_truncation)]
            {
                out[k * n_mels + m] = w as f32;
            }
        }
    }
    out
}

/// Computes normalized visual loudness in `0.0..=1.0` for UI waveform animation.
#[must_use]
pub fn compute_level(pcm: &[f32]) -> f32 {
    if pcm.is_empty() {
        return 0.0;
    }
    let peak = pcm.iter().fold(0.0_f32, |m, x| m.max(x.abs()));
    (peak * 4.0).clamp(0.0, 1.0)
}

/// Returns `true` when `pcm` contains enough acoustic speech energy to justify ASR decoding,
/// preventing hallucinations on pure silence or ambient microphone floor noise.
#[must_use]
pub fn has_speech_energy(pcm: &[f32]) -> bool {
    const FRAME_SAMPLES: usize = 320; // 20 ms at 16 kHz
    const RMS_THRESHOLD: f32 = 0.008;
    const MIN_ACTIVE_FRAMES: usize = 3; // >= 60 ms of non-silence

    if pcm.len() < FRAME_SAMPLES * MIN_ACTIVE_FRAMES {
        return false;
    }
    let mut active = 0usize;
    for chunk in pcm.as_chunks::<FRAME_SAMPLES>().0 {
        let sum_sq: f32 = chunk.iter().map(|&s| s * s).sum();
        #[allow(clippy::cast_precision_loss)]
        let rms = (sum_sq / (FRAME_SAMPLES as f32)).sqrt();
        if rms >= RMS_THRESHOLD {
            active += 1;
            if active >= MIN_ACTIVE_FRAMES {
                return true;
            }
        }
    }
    false
}

/// Finds a low-energy split index inside `[min_sample, max_sample]` for long-utterance chunking.
#[must_use]
pub fn find_low_energy_split(pcm: &[f32], min_sample: usize, max_sample: usize) -> usize {
    let win = 1600; // 100 ms window
    let start = min_sample.min(pcm.len());
    let end = max_sample.min(pcm.len());
    if end <= start + win {
        return end;
    }
    let mut best_pos = end;
    let mut best_energy = f32::INFINITY;
    let mut pos = start;
    while pos + win <= end {
        let e: f32 = pcm[pos..pos + win].iter().map(|&s| s * s).sum();
        if e < best_energy {
            best_energy = e;
            best_pos = pos + win / 2;
        }
        pos += 320; // 20 ms stride
    }
    best_pos
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn speech_energy_distinguishes_silence_and_tone() {
        let silence = vec![0.0_f32; SAMPLE_RATE];
        assert!(!has_speech_energy(&silence));
        #[allow(clippy::cast_precision_loss)]
        let tone: Vec<f32> = (0..SAMPLE_RATE)
            .map(|i| 0.08 * (i as f32 * 0.1).sin())
            .collect();
        assert!(has_speech_energy(&tone));
        assert!(compute_level(&tone) > 0.2);
    }

    #[test]
    fn mel_extractor_produces_expected_shape() {
        let ext = WhisperMelExtractor::new();
        assert!(ext.is_ok());
        if let Ok(ext) = ext {
            let pcm = vec![0.01_f32; SAMPLE_RATE]; // 1.0 s -> 100 frames
            let mel = ext.extract(&pcm);
            assert!(mel.is_ok());
            if let Ok(mel) = mel {
                assert_eq!(mel.shape(), &[128, 100]);
            }
        }
    }
}
