//! End-to-end and protocol tests for `chime-voice`.

use std::{path::Path, time::Instant};

use chime_voice::{Qwen3AsrEngine, SAMPLE_RATE, VoiceCoordinator, VoiceState};

fn read_pcm16_wav(path: &Path) -> Vec<f32> {
    let bytes = std::fs::read(path).unwrap_or_default();
    if bytes.len() <= 44 {
        return Vec::new();
    }
    // Locate the `data` chunk cleanly even when ffmpeg inserts metadata sub-chunks.
    let mut off = 12usize;
    while off + 8 <= bytes.len() {
        let id = &bytes[off..off + 4];
        let sz = u32::from_le_bytes([
            bytes[off + 4],
            bytes[off + 5],
            bytes[off + 6],
            bytes[off + 7],
        ]) as usize;
        let payload_start = off + 8;
        let payload_end = payload_start.saturating_add(sz).min(bytes.len());
        if id == b"data" {
            return bytes[payload_start..payload_end]
                .as_chunks::<2>()
                .0
                .iter()
                .map(|c| f32::from(i16::from_le_bytes(*c)) / 32768.0)
                .collect();
        }
        off = payload_end;
    }
    Vec::new()
}

#[test]
fn coordinator_rejects_missing_model_pack_cleanly() {
    let coord = VoiceCoordinator::new();
    let err = coord.start_session(chime_voice::StartSessionRequest {
        executable_path: Path::new("/nonexistent/Chime").to_path_buf(),
        model_dir: Path::new("/nonexistent/model").to_path_buf(),
        system_prompt: String::new(),
        live_preview: true,
        max_record_secs: 60,
    });
    assert!(err.is_err());
    assert_eq!(coord.snapshot().state, VoiceState::Idle);
}

#[test]
#[ignore = "requires local quantized Qwen3-ASR pack (CHIME_VOICE_PACK_DIR + CHIME_VOICE_WAV_DIR)"]
fn e2e_qwen3_asr_matches_python_reference() {
    let pack_dir = std::env::var("CHIME_VOICE_PACK_DIR")
        .unwrap_or_else(|_| "/tmp/chime-voice-p0/pack_a4e8d4".to_string());
    let wav_dir = std::env::var("CHIME_VOICE_WAV_DIR")
        .unwrap_or_else(|_| "/tmp/chime-voice-p0/wavs".to_string());

    let t0 = Instant::now();
    let engine = Qwen3AsrEngine::load_from_dir(Path::new(&pack_dir));
    assert!(engine.is_ok(), "load failed: {engine:?}");
    let Ok(engine) = engine else {
        return;
    };
    let load_ms = t0.elapsed().as_millis();
    println!("Rust MLX Qwen3-ASR loaded in {load_ms} ms");

    let cases = [
        ("zh_daily.wav", "", "产品评审会"),
        (
            "mix_dev2.wav",
            "Pull Request, main, cargo test, swift build",
            "Pull Request",
        ),
        ("mix_ai.wav", "Qwen3-ASR, Apple Silicon", "Apple Silicon"),
        ("zh_long.wav", "", "隐私安全"),
    ];

    for (file, prompt, must_contain) in cases {
        let wav_path = Path::new(&wav_dir).join(file);
        let pcm = read_pcm16_wav(&wav_path);
        assert!(!pcm.is_empty(), "empty wav: {}", wav_path.display());
        #[allow(clippy::cast_precision_loss)]
        let dur_s = pcm.len() as f64 / SAMPLE_RATE as f64;
        let ti = Instant::now();
        let text = engine.transcribe(&pcm, prompt, 256);
        assert!(text.is_ok(), "transcribe failed: {text:?}");
        let Ok(text) = text else {
            return;
        };
        let elapsed_ms = ti.elapsed().as_secs_f64() * 1000.0;
        let rtf = (elapsed_ms / 1000.0) / dur_s;
        println!("[{file:12}] dur={dur_s:.1}s rust_mlx={elapsed_ms:.1}ms RTF={rtf:.4} | {text}");
        assert!(
            text.contains(must_contain),
            "expected `{must_contain}` in `{text}`"
        );
    }
}
