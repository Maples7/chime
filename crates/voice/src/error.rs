//! Error types for offline MLX voice recognition and worker IPC.

use std::io;

use thiserror::Error;

/// Errors produced by `chime-voice`.
#[derive(Debug, Error)]
pub enum VoiceError {
    /// Model directory or required pack file is missing or invalid.
    #[error("invalid voice model pack: {0}")]
    InvalidPack(String),
    /// Failed to parse JSON metadata or tokenizer tables.
    #[error("voice metadata parse error: {0}")]
    Parse(String),
    /// MLX Metal tensor or operator failure.
    #[error("MLX voice inference error: {0}")]
    Mlx(String),
    /// Subprocess or socket I/O failure.
    #[error("voice worker I/O error: {0}")]
    Io(#[from] io::Error),
    /// Protocol framing or unexpected worker state error.
    #[error("voice worker protocol error: {0}")]
    Protocol(String),
}
