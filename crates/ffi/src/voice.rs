//! C-ABI bridge for Chime's 100% offline MLX voice dictation (`chime_voice_*`).
//!
//! Audio PCM is pushed from `AVAudioEngine`'s realtime tap thread while Swift polls snapshots on
//! `@MainActor`; [`ChimeVoiceHandle`] is internally synchronized and thread-safe.

use std::{
    ffi::{CStr, CString, c_char},
    path::PathBuf,
    time::Duration,
};

use chime_voice::{
    DEFAULT_IDLE_EXIT_SECS, StartSessionRequest, VoiceCoordinator, VoiceOutputStyle,
    run_stdio_worker,
};

/// Opaque thread-safe handle owned by Swift's `ChimeVoiceController`.
#[derive(Debug, Default)]
pub struct ChimeVoiceHandle {
    coordinator: VoiceCoordinator,
}

fn to_c_string(s: &str) -> *mut c_char {
    CString::new(s.replace('\0', "")).map_or(std::ptr::null_mut(), CString::into_raw)
}

unsafe fn opt_str(ptr: *const c_char) -> Option<String> {
    if ptr.is_null() {
        return None;
    }
    // SAFETY: Caller passes null or a valid NUL-terminated UTF-8 string.
    let s = unsafe { CStr::from_ptr(ptr) }
        .to_string_lossy()
        .into_owned();
    if s.is_empty() { None } else { Some(s) }
}

/// Entry point invoked by `Chime.app/Contents/MacOS/Chime --voice-worker` BEFORE `IMKServer` or
/// `NSApplication` is ever initialized. Runs the isolated MLX ASR worker loop and returns an exit
/// status (`0` on clean exit, `1` on fatal error).
#[unsafe(no_mangle)]
pub extern "C" fn chime_voice_worker_main(idle_timeout_secs: u64) -> i32 {
    let secs = if idle_timeout_secs == 0 {
        DEFAULT_IDLE_EXIT_SECS
    } else {
        idle_timeout_secs
    };
    match std::panic::catch_unwind(|| run_stdio_worker(Duration::from_secs(secs))) {
        Ok(Ok(())) => 0,
        Ok(Err(_)) | Err(_) => 1,
    }
}

/// Allocates a voice coordinator handle (does not spawn a worker subprocess until dictation
/// starts).
#[unsafe(no_mangle)]
pub extern "C" fn chime_voice_new() -> *mut ChimeVoiceHandle {
    Box::into_raw(Box::new(ChimeVoiceHandle::default()))
}

/// Frees a [`ChimeVoiceHandle`] and terminates any warm worker subprocess.
///
/// # Safety
///
/// `voice` must be null or an un-freed pointer returned by [`chime_voice_new`].
#[unsafe(no_mangle)]
pub unsafe extern "C" fn chime_voice_free(voice: *mut ChimeVoiceHandle) {
    if !voice.is_null() {
        // SAFETY: Allocated via `Box::into_raw`.
        unsafe { drop(Box::from_raw(voice)) };
    }
}

/// Starts a local MLX `Qwen3-ASR-0.6B` dictation session using `executable_path --voice-worker`.
/// Returns `NULL` on success, or an error string to free with [`crate::chime_string_free`].
///
/// # Safety
///
/// `voice` must be valid; path/prompt pointers must be null or valid NUL-terminated UTF-8 strings.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn chime_voice_start(
    voice: *mut ChimeVoiceHandle,
    executable_path: *const c_char,
    model_dir: *const c_char,
    system_prompt: *const c_char,
    prev_commit: *const c_char,
    live_preview: bool,
    max_record_secs: u64,
    output_style: *const c_char,
) -> *mut c_char {
    if voice.is_null() {
        return to_c_string("voice handle is null");
    }
    // SAFETY: Caller contract.
    let (Some(exe), Some(dir)) = (unsafe { opt_str(executable_path) }, unsafe {
        opt_str(model_dir)
    }) else {
        return to_c_string("缺少语音模型目录或可执行文件路径");
    };
    // SAFETY: Caller contract.
    let prompt = unsafe { opt_str(system_prompt) }.unwrap_or_default();
    // SAFETY: Caller contract.
    let prev = unsafe { opt_str(prev_commit) }.unwrap_or_default();
    // SAFETY: Caller contract.
    let style = unsafe { opt_str(output_style) }.map_or(VoiceOutputStyle::LightClean, |s| {
        VoiceOutputStyle::from_config_str(&s)
    });
    // SAFETY: `voice` is valid and internally synchronized.
    let handle = unsafe { &*voice };
    match handle.coordinator.start_session(StartSessionRequest {
        executable_path: PathBuf::from(exe),
        model_dir: PathBuf::from(dir),
        system_prompt: prompt,
        prev_commit: prev,
        live_preview,
        max_record_secs,
        output_style: style,
    }) {
        Ok(()) => std::ptr::null_mut(),
        Err(e) => to_c_string(&e.to_string()),
    }
}

/// Appends `len` mono `16 kHz` `f32` PCM samples to the running session (non-blocking).
///
/// # Safety
///
/// `voice` must be null or valid; `samples` must point to `len` readable `f32` values.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn chime_voice_push_pcm(
    voice: *mut ChimeVoiceHandle,
    samples: *const f32,
    len: usize,
) {
    if voice.is_null() || samples.is_null() || len == 0 {
        return;
    }
    // SAFETY: Caller guarantees `len` readable samples.
    let pcm = unsafe { std::slice::from_raw_parts(samples, len) };
    // SAFETY: `voice` is valid and internally synchronized.
    let handle = unsafe { &*voice };
    handle.coordinator.push_pcm(pcm);
}

/// Signals hotkey release; the worker completes final decoding and transitions to `done`.
///
/// # Safety
///
/// `voice` must be null or valid.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn chime_voice_stop(voice: *mut ChimeVoiceHandle) {
    if voice.is_null() {
        return;
    }
    // SAFETY: `voice` is valid.
    unsafe { &*voice }.coordinator.stop();
}

/// Cancels the active dictation session and discards uncommitted text.
///
/// # Safety
///
/// `voice` must be null or valid.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn chime_voice_cancel(voice: *mut ChimeVoiceHandle) {
    if voice.is_null() {
        return;
    }
    // SAFETY: `voice` is valid.
    unsafe { &*voice }.coordinator.cancel();
}

/// Marks the finished session idle after text has been committed (keeps worker warm for 120s).
///
/// # Safety
///
/// `voice` must be null or valid.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn chime_voice_end(voice: *mut ChimeVoiceHandle) {
    if voice.is_null() {
        return;
    }
    // SAFETY: `voice` is valid.
    unsafe { &*voice }.coordinator.end();
}

/// Immediately shuts down the warm `--voice-worker` subprocess to reclaim 100% of unified memory.
///
/// # Safety
///
/// `voice` must be null or valid.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn chime_voice_shutdown_worker(voice: *mut ChimeVoiceHandle) {
    if voice.is_null() {
        return;
    }
    // SAFETY: `voice` is valid.
    unsafe { &*voice }.coordinator.shutdown_worker();
}

/// Returns the current [`chime_voice::VoiceSnapshot`] encoded as JSON. Free with
/// [`crate::chime_string_free`].
///
/// # Safety
///
/// `voice` must be null or valid.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn chime_voice_snapshot(voice: *mut ChimeVoiceHandle) -> *mut c_char {
    if voice.is_null() {
        return std::ptr::null_mut();
    }
    // SAFETY: `voice` is valid.
    let snap = unsafe { &*voice }.coordinator.take_snapshot();
    to_c_string(&serde_json::to_string(&snap).unwrap_or_else(|_| "{}".into()))
}
