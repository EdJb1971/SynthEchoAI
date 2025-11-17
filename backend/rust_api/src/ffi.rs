// Manual FFI bindings for SynthEcho C++ core
// This is a temporary manual implementation until bindgen works

use std::ffi::CString;
use std::os::raw::{c_char, c_int};
use tokio::task;

#[link(name = "synth_echo_core_lib")]
extern "C" {
    fn synth_echo_init(
        model_dir: *const c_char,
        speaker_encoder_path: *const c_char,
        config_json: *const c_char,
    ) -> c_int;

    fn synth_echo_synthesize_batch(
        input_json: *const c_char,
        output_buffer: *mut c_char,
        buffer_size: usize,
    ) -> c_int;

    fn synth_echo_cleanup();
}

pub struct SynthEchoFFI;

impl SynthEchoFFI {
    pub fn init(model_dir: &str, speaker_encoder_path: &str, config_json: &str) -> Result<(), String> {
        let model_dir_c = CString::new(model_dir).map_err(|e| e.to_string())?;
        let speaker_encoder_c = CString::new(speaker_encoder_path).map_err(|e| e.to_string())?;
        let config_c = CString::new(config_json).map_err(|e| e.to_string())?;

        let result = unsafe {
            synth_echo_init(
                model_dir_c.as_ptr(),
                speaker_encoder_c.as_ptr(),
                config_c.as_ptr(),
            )
        };

        if result == 0 {
            Ok(())
        } else {
            Err(format!("FFI init failed with code: {}", result))
        }
    }

    pub fn synthesize_batch(input_json: &str, buffer_size: usize) -> Result<String, String> {
        let input_c = CString::new(input_json).map_err(|e| e.to_string())?;
        let mut buffer = vec![0u8; buffer_size];

        let result = unsafe {
            synth_echo_synthesize_batch(
                input_c.as_ptr(),
                buffer.as_mut_ptr() as *mut c_char,
                buffer_size,
            )
        };

        if result == 0 {
            // Find the null terminator
            let len = buffer.iter().position(|&x| x == 0).unwrap_or(buffer_size);
            let output = String::from_utf8(buffer[..len].to_vec())
                .map_err(|e| format!("Invalid UTF-8 in output: {}", e))?;
            Ok(output)
        } else {
            Err(format!("FFI synthesis failed with code: {}", result))
        }
    }

    pub fn cleanup() {
        unsafe {
            synth_echo_cleanup();
        }
    }
}

// Safe async wrapper
pub struct SynthEcho {
    initialized: bool,
}

impl SynthEcho {
    pub fn new() -> Self {
        Self { initialized: false }
    }

    pub async fn initialize(&mut self, model_dir: String, speaker_encoder_path: String, config_json: String) -> Result<(), String> {
        let result = task::spawn_blocking(move || {
            SynthEchoFFI::init(&model_dir, &speaker_encoder_path, &config_json)
        }).await.map_err(|e| format!("Task join error: {}", e))?;

        self.initialized = result.is_ok();
        result
    }

    pub async fn synthesize(&self, input_json: String) -> Result<String, String> {
        if !self.initialized {
            return Err("SynthEcho not initialized".to_string());
        }

        task::spawn_blocking(move || {
            SynthEchoFFI::synthesize_batch(&input_json, 1024 * 1024) // 1MB buffer
        }).await.map_err(|e| format!("Task join error: {}", e))?
    }
}

impl Drop for SynthEcho {
    fn drop(&mut self) {
        if self.initialized {
            SynthEchoFFI::cleanup();
        }
    }
}