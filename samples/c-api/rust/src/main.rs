//! Sharplight's C API from Rust: load a GGUF chat model, ask for a JSON answer that matches a schema, stream an answer and cancel it,
//! unload. Usage: `sharplight-chat MODEL.gguf [DEVICE]` (DEVICE: auto, cpu, gpu, metal, vulkan, an id such as vulkan:0).
//! Build: `SHARPLIGHT_LIB_DIR=<package>/lib cargo run --release -- model.gguf` (README.md).
mod sys;

use std::ffi::{CStr, CString};
use std::os::raw::{c_char, c_void};
use std::panic::{catch_unwind, AssertUnwindSafe};
use std::process::ExitCode;
use std::ptr;
use sys::*;

/// Turns a status and its error message (freed here) into a Result.
fn check(what: &str, status: sharplight_status, error: *mut c_char) -> Result<(), String> {
    if status == SHARPLIGHT_OK {
        return Ok(());
    }
    // SAFETY: the library returns a NUL-terminated message we own, or NULL; status names are static.
    unsafe {
        let name = CStr::from_ptr(sharplight_status_name(status)).to_string_lossy().into_owned();
        let message = if error.is_null() { String::new() } else { CStr::from_ptr(error).to_string_lossy().into_owned() };
        sharplight_free(error.cast());
        Err(format!("{what}: {name}: {message}"))
    }
}

/// Like `check`, and after a device loss says whether the model can be loaded again or the process must restart.
fn check_device(engine: *mut sharplight_engine, what: &str, status: sharplight_status, error: *mut c_char) -> Result<(), String> {
    let failed = check(what, status, error);
    if status != SHARPLIGHT_ERROR_DEVICE_LOST {
        return failed;
    }
    // SAFETY: the engine is alive; the result is one allocation we free once.
    unsafe {
        let mut restart: *mut sharplight_restart_required = ptr::null_mut();
        let mut error = ptr::null_mut();
        check("restart required", sharplight_engine_restart_required(engine, &mut restart, &mut error), error)?;
        let advice = if (*restart).restart_required != 0 {
            format!(
                "restart the process: {} is unusable until then ({})",
                CStr::from_ptr((*restart).device_id).to_string_lossy(),
                CStr::from_ptr((*restart).reason).to_string_lossy()
            )
        } else {
            "load the model again".to_owned()
        };
        sharplight_free(restart.cast());
        failed.map_err(|message| format!("{message}; {advice}"))
    }
}

/// Callbacks must not unwind into the library: every one catches.
unsafe extern "C" fn on_log(_user_data: *mut c_void, level: sharplight_log_level, category: *const c_char, message: *const c_char) {
    let _ = catch_unwind(|| {
        let category = CStr::from_ptr(category).to_string_lossy();
        let message = CStr::from_ptr(message).to_string_lossy();
        eprintln!("[{level}] {category}: {message}");
    });
}

unsafe extern "C" fn on_progress(_user_data: *mut c_void, progress: *const sharplight_progress) {
    let _ = catch_unwind(|| {
        let p = &*progress;
        match p.phase {
            SHARPLIGHT_PHASE_KERNELS if p.completed == p.total => eprintln!("kernels: {} ({} stored already)", p.total, p.cached),
            SHARPLIGHT_PHASE_WEIGHTS if p.completed == p.total => eprintln!("weights: {} MiB", p.total >> 20),
            SHARPLIGHT_PHASE_READY => eprintln!("ready"),
            _ => {}
        }
    });
}

/// Streaming: prints the pieces and cancels the request after 12 of them.
struct Stream {
    pieces: usize,
    cancellation: *mut sharplight_cancellation,
}

unsafe extern "C" fn on_text(user_data: *mut c_void, text: *const c_char) {
    let _ = catch_unwind(AssertUnwindSafe(|| {
        let stream = &mut *user_data.cast::<Stream>();
        print!("{}", CStr::from_ptr(text).to_string_lossy());
        stream.pieces += 1;
        if stream.pieces == 12 {
            // Allowed from a callback; the request ends at the engine's next step.
            sharplight_cancellation_cancel(stream.cancellation, ptr::null_mut());
        }
    }));
}

fn chat_request(messages: &[sharplight_chat_message]) -> sharplight_chat_request {
    // SHARPLIGHT_CHAT_REQUEST_INIT with greedy decoding.
    sharplight_chat_request {
        struct_size: std::mem::size_of::<sharplight_chat_request>() as u32,
        flags: 0,
        messages: messages.as_ptr(),
        message_count: messages.len(),
        json_schema: ptr::null(),
        max_tokens: 0,
        temperature: 0.0,
        top_p: 1.0,
        top_k: 0,
        min_p: 0.0,
        repetition_penalty: 1.0,
        timeout_ms: 0,
        reserved: 0,
        seed: 0,
        cancellation: ptr::null_mut(),
        on_text: None,
        user_data: ptr::null_mut(),
    }
}

fn run(model_path: &str, device: Option<&str>) -> Result<(), String> {
    // SAFETY: plain calls into the library, with pointers that live across each call and results freed once with sharplight_free.
    unsafe {
        if sharplight_abi_version() != SHARPLIGHT_ABI_VERSION {
            return Err(format!("the library has ABI {}, this program was written for {SHARPLIGHT_ABI_VERSION}", sharplight_abi_version()));
        }
        println!("Sharplight {}", CStr::from_ptr(sharplight_version()).to_string_lossy());

        // Everything the engine writes (compiled kernels) goes below this folder.
        let storage = std::env::var_os("SHARPLIGHT_SAMPLE_STORAGE")
            .map(std::path::PathBuf::from)
            .unwrap_or_else(|| std::env::temp_dir().join("sharplight-rust-sample"));
        let storage = CString::new(storage.to_string_lossy().into_owned()).map_err(|e| e.to_string())?;
        let options = sharplight_engine_options {
            struct_size: std::mem::size_of::<sharplight_engine_options>() as u32,
            abi_version: SHARPLIGHT_ABI_VERSION,
            storage_root: storage.as_ptr(),
            providers: ptr::null(),
            provider_count: 0,
            log_callback: Some(on_log),
            log_user_data: ptr::null_mut(),
            log_level: SHARPLIGHT_LOG_INFO,
            reserved: 0,
        };
        let mut error = ptr::null_mut();
        let mut engine = ptr::null_mut();
        check("engine", sharplight_engine_create(&options, &mut engine, &mut error), error)?;

        let path = CString::new(model_path).map_err(|e| e.to_string())?;
        let device = device.map(|d| CString::new(d).unwrap());
        let model_options = sharplight_model_options {
            struct_size: std::mem::size_of::<sharplight_model_options>() as u32,
            context_length: 2048,
            path: path.as_ptr(),
            device: device.as_ref().map_or(ptr::null(), |d| d.as_ptr()),
            kv_type: ptr::null(),
            projector: ptr::null(),
            kv_tokens: 0,
            slots: 2,
            batch_tokens: 0,
            cpu_offload: 0,
            reserved: 0,
        };
        let mut model = ptr::null_mut();
        check("model", sharplight_model_create(engine, &model_options, &mut model, &mut error), error)?;
        let load = sharplight_load_options {
            struct_size: std::mem::size_of::<sharplight_load_options>() as u32,
            reserved: 0,
            progress: Some(on_progress),
            progress_user_data: ptr::null_mut(),
            cancellation: ptr::null_mut(),
        };
        check_device(engine, "load", sharplight_model_load(model, &load, &mut error), error)?;

        // 1. An answer that must match a JSON schema (constrained decoding).
        let (system, user) = (c"You are a geography assistant.", c"What is the capital of France?");
        let (system_role, user_role) = (c"system", c"user");
        let messages = [
            sharplight_chat_message { role: system_role.as_ptr(), content: system.as_ptr() },
            sharplight_chat_message { role: user_role.as_ptr(), content: user.as_ptr() },
        ];
        let schema = c"{\"type\":\"object\",\"properties\":{\"city\":{\"type\":\"string\"},\"country\":{\"type\":\"string\"}},\"required\":[\"city\",\"country\"]}";
        let mut request = chat_request(&messages);
        request.json_schema = schema.as_ptr();
        request.max_tokens = 64;
        let mut result: *mut sharplight_chat_result = ptr::null_mut();
        check_device(engine, "chat", sharplight_model_chat(model, &request, &mut result, &mut error), error)?;
        let text = CStr::from_ptr((*result).text).to_string_lossy().into_owned();
        println!(
            "json: {text}\n  {} prompt tokens, {} generated, prefill {:.0} ms, decode {:.0} ms",
            (*result).prompt_tokens,
            (*result).generated_tokens,
            (*result).prefill_ms,
            (*result).decode_ms
        );
        let finished = (*result).finish_reason;
        sharplight_free(result.cast());
        if finished == 0 && !(text.starts_with('{') && text.contains("\"city\"")) {
            return Err(format!("the answer does not match the schema: {text}"));
        }

        // 2. A streamed answer, cancelled from the text callback.
        let story = c"Tell me a long story about a lighthouse.";
        let messages = [sharplight_chat_message { role: user_role.as_ptr(), content: story.as_ptr() }];
        let mut stream = Stream { pieces: 0, cancellation: ptr::null_mut() };
        check("cancellation", sharplight_cancellation_create(&mut stream.cancellation, &mut error), error)?;
        let mut request = chat_request(&messages);
        request.max_tokens = 256;
        request.cancellation = stream.cancellation;
        request.on_text = Some(on_text);
        request.user_data = (&mut stream as *mut Stream).cast();
        let status = sharplight_model_chat(model, &request, &mut result, &mut error);
        println!();
        if status != SHARPLIGHT_ERROR_CANCELLED {
            // SHARPLIGHT_ERROR_CANCELLED is what we asked for; anything else is a failure (or the model stopped before 12 pieces).
            check_device(engine, "streamed chat", status, error)?;
            sharplight_free(result.cast());
            if stream.pieces >= 12 {
                return Err("the cancelled request was not cancelled".into());
            }
        } else {
            sharplight_free(error.cast());
            println!("cancelled after {} pieces", stream.pieces);
        }
        check("cancellation", sharplight_cancellation_destroy(stream.cancellation, &mut error), error)?;

        check("unload", sharplight_model_unload(model, 0, &mut error), error)?;
        check("model", sharplight_model_destroy(model, &mut error), error)?;
        check("engine", sharplight_engine_destroy(engine, &mut error), error)?;
    }
    Ok(())
}

fn main() -> ExitCode {
    let args: Vec<String> = std::env::args().collect();
    if args.len() < 2 || args.len() > 3 {
        eprintln!("usage: {} MODEL.gguf [DEVICE]", args[0]);
        return ExitCode::from(2);
    }
    match run(&args[1], args.get(2).map(String::as_str)) {
        Ok(()) => ExitCode::SUCCESS,
        Err(message) => {
            eprintln!("error: {message}");
            ExitCode::FAILURE
        }
    }
}
