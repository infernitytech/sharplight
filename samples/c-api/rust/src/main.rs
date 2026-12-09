//! Sharplight's C API from Rust: load a GGUF chat model, ask for a JSON answer that matches a schema, stream an answer and cancel it,
//! unload. With `--speech`, also transcribe a WAV recording with a speech recognition GGUF, whole and pushed live. With `--embed`, embed
//! texts with an embedding model straight into Rust-owned memory (an output allocator, docs/c-api.md "Output buffers").
//! Usage: `sharplight-chat MODEL.gguf [DEVICE] [--speech SPEECH.gguf RECORDING.wav] [--embed EMBEDDING.gguf]` (DEVICE: auto, cpu, gpu, metal, vulkan, an id
//! such as vulkan:0). Build: `SHARPLIGHT_LIB_DIR=<package>/lib cargo run --release -- model.gguf` (README.md).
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
        check("restart required", sharplight_engine_get_restart_required(engine, &mut restart, &mut error), error)?;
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
        message_size: std::mem::size_of::<sharplight_chat_message>() as u32,
        tools: ptr::null(),
        tool_count: 0,
        tool_choice: 0,
        stop_count: 0,
        tool_choice_function: ptr::null(),
        stop: ptr::null(),
        presence_penalty: 0.0,
        frequency_penalty: 0.0,
        logit_bias: ptr::null(),
        logit_bias_count: 0,
        on_audio: None,
        voice: std::ptr::null(),
        seed: 0,
        cancellation: ptr::null_mut(),
        on_text: None,
        user_data: ptr::null_mut(),
    }
}

fn run(model_path: &str, device: Option<&str>, speech: Option<(&str, &str)>, embed: Option<&str>) -> Result<(), String> {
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
            vulkan_library: ptr::null(),
            vulkan_devices: ptr::null(),
            vulkan_device_count: 0,
            device_memory_limit: 0,
            max_allocation: 0,
            feature_toggles: ptr::null(),
            feature_toggle_count: 0,
            log_level: SHARPLIGHT_LOG_INFO,
            reserved: 0,
        };
        let mut error = ptr::null_mut();
        let mut engine = ptr::null_mut();
        check("engine", sharplight_engine_create(&options, &mut engine, &mut error), error)?;

        let path = CString::new(model_path).map_err(|e| e.to_string())?;
        let device = device.map(|d| CString::new(d).map_err(|e| e.to_string())).transpose()?;
        let model_options = sharplight_model_options {
            struct_size: std::mem::size_of::<sharplight_model_options>() as u32,
            flags: 0,
            context_length: 2048,
            path: path.as_ptr(),
            device: device.as_ref().map_or(ptr::null(), |d| d.as_ptr()),
            kv_type: ptr::null(),
            projector: ptr::null(),
            kv_tokens: 0,
            slots: 2,
            batch_tokens: 0,
            image_tokens: 0,
            default_image_tokens: 0,
            reserved: 0,
            task: ptr::null(),
        };
        let mut model = ptr::null_mut();
        check("model", sharplight_model_create(engine, &model_options, &mut model, &mut error), error)?;
        let load = sharplight_load_options {
            struct_size: std::mem::size_of::<sharplight_load_options>() as u32,
            flags: 0,
            progress: Some(on_progress),
            progress_user_data: ptr::null_mut(),
            cancellation: ptr::null_mut(),
        };
        check_device(engine, "load", sharplight_model_load(model, &load, &mut error), error)?;

        // 1. An answer that must match a JSON schema (constrained decoding).
        let (system, user) = (c"You are a geography assistant.", c"What is the capital of France?");
        let (system_role, user_role) = (c"system", c"user");
        let messages = [
            sharplight_chat_message::text(system_role.as_ptr(), system.as_ptr()),
            sharplight_chat_message::text(user_role.as_ptr(), user.as_ptr()),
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
        let messages = [sharplight_chat_message::text(user_role.as_ptr(), story.as_ptr())];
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

        // 3. Speech: a whole recording, then the same recording pushed live.
        if let Some((speech_path, wav_path)) = speech {
            transcribe(engine, speech_path, wav_path, device.as_deref())?;
        }

        // 4. Embeddings into memory the host owns.
        if let Some(embed_path) = embed {
            embed_texts(engine, embed_path, device.as_deref())?;
        }
        check("engine", sharplight_engine_destroy(engine, &mut error), error)?;
    }
    Ok(())
}

/// A WAV file as interleaved float samples: 16-bit PCM or 32-bit float.
struct Wav {
    samples: Vec<f32>,
    sample_rate: u32,
    channels: u32,
}

fn read_wav(path: &str) -> Result<Wav, String> {
    let bytes = std::fs::read(path).map_err(|e| format!("{path}: {e}"))?;
    if bytes.len() < 12 || &bytes[0..4] != b"RIFF" || &bytes[8..12] != b"WAVE" {
        return Err(format!("{path} is not a WAV file"));
    }
    let u16_at = |at: usize| u16::from_le_bytes([bytes[at], bytes[at + 1]]);
    let u32_at = |at: usize| u32::from_le_bytes([bytes[at], bytes[at + 1], bytes[at + 2], bytes[at + 3]]);
    let (mut format, mut channels, mut sample_rate, mut bits) = (0u16, 0u32, 0u32, 0u16);
    let mut at = 12;
    while at + 8 <= bytes.len() {
        let (id, size) = (&bytes[at..at + 4], u32_at(at + 4) as usize);
        let body = at + 8;
        let end = body.saturating_add(size).min(bytes.len());
        if id == b"fmt " && end - body >= 16 {
            format = u16_at(body);
            channels = u16_at(body + 2) as u32;
            sample_rate = u32_at(body + 4);
            bits = u16_at(body + 14);
            if format == 0xFFFE && end - body >= 26 {
                format = u16_at(body + 24); // WAVE_FORMAT_EXTENSIBLE: the subformat's first two bytes
            }
        } else if id == b"data" {
            let data = &bytes[body..end];
            let samples: Vec<f32> = match (format, bits) {
                (1, 16) => data.chunks_exact(2).map(|b| i16::from_le_bytes([b[0], b[1]]) as f32 / 32768.0).collect(),
                (3, 32) => data.chunks_exact(4).map(|b| f32::from_le_bytes([b[0], b[1], b[2], b[3]])).collect(),
                _ => return Err(format!("{path}: format {format} with {bits} bits is not supported (16-bit PCM or 32-bit float)")),
            };
            if channels == 0 || sample_rate == 0 {
                return Err(format!("{path}: no fmt chunk before the data"));
            }
            return Ok(Wav { samples, sample_rate, channels });
        }
        at = body + size + (size & 1);
    }
    Err(format!("{path} has no data chunk"))
}

/// The live transcript: final texts as they come.
#[derive(Default)]
struct Transcript {
    finals: String,
    updates: usize,
}

unsafe extern "C" fn on_transcript(user_data: *mut c_void, update: *const sharplight_transcript_update) {
    let _ = catch_unwind(AssertUnwindSafe(|| {
        let transcript = &mut *user_data.cast::<Transcript>();
        let update = &*update;
        transcript.updates += 1;
        if update.kind == SHARPLIGHT_TRANSCRIPT_FINAL {
            let text = CStr::from_ptr(update.text).to_string_lossy();
            println!("  final [{:.0}-{:.0} ms]: {text}", update.start_ms, update.end_ms);
            transcript.finals.push_str(&text);
        }
    }));
}

/// Loads a speech recognition model, transcribes the recording whole, then pushes it live in pieces of 100 ms (as fast as it can).
unsafe fn transcribe(engine: *mut sharplight_engine, model_path: &str, wav_path: &str, device: Option<&CStr>) -> Result<(), String> {
    let wav = read_wav(wav_path)?;
    let frames = wav.samples.len() / wav.channels as usize;
    println!("speech: {wav_path}, {:.1} s at {} Hz, {} channel(s)", frames as f64 / wav.sample_rate as f64, wav.sample_rate, wav.channels);
    let path = CString::new(model_path).map_err(|e| e.to_string())?;
    let options = sharplight_model_options {
        struct_size: std::mem::size_of::<sharplight_model_options>() as u32,
        flags: 0,
        context_length: 0,
        path: path.as_ptr(),
        device: device.map_or(ptr::null(), CStr::as_ptr),
        kv_type: ptr::null(),
        projector: ptr::null(),
        kv_tokens: 0,
        slots: 0,
        batch_tokens: 0,
        image_tokens: 0,
        default_image_tokens: 0,
        reserved: 0,
        task: c"speech-recognition".as_ptr(),
    };
    let mut error = ptr::null_mut();
    let mut model = ptr::null_mut();
    check("speech model", sharplight_model_create(engine, &options, &mut model, &mut error), error)?;
    check_device(engine, "speech load", sharplight_model_load(model, ptr::null(), &mut error), error)?;

    // The whole recording at once; NULL options = language detected, no prompt, not cancellable.
    let mut result: *mut sharplight_transcription_result = ptr::null_mut();
    let status = sharplight_model_transcribe(model, wav.samples.as_ptr(), frames, wav.sample_rate, wav.channels, ptr::null(), &mut result, &mut error);
    check_device(engine, "transcribe", status, error)?;
    let whole = CStr::from_ptr((*result).text).to_string_lossy().into_owned();
    println!("transcription ({:.0} ms, {} segment(s)): {whole}", (*result).total_ms, (*result).segment_count);
    for i in 0..(*result).segment_count {
        let segment = &*sharplight_transcription_segment_at(result, i);
        println!("  [{:.0}-{:.0} ms]: {}", segment.start_ms, segment.end_ms, CStr::from_ptr(segment.text).to_string_lossy());
    }
    sharplight_free(result.cast());

    // Live: final texts only, delivered on an engine thread while we push.
    let mut transcript = Transcript::default();
    let live_options = sharplight_live_transcription_options {
        struct_size: std::mem::size_of::<sharplight_live_transcription_options>() as u32,
        flags: SHARPLIGHT_LIVE_NO_PARTIALS,
        language: ptr::null(),
        prompt: ptr::null(),
        update_interval_ms: 0,
        max_pending_audio_ms: 0,
        agreement_passes: 0,
        reserved: 0,
        cancellation: ptr::null_mut(),
        on_update: Some(on_transcript),
        user_data: (&mut transcript as *mut Transcript).cast(),
    };
    let mut live = ptr::null_mut();
    check("live start", sharplight_live_transcription_start(model, &live_options, &mut live, &mut error), error)?;
    let piece = (wav.sample_rate / 10) as usize * wav.channels as usize;
    let mut pushed = Ok(());
    for chunk in wav.samples.chunks(piece) {
        let status = sharplight_live_transcription_push(live, chunk.as_ptr(), chunk.len() / wav.channels as usize, wav.sample_rate, wav.channels, &mut error);
        pushed = check("live push", status, error);
        if pushed.is_err() {
            break;
        }
    }
    // Always finish a started transcription: it releases the handle (and reports a failure the pushes saw).
    let finished = check("live finish", sharplight_live_transcription_finish(live, &mut error), error);
    pushed.and(finished)?;
    println!("live transcript ({} updates): {}", transcript.updates, transcript.finals);
    if transcript.finals.trim().is_empty() {
        return Err("the live transcription gave no text".into());
    }

    check("speech unload", sharplight_model_unload(model, 0, &mut error), error)?;
    check("speech model", sharplight_model_destroy(model, &mut error), error)
}

/// Output buffers: every array the library asks for is a `Vec<u64>` of this arena (8-byte aligned, enough for any `alignment` it
/// passes), so the result's large arrays live in Rust memory and outlive `sharplight_free` of the result.
struct Arena {
    buffers: Vec<Vec<u64>>,
}

unsafe extern "C" fn arena_allocate(user_data: *mut c_void, size: usize, alignment: usize) -> *mut c_void {
    // Never unwind into the library: a panic becomes NULL (the call fails with SHARPLIGHT_ERROR_OUT_OF_MEMORY).
    catch_unwind(AssertUnwindSafe(|| {
        if alignment > 8 {
            return ptr::null_mut();
        }
        let arena = &mut *user_data.cast::<Arena>();
        let mut buffer = vec![0u64; size.div_ceil(8)];
        let pointer = buffer.as_mut_ptr().cast::<c_void>();
        arena.buffers.push(buffer); // moving the Vec keeps its heap memory where it is
        pointer
    }))
    .unwrap_or(ptr::null_mut())
}

/// Loads a text embedding model and embeds three texts; the vectors land in the arena, not in the library's allocation.
unsafe fn embed_texts(engine: *mut sharplight_engine, model_path: &str, device: Option<&CStr>) -> Result<(), String> {
    let path = CString::new(model_path).map_err(|e| e.to_string())?;
    let options = sharplight_model_options {
        struct_size: std::mem::size_of::<sharplight_model_options>() as u32,
        flags: 0,
        context_length: 0,
        path: path.as_ptr(),
        device: device.map_or(ptr::null(), CStr::as_ptr),
        kv_type: ptr::null(),
        projector: ptr::null(),
        kv_tokens: 0,
        slots: 0,
        batch_tokens: 0,
        image_tokens: 0,
        default_image_tokens: 0,
        reserved: 0,
        task: c"text-embedding".as_ptr(),
    };
    let mut error = ptr::null_mut();
    let mut model = ptr::null_mut();
    check("embedding model", sharplight_model_create(engine, &options, &mut model, &mut error), error)?;
    check_device(engine, "embedding load", sharplight_model_load(model, ptr::null(), &mut error), error)?;

    let mut arena = Arena { buffers: Vec::new() };
    let allocator = sharplight_output_allocator {
        struct_size: std::mem::size_of::<sharplight_output_allocator>() as u32,
        reserved: 0,
        allocate: Some(arena_allocate),
        user_data: (&mut arena as *mut Arena).cast(),
    };
    let embed_options = sharplight_embedding_options {
        struct_size: std::mem::size_of::<sharplight_embedding_options>() as u32,
        flags: 0,
        prompt: ptr::null(),
        cancellation: ptr::null_mut(),
        dimensions: 0,
        reserved: 0,
        output: &allocator,
    };
    let texts = [c"The cat sat on the mat.".as_ptr(), c"A cat was sitting on a rug.".as_ptr(), c"Stock markets fell on Monday.".as_ptr()];
    let mut result: *mut sharplight_embedding_result = ptr::null_mut();
    check("embed", sharplight_model_embed(model, texts.as_ptr(), texts.len(), &embed_options, &mut result, &mut error), error)?;
    let (count, dimensions) = ((*result).count, (*result).dimensions as usize);
    sharplight_free(result.cast()); // the struct and token counts; the vectors are the arena's
    let values: &[f32] = std::slice::from_raw_parts(arena.buffers[0].as_ptr().cast(), count * dimensions);
    let cosine = |a: usize, b: usize| {
        let (x, y) = (&values[a * dimensions..(a + 1) * dimensions], &values[b * dimensions..(b + 1) * dimensions]);
        let dot: f32 = x.iter().zip(y).map(|(p, q)| p * q).sum();
        dot / (x.iter().map(|p| p * p).sum::<f32>().sqrt() * y.iter().map(|q| q * q).sum::<f32>().sqrt())
    };
    println!("embeddings in Rust memory: {count} x {dimensions}, cos(cat, cat) {:.3}, cos(cat, stocks) {:.3}", cosine(0, 1), cosine(0, 2));
    if arena.buffers.len() != 1 || cosine(0, 1) <= cosine(0, 2) {
        return Err("the embeddings did not land in the arena or do not rank the texts".to_owned());
    }
    check("embedding unload", sharplight_model_unload(model, 0, &mut error), error)?;
    check("embedding model", sharplight_model_destroy(model, &mut error), error)
}

fn main() -> ExitCode {
    let mut args: Vec<String> = std::env::args().collect();
    let mut embed = None;
    if let Some(at) = args.iter().position(|a| a == "--embed") {
        if args.len() < at + 2 {
            eprintln!("--embed needs EMBEDDING.gguf");
            return ExitCode::from(2);
        }
        embed = args.drain(at..at + 2).nth(1);
    }
    let mut speech = None;
    if let Some(at) = args.iter().position(|a| a == "--speech") {
        if args.len() < at + 3 {
            eprintln!("--speech needs SPEECH.gguf RECORDING.wav");
            return ExitCode::from(2);
        }
        let taken: Vec<String> = args.drain(at..at + 3).skip(1).collect();
        speech = Some((taken[0].clone(), taken[1].clone()));
    }
    if args.len() < 2 || args.len() > 3 {
        eprintln!("usage: {} MODEL.gguf [DEVICE] [--speech SPEECH.gguf RECORDING.wav] [--embed EMBEDDING.gguf]", args[0]);
        return ExitCode::from(2);
    }
    let speech = speech.as_ref().map(|(m, w)| (m.as_str(), w.as_str()));
    match run(&args[1], args.get(2).map(String::as_str), speech, embed.as_deref()) {
        Ok(()) => ExitCode::SUCCESS,
        Err(message) => {
            eprintln!("error: {message}");
            ExitCode::FAILURE
        }
    }
}
