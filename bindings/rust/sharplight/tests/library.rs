//! Tests against the real library. Without one (SHARPLIGHT_LIBRARY: a C API package's lib/ folder or the file) every test skips;
//! models (each test skips without its file):
//!
//!   SHARPLIGHT_TEST_CHAT_MODEL        a small GGUF chat model (default ~/models/gguf/SmolLM2-135M/SmolLM2-135M.Q8_0.gguf; CI:
//!                                     SmolLM2-135M-Instruct Q8_0); also used as a decoder embedder and reranker
//!   SHARPLIGHT_TEST_SPEECH_MODEL      a speech recognition GGUF (default ~/models/whisper-gguf/handy-computer/whisper-tiny-Q8_0.gguf)
//!   SHARPLIGHT_TEST_SPEECH_WAV        a recording of it (default ~/models/audio/jfk.wav; "country" must be in its transcript)
//!   SHARPLIGHT_TEST_TTS_MODEL         a speech synthesis GGUF, its projector in SHARPLIGHT_TEST_TTS_PROJECTOR (default pocket-tts english f32)
//!   SHARPLIGHT_TEST_CLASSIFIER_MODEL  a text classification .slm (no default: skips without it)
//!   SHARPLIGHT_TEST_DEVICE            the device of every model (default cpu)
use std::path::PathBuf;

mod common;
use common::{device, engine, home, model_path, storage};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex, OnceLock};
use std::thread;

use sharplight::{
    ChatRequest, ClassificationOptions, EmbeddingOptions, Engine, EngineOptions, FinishReason, LoadOptions, Message, Model, ModelOptions,
    ModelState, Output, Phase, RerankOptions, SpeechOptions, Status, Tool, TranscriptionOptions,
};

fn chat_model_path() -> Option<PathBuf> {
    model_path("SHARPLIGHT_TEST_CHAT_MODEL", Some(home().join("models/gguf/SmolLM2-135M/SmolLM2-135M.Q8_0.gguf")))
}

fn chat_options(path: PathBuf) -> ModelOptions {
    ModelOptions::new(path).device(device()).context_length(512).slots(2)
}

/// The shared loaded chat model.
fn chat_model() -> Option<Model> {
    static MODEL: OnceLock<Option<Model>> = OnceLock::new();
    MODEL
        .get_or_init(|| {
            let engine = engine()?;
            let path = chat_model_path()?;
            Some(engine.load_model(&chat_options(path)).expect("load the chat model"))
        })
        .clone()
}

#[test]
fn versions() {
    let _ = need!(engine());
    assert_eq!(sharplight::abi_version().unwrap(), sharplight::sys::SHARPLIGHT_ABI_VERSION);
    assert!(!sharplight::version().unwrap().is_empty());
}

#[test]
fn devices_list_the_cpu() {
    let engine = need!(engine());
    let devices = engine.devices().unwrap();
    assert!(devices.iter().any(|d| d.provider == "cpu"), "{devices:?}");
    // #2395: capabilities by name.
    let cpu = devices.iter().find(|d| d.provider == "cpu").unwrap();
    assert!(cpu.capabilities.get("threads").and_then(|t| t.parse::<u32>().ok()).unwrap_or(0) > 0, "{cpu:?}");
    let cpu = engine.select_device("cpu").unwrap();
    assert_eq!(cpu.kind, sharplight::DeviceKind::Cpu);
    assert!(cpu.id.starts_with("cpu"));
}

#[test]
fn unknown_device_is_an_invalid_argument() {
    let engine = need!(engine());
    let error = engine.select_device("nonexistent:7").unwrap_err();
    assert_eq!(error.status(), Status::InvalidArgument, "{error}");
    assert!(!error.message().is_empty());
}

#[test]
fn unknown_provider_is_refused() {
    let _ = need!(engine());
    let error = Engine::with_options(EngineOptions::new().storage_root(storage()).providers(["nonexistent"])).unwrap_err();
    assert_eq!(error.status(), Status::InvalidArgument, "{error}");
}

#[test]
fn missing_model_is_a_file_error() {
    let engine = need!(engine());
    let error = engine.load_model(&ModelOptions::new(storage().join("missing.gguf")).device("cpu")).unwrap_err();
    assert_eq!(error.status(), Status::File, "{error}");
    assert!(error.message().contains("missing.gguf"), "{error}");
}

#[test]
fn restart_not_required() {
    let engine = need!(engine());
    assert_eq!(engine.restart_required().unwrap(), None);
}

#[test]
fn a_string_with_nul_is_an_invalid_argument() {
    let engine = need!(engine());
    let error = engine.select_device("cpu\0x").unwrap_err();
    assert_eq!(error.status(), Status::InvalidArgument);
}

#[test]
fn log_callback_receives_messages() {
    let _ = need!(engine());
    let lines = Arc::new(Mutex::new(Vec::new()));
    let sink = lines.clone();
    let engine = Engine::with_options(
        EngineOptions::new()
            .storage_root(storage())
            .log_level(sharplight::LogLevel::Debug)
            .on_log(move |level, category, message| sink.lock().unwrap().push(format!("{level:?} {category}: {message}"))),
    )
    .unwrap();
    engine.devices().unwrap();
    let _ = engine.select_device("cpu").unwrap();
    drop(engine);
    // The engine logs at least its library folder at debug level (docs/c-api.md, "Build and files").
    assert!(!lines.lock().unwrap().is_empty());
}

#[test]
fn plan_fit() {
    let engine = need!(engine());
    let path = need!(chat_model_path());
    let fit = engine.plan_fit(&chat_options(path)).unwrap();
    assert!(fit.required_bytes > 0 && fit.weight_bytes > 0);
    assert!(fit.device_id.starts_with("cpu"));
}

#[test]
fn load_reports_progress_and_statistics() {
    let engine = need!(engine());
    let path = need!(chat_model_path());
    let model = engine.create_model(&chat_options(path)).unwrap();
    assert_eq!(model.info().unwrap().state, ModelState::Unloaded);
    let mut phases = Vec::new();
    let mut progress = |p: &sharplight::Progress| phases.push(p.phase);
    model.load_with(LoadOptions { progress: Some(&mut progress), cancellation: None }).unwrap();
    assert_eq!(phases.last(), Some(&Phase::Ready));
    let info = model.info().unwrap();
    assert_eq!(info.state, ModelState::Loaded);
    assert!(info.device_id.unwrap().starts_with("cpu"));
    assert!(model.load_statistics().unwrap().device_count >= 1);
    assert_eq!(model.task_info().unwrap().task, "chat");
    model.unload(0).unwrap();
    assert_eq!(model.info().unwrap().state, ModelState::Unloaded);
}

#[test]
fn a_panic_in_progress_continues_after_the_load() {
    let engine = need!(engine());
    let path = need!(chat_model_path());
    let model = engine.create_model(&chat_options(path)).unwrap();
    let mut progress = |_: &sharplight::Progress| panic!("from progress");
    let caught = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
        let _ = model.load_with(LoadOptions { progress: Some(&mut progress), cancellation: None });
    }));
    assert!(caught.is_err());
}

#[test]
fn cancelled_load() {
    let engine = need!(engine());
    let path = need!(chat_model_path());
    let model = engine.create_model(&chat_options(path)).unwrap();
    let cancellation = sharplight::Cancellation::new().unwrap();
    cancellation.cancel();
    let error = model.load_with(LoadOptions { progress: None, cancellation: Some(&cancellation) }).unwrap_err();
    assert!(error.is_cancelled(), "{error}");
}

#[test]
fn chat() {
    let model = need!(chat_model());
    let result = model
        .chat(
            &ChatRequest::new([Message::system("You are terse."), Message::user("What is the capital of France?")])
                .max_tokens(16)
                .temperature(0.0),
        )
        .unwrap();
    assert!(!result.text.is_empty());
    assert!(result.prompt_tokens > 0 && result.generated_tokens > 0 && result.generated_tokens <= 16);
    assert!(matches!(result.finish_reason, FinishReason::Stop | FinishReason::Length));
    assert!(result.total_ms > 0.0);
}

#[test]
fn on_text_pieces_make_the_text() {
    let model = need!(chat_model());
    let mut pieces = String::new();
    let result = model.chat_with(&ChatRequest::user("Count to five.").max_tokens(16).temperature(0.0), |p| pieces.push_str(p)).unwrap();
    assert_eq!(pieces, result.text);
}

#[test]
fn stream() {
    let model = need!(chat_model());
    let mut stream = model.stream(ChatRequest::user("Tell me a story.").max_tokens(16).temperature(0.0)).unwrap();
    let text: String = stream.by_ref().map(|p| p.unwrap()).collect();
    assert_eq!(stream.result().unwrap().text, text);
    let finished = model.stream("Hello").unwrap().finish().unwrap();
    assert!(finished.generated_tokens > 0);
}

#[test]
fn dropping_a_stream_cancels_it() {
    let model = need!(chat_model());
    let mut stream = model.stream(ChatRequest::user("Write a long story.").max_tokens(400).temperature(0.0)).unwrap();
    let first = stream.next().unwrap().unwrap();
    assert!(!first.is_empty());
    drop(stream);
    // The model serves the next request (the slot was freed).
    assert!(model.chat(&ChatRequest::user("Hi").max_tokens(4)).is_ok());
}

#[test]
fn a_panic_in_on_text_is_resumed() {
    let model = need!(chat_model());
    let caught = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
        let _ = model.chat_with(&ChatRequest::user("Hi").max_tokens(8), |_| panic!("from on_text"));
    }));
    assert!(caught.is_err());
    assert!(model.chat(&ChatRequest::user("Hi").max_tokens(4)).is_ok());
}

#[test]
fn cancellation_from_the_callback() {
    let model = need!(chat_model());
    let cancellation = sharplight::Cancellation::new().unwrap();
    let request = ChatRequest::user("Write a long story.").max_tokens(400).cancellation(&cancellation);
    let error = model.chat_with(&request, |_| cancellation.cancel()).unwrap_err();
    assert!(error.is_cancelled(), "{error}");
}

#[test]
fn json_schema() {
    let model = need!(chat_model());
    let schema =
        r#"{"type":"object","properties":{"city":{"type":"string"},"population":{"type":"integer"}},"required":["city","population"]}"#;
    let result = model.chat(&ChatRequest::user("Name a city.").json_schema(schema).max_tokens(64).temperature(0.0)).unwrap();
    assert!(result.text.trim_start().starts_with('{'), "{}", result.text);
    if result.finish_reason == FinishReason::Stop {
        assert!(result.text.contains("\"city\"") && result.text.contains("\"population\""), "{}", result.text);
    }
}

#[test]
fn stop_strings_and_seed() {
    let model = need!(chat_model());
    let request = ChatRequest::user("Say something.").max_tokens(16).seed(7).temperature(0.8);
    assert_eq!(model.chat(&request).unwrap().text, model.chat(&request).unwrap().text);
    let stopped = model.chat(&ChatRequest::user("List: a, b, c, d").max_tokens(32).temperature(0.0).stop(",")).unwrap();
    assert!(!stopped.text.contains(','), "{}", stopped.text);
}

#[test]
fn tools_are_accepted() {
    let model = need!(chat_model());
    let tool =
        Tool::new("weather", "The weather in a city", r#"{"type":"object","properties":{"city":{"type":"string"}},"required":["city"]}"#);
    let result = model
        .chat(
            &ChatRequest::user("What's the weather in Paris?")
                .tool(tool)
                .tool_choice(sharplight::ToolChoice::Required)
                .max_tokens(48)
                .temperature(0.0),
        )
        .unwrap();
    if result.finish_reason == FinishReason::ToolCalls {
        assert_eq!(result.tool_calls[0].name, "weather");
        assert!(result.tool_calls[0].arguments.starts_with('{'));
    }
}

#[test]
fn concurrent_requests() {
    let model = need!(chat_model());
    let handles: Vec<_> = (0..4)
        .map(|i| {
            let model = model.clone();
            thread::spawn(move || model.chat(&ChatRequest::user(format!("Number {i}:")).max_tokens(8).temperature(0.0)).map(|r| r.text))
        })
        .collect();
    for h in handles {
        h.join().unwrap().unwrap();
    }
}

#[test]
fn request_on_an_unloaded_model_is_an_invalid_state() {
    let engine = need!(engine());
    let path = need!(chat_model_path());
    let model = engine.create_model(&chat_options(path)).unwrap();
    assert_eq!(model.chat(&ChatRequest::user("Hi")).unwrap_err().status(), Status::InvalidState);
}

#[test]
fn warm_up() {
    let model = need!(chat_model());
    let system = Message::system("You answer questions about geography. ".repeat(8));
    let warm = model.warm_up(&ChatRequest::new([system.clone()])).unwrap();
    assert!(warm.text.is_empty() && warm.prompt_tokens > 0);
    // The open engine's sequential sessions may or may not reuse the prefix (the cross-request prefix cache is Sharplight Server's).
    let result = model.chat(&ChatRequest::new([system, Message::user("Where is Lyon?")]).max_tokens(4).temperature(0.0)).unwrap();
    assert!(!result.text.is_empty());
}

#[test]
fn embed() {
    let engine = need!(engine());
    let path = need!(chat_model_path());
    let model = engine.load_model(&ModelOptions::new(path).task("text-embedding").device(device())).unwrap();
    let result = model
        .embed(&["The cat sat on the mat.", "A cat was sitting on a mat.", "Stock markets fell sharply."], &EmbeddingOptions::default())
        .unwrap();
    assert_eq!(result.len(), 3);
    assert_eq!(result.dimensions as i32, model.task_info().unwrap().dimensions);
    assert!(result.token_counts.iter().all(|&c| c > 0));
    let cosine = |a: &[f32], b: &[f32]| {
        let dot: f32 = a.iter().zip(b).map(|(x, y)| x * y).sum();
        dot / (a.iter().map(|x| x * x).sum::<f32>().sqrt() * b.iter().map(|x| x * x).sum::<f32>().sqrt())
    };
    let e: Vec<&[f32]> = result.iter().collect();
    assert!(cosine(e[0], e[1]) > cosine(e[0], e[2]));
    assert_eq!(model.chat(&ChatRequest::user("Hi")).unwrap_err().status(), Status::ModelUnsupported);

    // Output buffers: the values go into the caller's Vec, slice or closure buffers (#2105).
    let texts = ["The cat sat on the mat.", "A cat was sitting on a mat.", "Stock markets fell sharply."];
    let mut values = vec![1.0f32; 3];
    let mut out = Output::vec(&mut values);
    let placed = model.embed_into(&texts, &EmbeddingOptions::default(), &mut out).unwrap();
    assert_eq!(out.placed(), [result.values.len()]);
    drop(out);
    assert!(placed.values.is_empty() && placed.len() == 3 && placed.token_counts == result.token_counts);
    assert_eq!(values, result.values);
    let mut buffer = vec![0f32; result.values.len() + 7];
    model.embed_into(&texts, &EmbeddingOptions::default(), &mut Output::slice(&mut buffer)).unwrap();
    assert_eq!(&buffer[..result.values.len()], &result.values[..]);
    assert!(buffer[result.values.len()..].iter().all(|&v| v == 0.0));
    let mut small = vec![0f32; 4];
    let error = model.embed_into(&texts, &EmbeddingOptions::default(), &mut Output::slice(&mut small)).unwrap_err();
    assert_eq!(error.status(), Status::InvalidArgument, "{error}");
    let mut sizes = Vec::new();
    {
        let mut out = Output::with(|n| {
            sizes.push(n);
            None
        });
        let error = model.embed_into(&texts, &EmbeddingOptions::default(), &mut out).unwrap_err();
        assert_eq!(error.status(), Status::OutOfMemory, "{error}");
    }
    assert_eq!(sizes, [result.values.len()]);
    let mut storage = [vec![0f32; result.values.len()]];
    {
        let mut pool = storage.iter_mut();
        let mut out = Output::with(move |n| pool.next().map(|b| &mut b[..n]));
        model.embed_into(&texts, &EmbeddingOptions::default(), &mut out).unwrap();
    }
    assert_eq!(storage[0], result.values);
    let panicked = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
        let mut out = Output::with(|_| panic!("from the allocator"));
        let _ = model.embed_into(&texts, &EmbeddingOptions::default(), &mut out);
    }));
    assert_eq!(*panicked.unwrap_err().downcast::<&str>().unwrap(), "from the allocator");
}

#[test]
fn rerank() {
    let engine = need!(engine());
    let path = need!(chat_model_path());
    let model = engine.load_model(&ModelOptions::new(path).task("text-reranking").device(device())).unwrap();
    let result = model.rerank("cats", &["The cat sat on the mat.", "Stock markets fell."], &RerankOptions::default()).unwrap();
    assert_eq!(result.scores.len(), 2);
    assert!(result.scores.iter().all(|s| (0.0..=1.0).contains(s)));
    assert_eq!(result.ranking().len(), 2);
}

#[test]
fn classify_text() {
    let engine = need!(engine());
    let path = need!(model_path("SHARPLIGHT_TEST_CLASSIFIER_MODEL", None));
    let model = engine.load_model(&ModelOptions::new(path).task("text-classification").device(device())).unwrap();
    let labels = model.task_info().unwrap().labels;
    let result =
        model.classify_text(&["I love it.", "I hate it."], None, &ClassificationOptions { top_k: 1, ..Default::default() }).unwrap();
    assert_eq!(result.len(), 2);
    assert!(labels.contains(&result[0].labels[0].label));
}

fn recognizer() -> Option<Model> {
    static MODEL: OnceLock<Option<Model>> = OnceLock::new();
    MODEL
        .get_or_init(|| {
            let engine = engine()?;
            let path =
                model_path("SHARPLIGHT_TEST_SPEECH_MODEL", Some(home().join("models/whisper-gguf/handy-computer/whisper-tiny-Q8_0.gguf")))?;
            Some(engine.load_model(&ModelOptions::new(path).task("speech-recognition").device(device())).expect("load the recognizer"))
        })
        .clone()
}

#[test]
fn transcribe() {
    let model = need!(recognizer());
    let wav = need!(model_path("SHARPLIGHT_TEST_SPEECH_WAV", Some(home().join("models/audio/jfk.wav"))));
    let audio = sharplight::read_wav(wav).unwrap();
    let options = TranscriptionOptions { language: Some("en".into()), ..Default::default() };
    let result = model.transcribe(&audio.samples, audio.sample_rate, audio.channels, &options).unwrap();
    assert!(result.text.to_lowercase().contains("country"), "{}", result.text);
    assert!(!result.segments.is_empty() && result.duration_ms > 1000.0);
    assert_eq!(model.task_info().unwrap().sample_rate, 16000);
}

#[test]
fn synthesize_speech() {
    let engine = need!(engine());
    let path = need!(model_path("SHARPLIGHT_TEST_TTS_MODEL", Some(home().join("models/tts/pocket-tts-gguf/pocket-tts-english-f32.gguf"))));
    let projector = need!(model_path("SHARPLIGHT_TEST_TTS_PROJECTOR", path.parent().map(|p| p.join("mmproj-pocket-tts-english-f32.gguf"))));
    let model = engine.load_model(&ModelOptions::new(path).projector(projector).task("speech-synthesis").device(device())).unwrap();
    let streamed = AtomicBool::new(false);
    let mut frames = 0usize;
    let speech = model
        .synthesize_speech_with("Hello there.", &SpeechOptions { seed: Some(1), ..Default::default() }, |chunk| {
            streamed.store(true, Ordering::Relaxed);
            frames += chunk.frames();
        })
        .unwrap();
    assert!(streamed.load(Ordering::Relaxed));
    assert_eq!(frames, speech.audio.frames());
    assert!(speech.audio.sample_rate > 0 && speech.audio.frames() > 1000);

    // Into the caller's buffer (#2105): the same samples, none in the result.
    let mut samples = Vec::new();
    let placed = model
        .synthesize_speech_into("Hello there.", &SpeechOptions { seed: Some(1), ..Default::default() }, &mut Output::vec(&mut samples))
        .unwrap();
    assert!(placed.audio.samples.is_empty() && placed.audio.sample_rate == speech.audio.sample_rate);
    assert_eq!(samples.len(), speech.audio.samples.len());
}
