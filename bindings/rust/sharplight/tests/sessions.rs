//! Live transcription, speech conversations and video chat parts against the real library (skipped without it). Models, each test
//! skipping without its file (the Python tests' variables and defaults, bindings/python/tests/conftest.py):
//!
//!   SHARPLIGHT_TEST_SPEECH_MODEL      a speech recognition GGUF (default ~/models/whisper-gguf/handy-computer/whisper-tiny-Q8_0.gguf)
//!   SHARPLIGHT_TEST_SPEECH_WAV        a recording of it (default ~/models/audio/jfk.wav; "country" must be in its transcript)
//!   SHARPLIGHT_TEST_VIDEO_CHAT_MODEL  a chat model that takes video (default ~/models/slm/tiny-random-qwen2_5-omni.slm)
//!   SHARPLIGHT_TEST_SPEAKING_MODEL    a chat model with its own voice (default ~/models/slm/tiny-random-qwen2_5-omni-speech.slm)
//!   SHARPLIGHT_TEST_DEVICE            the device of every model (default cpu)
use std::sync::{Arc, Mutex, OnceLock};
use std::thread;

use sharplight::{
    Audio, Cancellation, ChatRequest, ConversationEvent, ConversationOptions, Image, LiveTranscriptionOptions, Message, Model,
    ModelOptions, Part, PixelFormat, Status, TranscriptKind, TranscriptUpdate,
};

mod common;
use common::{device, engine, home, model_path};

/// The recognizer, shared: a model runs one transcription at a time, so the tests that use it take [`turn`] first.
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

fn turn() -> std::sync::MutexGuard<'static, ()> {
    static TURN: Mutex<()> = Mutex::new(());
    TURN.lock().unwrap_or_else(|e| e.into_inner())
}

fn recording() -> Option<Audio> {
    let path = model_path("SHARPLIGHT_TEST_SPEECH_WAV", Some(home().join("models/audio/jfk.wav")))?;
    Some(sharplight::read_wav(path).expect("read the recording"))
}

fn english() -> LiveTranscriptionOptions {
    LiveTranscriptionOptions { language: Some("en".into()), ..Default::default() }
}

#[test]
fn live_transcription_with_a_callback() {
    let model = need!(recognizer());
    let audio = need!(recording());
    let _turn = turn();
    let updates = Arc::new(Mutex::new(Vec::<TranscriptUpdate>::new()));
    let sink = updates.clone();
    let options = LiveTranscriptionOptions { update_interval_ms: 500, ..english() };
    let mut live = model.transcribe_live_with(&options, move |u| sink.lock().unwrap().push(u)).unwrap();
    // Half-second pushes, faster than real time.
    let step = audio.sample_rate as usize / 2 * audio.channels as usize;
    for chunk in audio.samples.chunks(step) {
        live.push(chunk, audio.sample_rate, audio.channels).unwrap();
    }
    let text = live.finish().unwrap();
    assert!(live.is_finished() && text.to_lowercase().contains("country"), "{text}");
    assert_eq!(live.text(), live.final_text());
    let updates = updates.lock().unwrap();
    // The input's end confirms everything: after the last final update come at most empty partial texts.
    let last_final = updates.iter().rposition(|u| u.is_final()).expect("a final update");
    assert!(updates[last_final + 1..].iter().all(|u| u.text.is_empty()));
    assert_eq!(updates.iter().filter(|u| u.is_final()).map(|u| u.text.as_str()).collect::<String>(), text);
    assert!(updates.iter().all(|u| u.end_ms >= u.start_ms && u.received_ms > 0.0));
    assert_eq!(live.updates().err().map(|e| e.status()), Some(Status::InvalidState), "the updates went to the callback");
    assert_eq!(live.finish().unwrap(), text, "the second finish does nothing");
}

#[test]
fn live_transcription_iterated() {
    let model = need!(recognizer());
    let audio = need!(recording());
    let _turn = turn();
    let mut live = model.transcribe_live(&LiveTranscriptionOptions { no_partials: true, ..english() }).unwrap();
    let updates = live.updates().unwrap();
    let consumer = thread::spawn(move || updates.collect::<Vec<_>>());
    live.push_audio(&audio).unwrap();
    let text = live.finish().unwrap();
    let received = consumer.join().unwrap();
    assert!(text.to_lowercase().contains("country"), "{text}");
    assert!(!received.is_empty() && received.iter().all(|u| u.kind == TranscriptKind::Final));
    assert_eq!(received.iter().map(|u| u.text.as_str()).collect::<String>(), text);
    assert_eq!(live.push_audio(&audio).unwrap_err().status(), Status::InvalidState);
    assert_eq!(live.poll().unwrap_err().status(), Status::InvalidState, "the iterator took the updates");
}

#[test]
fn live_transcription_polled() {
    let model = need!(recognizer());
    let audio = need!(recording());
    let _turn = turn();
    let mut live = model.transcribe_live(&english()).unwrap();
    live.push_audio(&audio).unwrap();
    let text = live.finish().unwrap();
    let updates = live.poll().unwrap();
    assert!(!updates.is_empty());
    assert_eq!(updates.iter().filter(|u| u.is_final()).map(|u| u.text.as_str()).collect::<String>(), text);
    assert!(live.poll().unwrap().is_empty());
}

#[test]
fn live_transcription_callback_panic_cancels_and_continues_in_finish() {
    let model = need!(recognizer());
    let audio = need!(recording());
    let _turn = turn();
    let options = LiveTranscriptionOptions { update_interval_ms: 200, ..english() };
    let mut live = model.transcribe_live_with(&options, |_| panic!("stop here")).unwrap();
    let _ = live.push_audio(&audio);
    let panic = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| live.finish())).unwrap_err();
    assert_eq!(panic.downcast_ref::<&str>(), Some(&"stop here"));
    // The model takes the next transcription: the failed one was released.
    let mut again = model.transcribe_live(&english()).unwrap();
    again.push_audio(&audio).unwrap();
    assert!(again.finish().unwrap().to_lowercase().contains("country"));
}

#[test]
fn live_transcription_cancelled_and_dropped() {
    let model = need!(recognizer());
    let audio = need!(recording());
    let _turn = turn();
    let cancellation = Cancellation::new().unwrap();
    let mut live = model.transcribe_live(&LiveTranscriptionOptions { cancellation: Some(cancellation.clone()), ..english() }).unwrap();
    live.push_audio(&audio).unwrap();
    cancellation.cancel();
    assert_eq!(live.finish().unwrap_err().status(), Status::Cancelled);

    // Dropped unfinished: stopped and released, so the model takes another one; a second start meanwhile is refused.
    let first = model.transcribe_live(&english()).unwrap();
    first.push_audio(&audio).unwrap();
    assert_eq!(model.transcribe_live(&english()).err().map(|e| e.status()), Some(Status::InvalidState));
    drop(first);
    let mut next = model.transcribe_live(&english()).unwrap();
    next.push_audio(&audio).unwrap();
    assert!(next.finish().unwrap().to_lowercase().contains("country"));
}

#[test]
fn video_chat_part() {
    let engine = need!(engine());
    let path = need!(model_path("SHARPLIGHT_TEST_VIDEO_CHAT_MODEL", Some(home().join("models/slm/tiny-random-qwen2_5-omni.slm"))));
    let model = engine.load_model(&ModelOptions::new(path).device(device()).context_length(2048)).unwrap();
    let frames: Vec<Image> = (0..4u8).map(|i| Image::filled(56, 56, PixelFormat::Rgb8, &[40 * i; 3])).collect();
    let request = |parts: Vec<Part>| ChatRequest::new([Message::with_parts("user", parts)]).max_tokens(4).temperature(0.0);
    let plain = model.chat(&request(vec![Part::text("Describe the video.")])).unwrap();
    let video = model.chat(&request(vec![Part::video(frames.clone(), 2.0), Part::text("Describe the video.")])).unwrap();
    assert!(video.prompt_tokens > plain.prompt_tokens + 8, "{} vs {}", video.prompt_tokens, plain.prompt_tokens);
    assert!(video.generated_tokens > 0);
    // The same frames as RGBA with a padded stride give the same prompt.
    let rgba: Vec<Image> = frames
        .iter()
        .map(|f| {
            let mut pixels = Vec::new();
            for row in f.pixels.chunks(56 * 3) {
                for p in row.chunks(3) {
                    pixels.extend_from_slice(&[p[0], p[1], p[2], 255]);
                }
                pixels.extend_from_slice(&[0; 16]);
            }
            Image { width: 56, height: 56, format: PixelFormat::Rgba8, stride: 56 * 4 + 16, pixels }
        })
        .collect();
    let same = model.chat(&request(vec![Part::video(rgba, 2.0), Part::text("Describe the video.")])).unwrap();
    assert_eq!((same.prompt_tokens, same.text.as_str()), (video.prompt_tokens, video.text.as_str()));
    let error = model.chat(&request(vec![Part::video(frames.clone(), 0.0)])).unwrap_err();
    assert_eq!(error.status(), Status::InvalidArgument);
    assert!(error.message().contains("fps"), "{error}");
    let short = Image { pixels: vec![0; 10], ..frames[0].clone() };
    assert_eq!(model.chat(&request(vec![Part::video([short], 2.0)])).unwrap_err().status(), Status::InvalidArgument);
}

fn speaking_model() -> Option<Model> {
    let engine = engine()?;
    let path = model_path("SHARPLIGHT_TEST_SPEAKING_MODEL", Some(home().join("models/slm/tiny-random-qwen2_5-omni-speech.slm")))?;
    Some(engine.load_model(&ModelOptions::new(path).device(device()).context_length(2048)).expect("load the speaking model"))
}

#[test]
fn speech_conversation() {
    // Default: the random-weight tiny Qwen2.5-Omni with its talker and token2wav (turn-based). Its random reply does not end on its
    // own, so each conversation is cancelled after a few audio chunks.
    let audio = need!(recording());
    let model = need!(speaking_model());
    let mut conversation = model.converse(&ConversationOptions { seed: Some(1), ..Default::default() }).unwrap();
    let events = conversation.events().unwrap();
    let stop = conversation.cancellation().clone();
    let consumer = thread::spawn(move || {
        let mut seen = Vec::new();
        for event in events {
            let audio = matches!(event, ConversationEvent::Audio { .. });
            seen.push(event);
            if audio && seen.iter().filter(|e| matches!(e, ConversationEvent::Audio { .. })).count() == 3 {
                stop.cancel();
            }
        }
        seen
    });
    conversation.push_audio(&audio).unwrap();
    assert_eq!(conversation.finish().unwrap_err().status(), Status::Cancelled);
    let events = consumer.join().unwrap();
    let chunks: Vec<(&Audio, f64)> = events
        .iter()
        .filter_map(|e| match e {
            ConversationEvent::Audio { audio, start_ms } => Some((audio, *start_ms)),
            _ => None,
        })
        .collect();
    let texts: Vec<&str> = events
        .iter()
        .filter_map(|e| match e {
            ConversationEvent::Text { text, .. } => Some(text.as_str()),
            _ => None,
        })
        .collect();
    assert!(chunks.len() >= 3 && !texts.is_empty());
    assert_eq!(texts.concat(), conversation.text());
    assert!(chunks.iter().all(|(a, _)| a.sample_rate > 0 && a.frames() > 0));
    assert!(chunks.windows(2).all(|w| w[0].1 <= w[1].1));

    // A callback, a cancellation of the caller's, cancelled from the callback: same seed, same reply.
    let cancellation = Cancellation::new().unwrap();
    let frames = Arc::new(Mutex::new(Vec::new()));
    let (sink, stop) = (frames.clone(), cancellation.clone());
    let options = ConversationOptions { seed: Some(1), cancellation: Some(cancellation), ..Default::default() };
    let mut again = model
        .converse_with(&options, move |event| {
            if let ConversationEvent::Audio { audio, .. } = event {
                let mut frames = sink.lock().unwrap();
                frames.push(audio.frames());
                if frames.len() == 2 {
                    stop.cancel();
                }
            }
        })
        .unwrap();
    again.push(&audio.samples, audio.sample_rate, audio.channels).unwrap();
    assert_eq!(again.finish().unwrap_err().status(), Status::Cancelled);
    assert_eq!(*frames.lock().unwrap(), chunks[..2].iter().map(|(a, _)| a.frames()).collect::<Vec<_>>());
    assert!(again.text().starts_with(texts[0]));
    assert_eq!(again.poll().unwrap_err().status(), Status::InvalidState);
}

#[test]
fn speech_conversation_callback_panic() {
    let audio = need!(recording());
    let model = need!(speaking_model());
    let mut conversation = model
        .converse_with(&ConversationOptions::default(), |event| {
            if let ConversationEvent::Text { .. } = event {
                panic!("from the text");
            }
        })
        .unwrap();
    conversation.push_audio(&audio).unwrap();
    let panic = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| conversation.finish())).unwrap_err();
    assert_eq!(panic.downcast_ref::<&str>(), Some(&"from the text"));
    assert!(conversation.is_finished());
    conversation.finish().unwrap();
}
