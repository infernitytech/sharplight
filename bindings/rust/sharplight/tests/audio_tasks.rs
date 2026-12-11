//! Audio tasks (#2105) against the real library (skipped without it), on the Python tests' models (bindings/python/tests/task_models.py;
//! artifact models/python-task-models-issue-2046.tar.gz, extract into ~/models):
//!
//!   VAD_MODEL               ~/models/python-tests/silero.slm     CODEC_MODEL  ~/models/python-tests/encodec.slm
//!   VAD_STREAM_MODEL        ~/models/audio-models/silero-vad/silero-vad-v6.3.gguf (artifact refs/silero-vad-issue-2873.tar.gz)
//!   AUDIO_GENERATION_MODEL  ~/models/python-tests/stable-audio.slm
//!   AUDIO_EMBED_MODEL, SEPARATION_MODEL, MUSIC_MODEL: only through the variables
//!   LANGUAGE_ID_MODEL       ~/models/audio-models/lang-id-voxlingua107-ecapa.slm (artifact models/lang-id-voxlingua107-ecapa.tar.gz,
//!                           converted with `sharplight-convert convert <folder> <out.slm>`)
//!   SHARPLIGHT_TEST_FRENCH_WAV  a French recording (default ~/models/audio/fleurs-fr-1913-cut.wav)
//!   SHARPLIGHT_TEST_SPEECH_WAV  the recording (default ~/models/audio/jfk.wav)
//!
//! Each from `SHARPLIGHT_TEST_<NAME>`, else `SHARPLIGHT_SMOKE_<NAME>`, else the default; SHARPLIGHT_TEST_DEVICE (default cpu).
use sharplight::{
    Audio, AudioClassificationOptions, AudioCodecOptions, AudioCodes, AudioEmbeddingOptions, AudioGenerationOptions, LanguageIdOptions,
    LongAudio, Model, ModelOptions, MusicOptions, Status, VoiceActivityOptions,
};

mod common;
use common::{device, engine, home, model_path, python_tests, task_model};

fn load(name: &str, default: Option<std::path::PathBuf>, task: &str) -> Option<Model> {
    let engine = engine()?;
    let path = task_model(name, default)?;
    Some(engine.load_model(&ModelOptions::new(path).task(task).device(device())).unwrap_or_else(|e| panic!("load {name}: {e}")))
}

fn recording() -> Option<Audio> {
    let path = model_path("SHARPLIGHT_TEST_SPEECH_WAV", Some(home().join("models/audio/jfk.wav")))?;
    Some(sharplight::read_wav(path).unwrap())
}

fn tone(seconds: f32, rate: u32) -> Audio {
    let samples =
        (0..(seconds * rate as f32) as usize).map(|i| 0.3 * (2.0 * std::f32::consts::PI * 440.0 * i as f32 / rate as f32).sin()).collect();
    Audio { samples, sample_rate: rate, channels: 1 }
}

#[test]
fn detect_voice() {
    let model = need!(load("VAD_MODEL", python_tests("silero.slm"), "voice-activity"));
    let audio = need!(recording());
    let result = model.detect_voice(&audio.samples, audio.sample_rate, audio.channels, &Default::default()).unwrap();
    assert!(result.segments.len() >= 2 && result.duration_ms > 10000.0 && result.frame_ms > 0.0);
    let first = result.segments[0];
    assert!(0.0 <= first.start_ms && first.start_ms < first.end_ms && first.start_frame < first.end_frame);
    assert!((0.5..=1.0).contains(&first.probability));
    assert!((result.probabilities.len() as f64 - result.duration_ms / result.frame_ms).abs() <= 2.0);
    let options = VoiceActivityOptions { speech_pad_ms: Some(0), ..Default::default() };
    let unpadded = model.detect_voice(&audio.samples, audio.sample_rate, audio.channels, &options).unwrap();
    assert!(unpadded.segments[0].start_ms >= first.start_ms);
    let silence = model.detect_voice(&vec![0.0; 16000], 16000, 1, &Default::default()).unwrap();
    assert!(silence.segments.is_empty());
}

/// jfk.wav pushed in uneven pieces gives the whole-buffer detect_voice probabilities (#2878).
#[test]
fn voice_activity_stream() {
    let default = home().join("models/audio-models/silero-vad/silero-vad-v6.3.gguf");
    let model = need!(load("VAD_STREAM_MODEL", Some(default), "voice-activity"));
    let audio = need!(recording());
    assert_eq!(audio.channels, 1);
    let expected = model.detect_voice(&audio.samples, audio.sample_rate, 1, &Default::default()).unwrap().probabilities;
    assert!(expected.len() > 100);
    let mut stream = model.create_voice_activity_stream(audio.sample_rate).unwrap();
    let info = stream.info().unwrap();
    assert!(info.sample_rate == audio.sample_rate && info.detector_sample_rate == audio.sample_rate && info.frame_samples > 0);
    assert!((info.frame_ms - info.frame_samples as f64 * 1000.0 / info.detector_sample_rate as f64).abs() < 1e-6);
    let pieces = [1usize, 300, 777, 4096, 5003];
    let mut actual = Vec::new();
    let (mut position, mut i) = (0usize, 0usize);
    while position < audio.samples.len() {
        let count = pieces[i % pieces.len()].min(audio.samples.len() - position);
        let needed = stream.frame_count(count).unwrap();
        let piece = stream.push(&audio.samples[position..position + count]).unwrap();
        assert_eq!(piece.len(), needed);
        actual.extend(piece);
        position += count;
        i += 1;
    }
    let last = stream.flush().unwrap();
    assert!(last.len() <= 2);
    actual.extend(last);
    assert_eq!(actual.len(), expected.len());
    for (k, (a, b)) in actual.iter().zip(&expected).enumerate() {
        assert!((a - b).abs() < 1e-5, "probability {k}: {a} instead of {b}");
    }
    // Flush started over; reset() drops what was pushed: the same audio again gives the same probabilities.
    stream.push(&audio.samples[..1000]).unwrap();
    stream.reset().unwrap();
    let mut again = stream.push(&audio.samples).unwrap();
    again.extend(stream.flush().unwrap());
    assert!(again.len() == expected.len() && (again[again.len() - 1] - expected[expected.len() - 1]).abs() < 1e-5);
    model.unload(0).unwrap();
    assert_eq!(stream.push(&audio.samples[..512]).unwrap_err().status(), Status::InvalidState);
}

#[test]
fn codec_round_trip() {
    let model = need!(load("CODEC_MODEL", python_tests("encodec.slm"), "audio-codec"));
    let audio = need!(recording());
    let codes = model
        .encode_audio(&audio.samples, audio.sample_rate, audio.channels, &AudioCodecOptions { codebooks: 4, ..Default::default() })
        .unwrap();
    assert!(codes.codebooks == 4 && codes.frames > 0 && codes.codebook_size > 0 && codes.sample_rate > 0);
    assert_eq!(codes.codes.len(), codes.codebooks as usize * codes.frames);
    assert_eq!(codes.codebook(3).unwrap().len(), codes.frames);
    let decoded = model.decode_audio(&codes, &Default::default()).unwrap();
    assert!(decoded.audio.sample_rate == codes.sample_rate && decoded.audio.frames() > 0);
    let mine = AudioCodes {
        codebooks: codes.codebooks,
        frames: codes.frames,
        codes: codes.codes.clone(),
        scales: codes.scales.clone(),
        ..Default::default()
    };
    assert_eq!(model.decode_audio(&mine, &Default::default()).unwrap().audio.samples, decoded.audio.samples);
    let short = AudioCodes { codebooks: 2, frames: 2, codes: vec![1, 2, 3], ..Default::default() };
    assert_eq!(model.decode_audio(&short, &Default::default()).unwrap_err().status(), Status::InvalidArgument);
}

#[test]
fn generate_audio() {
    let model = need!(load("AUDIO_GENERATION_MODEL", python_tests("stable-audio.slm"), "audio-generation"));
    let options = AudioGenerationOptions { duration_ms: 500, steps: 3, seed: Some(5), ..Default::default() };
    let mut progress = Vec::new();
    let result = model.generate_audio_with("rain on a roof", &options, |p| progress.push(*p)).unwrap();
    assert!(result.seed == 5 && result.audio.frames() > 0 && result.audio.sample_rate > 0);
    assert!((progress.last().unwrap().fraction - 1.0).abs() < 1e-6);
    let again = model.generate_audio("rain on a roof", &options).unwrap();
    assert_eq!(again.audio.samples, result.audio.samples);
    let panicked = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
        let _ = model.generate_audio_with("rain", &AudioGenerationOptions { seed: None, ..options.clone() }, |_| panic!("stop"));
    }));
    assert_eq!(*panicked.unwrap_err().downcast::<&str>().unwrap(), "stop");
}

#[test]
fn audio_embeddings() {
    let model = need!(load("AUDIO_EMBED_MODEL", None, "audio-embedding"));
    let tone = tone(2.0, 48000);
    let options = AudioEmbeddingOptions { long_audio: LongAudio::Average, ..Default::default() };
    let audio = model.embed_audio(&tone.samples, tone.sample_rate, 1, &options).unwrap();
    let texts = model.embed_audio_text(&["a pure sine tone", "a dog barking"], &Default::default()).unwrap();
    assert!(audio.len() == 1 && texts.len() == 2 && audio.dimensions == texts.dimensions);
    let options = AudioClassificationOptions { top_k: 2, ..Default::default() };
    let result = model.classify_audio(&tone.samples, tone.sample_rate, 1, &["a dog barking", "a beep"], &options).unwrap();
    assert!(result.labels.len() == 2 && (result.labels.iter().map(|l| l.score).sum::<f32>() - 1.0).abs() < 1e-3);
}

fn language_id_model() -> Option<std::path::PathBuf> {
    task_model("LANGUAGE_ID_MODEL", Some(home().join("models/audio-models/lang-id-voxlingua107-ecapa.slm")))
}

#[test]
fn identify_language_checks_its_arguments() {
    // Created, never loaded: the binding refuses these before the native call.
    let engine = need!(engine());
    let path = need!(language_id_model());
    let model = engine.create_model(&ModelOptions::new(path).task("spoken-language-identification")).unwrap();
    let tone = tone(1.0, 16000);
    let no_channels = model.identify_language(&tone.samples, tone.sample_rate, 0, &Default::default()).unwrap_err();
    assert_eq!(no_channels.status(), Status::InvalidArgument);
    let options = LanguageIdOptions { candidates: vec!["e\0n".into()], ..Default::default() };
    let nul = model.identify_language(&tone.samples, tone.sample_rate, 1, &options).unwrap_err();
    assert_eq!(nul.status(), Status::InvalidArgument);
}

#[test]
fn identify_language() {
    let model = need!(load("LANGUAGE_ID_MODEL", language_id_model(), "spoken-language-identification"));
    let audio = need!(recording());
    let french_path = need!(model_path("SHARPLIGHT_TEST_FRENCH_WAV", Some(home().join("models/audio/fleurs-fr-1913-cut.wav"))));
    let french = sharplight::read_wav(french_path).unwrap();
    let top = LanguageIdOptions { top_k: 3, ..Default::default() };
    let result = model.identify_language(&audio.samples, audio.sample_rate, audio.channels, &top).unwrap();
    assert_eq!(result.language(), Some("en"));
    assert!(result.languages.len() == 3 && result.total_ms > 0.0);
    assert!(result.languages[0].score > 0.5 && result.languages[0].score >= result.languages[1].score);
    let everything = model.identify_language(&french.samples, french.sample_rate, french.channels, &Default::default()).unwrap();
    assert!(everything.language() == Some("fr") && everything.languages.len() > 100);
    let restricted = LanguageIdOptions { candidates: vec!["de".into(), "en-US".into()], ..Default::default() };
    let result = model.identify_language(&audio.samples, audio.sample_rate, audio.channels, &restricted).unwrap();
    assert_eq!(result.languages.iter().map(|l| l.label.as_str()).collect::<Vec<_>>(), ["en-US", "de"]);
    assert!((result.languages.iter().map(|l| l.score).sum::<f32>() - 1.0).abs() < 1e-4);
    let unknown = LanguageIdOptions { candidates: vec!["klingon".into()], ..Default::default() };
    let tone = tone(1.0, 16000);
    assert_eq!(model.identify_language(&tone.samples, 16000, 1, &unknown).unwrap_err().status(), Status::InvalidArgument);
}

#[test]
fn separate_audio() {
    let model = need!(load("SEPARATION_MODEL", None, "audio-separation"));
    let tone = tone(1.0, 44100);
    let mut reports = 0;
    let result = model.separate_audio_with(&tone.samples, tone.sample_rate, 1, &Default::default(), |_| reports += 1).unwrap();
    assert!(result.stems.len() >= 2 && !result.stems[0].name.is_empty() && result.stems[0].audio.frames() > 0 && reports > 0);
    assert_eq!(result.stem(&result.stems[0].name), Some(&result.stems[0]));
}

#[test]
fn generate_music() {
    let model = need!(load("MUSIC_MODEL", None, "music-generation"));
    let mut pieces = 0;
    let options = MusicOptions { duration_ms: 1000, seed: Some(1), ..Default::default() };
    let result = model.generate_music_with("lo-fi beat", &options, |_| {}, |_| pieces += 1).unwrap();
    assert!(result.audio.frames() > 0 && pieces > 0);
}
