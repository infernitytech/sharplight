//! Live transcription and speech conversations: sessions that take audio as it arrives and deliver results on an engine thread
//! (docs/c-api.md, "Live transcription", "Speech conversations").
use std::ffi::{c_char, c_void};
use std::ptr;
use std::sync::{mpsc, Mutex, MutexGuard};

use sharplight_sys as sys;

use crate::error::{check, Error, Result, Status};
use crate::tasks::{Audio, AudioChunk};
use crate::util::{self, field, Arena, SyncPanics};
use crate::{Cancellation, Model};

fn lock<T>(m: &Mutex<T>) -> MutexGuard<'_, T> {
    m.lock().unwrap_or_else(|e| e.into_inner())
}

/// Where a session's events go: a queue read by [`Events`] / `poll`, or the caller's callback.
enum Sink<E> {
    Queue(mpsc::Sender<E>),
    Callback(Box<dyn FnMut(E) + Send>),
}

/// What the callbacks of a session write (engine threads, one call at a time); boxed, its address is the callbacks' user data.
struct Shared<E> {
    sink: Mutex<Option<Sink<E>>>,
    panics: SyncPanics,
    cancellation: Cancellation,
    /// Confirmed text, and the latest partial text after it.
    text: Mutex<(String, String)>,
}

impl<E> Shared<E> {
    fn deliver(&self, event: E) {
        let mut sink = lock(&self.sink);
        match sink.as_mut() {
            Some(Sink::Queue(sender)) => {
                let _ = sender.send(event);
            }
            Some(Sink::Callback(f)) => {
                self.panics.guard(|| f(event));
                if self.panics.held() {
                    // A panic stops the session; finish() continues it.
                    self.cancellation.cancel();
                }
            }
            None => {}
        }
    }
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum Kind {
    Live,
    Conversation,
}

/// What both session types share: the handle (released by finish), pushes, the callbacks' state, the cancellation (the caller's or an
/// own one) and the queue of events when no callback was given.
struct Session<E> {
    model: Model,
    kind: Kind,
    handle: Mutex<*mut c_void>,
    shared: Option<Box<Shared<E>>>,
    own_cancellation: bool,
    cancellation: Cancellation,
    receiver: Mutex<Option<mpsc::Receiver<E>>>,
    finished: bool,
    /// The texts once the shared state is released.
    text: Option<(String, String)>,
}

// SAFETY: the handle may be used from any thread (pushes are serialized by the mutex); the shared state is Sync (E: Send).
unsafe impl<E: Send> Send for Session<E> {}
unsafe impl<E: Send> Sync for Session<E> {}

impl<E: Send + 'static> Session<E> {
    fn new(
        model: &Model,
        kind: Kind,
        cancellation: Option<&Cancellation>,
        callback: Option<Box<dyn FnMut(E) + Send>>,
    ) -> Result<Session<E>> {
        let own_cancellation = cancellation.is_none();
        let cancellation = match cancellation {
            Some(c) => c.clone(),
            None => Cancellation::new()?,
        };
        let (sink, receiver) = match callback {
            Some(f) => (Sink::Callback(f), None),
            None => {
                let (sender, receiver) = mpsc::channel();
                (Sink::Queue(sender), Some(receiver))
            }
        };
        let shared = Box::new(Shared {
            sink: Mutex::new(Some(sink)),
            panics: SyncPanics::default(),
            cancellation: cancellation.clone(),
            text: Mutex::new((String::new(), String::new())),
        });
        Ok(Session {
            model: model.clone(),
            kind,
            handle: Mutex::new(ptr::null_mut()),
            shared: Some(shared),
            own_cancellation,
            cancellation,
            receiver: Mutex::new(receiver),
            finished: false,
            text: None,
        })
    }

    fn user_data(&self) -> *mut c_void {
        let shared: &Shared<E> = self.shared.as_ref().expect("a started session");
        shared as *const Shared<E> as *mut c_void
    }

    fn push(&self, samples: &[f32], sample_rate: u32, channels: u32) -> Result<()> {
        if channels == 0 {
            return Err(Error::new(Status::InvalidArgument, "audio needs at least one channel"));
        }
        let handle = lock(&self.handle);
        if self.finished || handle.is_null() {
            return Err(Error::new(Status::InvalidState, "the session is finished"));
        }
        let lib = self.model.lib();
        let frames = samples.len() / channels as usize;
        check(lib, |e| unsafe {
            match self.kind {
                Kind::Live => lib.sharplight_live_transcription_push(handle.cast(), samples.as_ptr(), frames, sample_rate, channels, e),
                Kind::Conversation => {
                    lib.sharplight_speech_conversation_push(handle.cast(), samples.as_ptr(), frames, sample_rate, channels, e)
                }
            }
        })
    }

    /// Ends the input, waits for the rest and releases the handle; continues a callback's panic. Nothing to do the second time.
    fn finish(&mut self, resume: bool) -> Result<()> {
        if self.finished {
            return Ok(());
        }
        self.finished = true;
        let lib = self.model.lib();
        let handle = std::mem::replace(&mut *lock(&self.handle), ptr::null_mut());
        let status = check(lib, |e| unsafe {
            match self.kind {
                Kind::Live => lib.sharplight_live_transcription_finish(handle.cast(), e),
                Kind::Conversation => lib.sharplight_speech_conversation_finish(handle.cast(), e),
            }
        });
        // No callback comes any more: close the queue (iterators end) and keep the texts.
        if let Some(shared) = self.shared.take() {
            let Shared { sink, panics, text, .. } = *shared;
            drop(sink);
            self.text = Some(text.into_inner().unwrap_or_else(|e| e.into_inner()));
            if resume {
                panics.resume();
            }
        }
        status
    }

    fn texts(&self) -> (String, String) {
        match &self.shared {
            Some(shared) => lock(&shared.text).clone(),
            None => self.text.clone().unwrap_or_default(),
        }
    }

    fn events(&self) -> Result<Events<E>> {
        match lock(&self.receiver).take() {
            Some(receiver) => Ok(Events { receiver }),
            None => {
                Err(Error::new(Status::InvalidState, "the events go to the callback given at the start, or were taken by an earlier call"))
            }
        }
    }

    fn poll(&self) -> Result<Vec<E>> {
        match lock(&self.receiver).as_ref() {
            Some(receiver) => Ok(receiver.try_iter().collect()),
            None => Err(Error::new(Status::InvalidState, "the events go to the callback given at the start, or to an iterator")),
        }
    }
}

impl<E> Drop for Session<E> {
    fn drop(&mut self) {
        if self.finished {
            return;
        }
        // Not finished: stop at once (only an own cancellation: the caller's may serve other calls) and release.
        if self.own_cancellation {
            self.cancellation.cancel();
        }
        let handle = std::mem::replace(&mut *lock(&self.handle), ptr::null_mut());
        if handle.is_null() {
            return;
        }
        let lib = self.model.lib();
        let _ = check(lib, |e| unsafe {
            match self.kind {
                Kind::Live => lib.sharplight_live_transcription_finish(handle.cast(), e),
                Kind::Conversation => lib.sharplight_speech_conversation_finish(handle.cast(), e),
            }
        });
        if let Some(shared) = self.shared.take() {
            if !std::thread::panicking() {
                shared.panics.resume();
            }
        }
    }
}

/// The events of a session started without a callback, as they come (on another thread than the pushes, or after finishing): ends
/// when the session is finished.
pub struct Events<E> {
    receiver: mpsc::Receiver<E>,
}

impl<E> Iterator for Events<E> {
    type Item = E;

    fn next(&mut self) -> Option<E> {
        self.receiver.recv().ok()
    }
}

// ---- Live transcription ----------------------------------------------------------------------------------------------------------

/// Whether a [`TranscriptUpdate`] is confirmed.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum TranscriptKind {
    /// The whole unconfirmed text after the last final text; replaces the previous partial text.
    Partial,
    /// Newly confirmed text; it never changes, the next final text follows it.
    Final,
}

/// One update of a live transcription. The transcript so far is every final text followed by the latest partial text; texts keep the
/// leading space that separates them from what precedes them.
#[derive(Debug, Clone, PartialEq)]
pub struct TranscriptUpdate {
    pub kind: TranscriptKind,
    /// Start of the text, from the first pushed sample.
    pub start_ms: f64,
    pub end_ms: f64,
    /// The audio received when the update was made (its latency is `received_ms - end_ms`).
    pub received_ms: f64,
    /// May be "" (a partial text when nothing is unconfirmed).
    pub text: String,
    /// ISO 639-1, given or detected.
    pub language: Option<String>,
}

impl TranscriptUpdate {
    pub fn is_final(&self) -> bool {
        self.kind == TranscriptKind::Final
    }

    /// # Safety
    /// `p` is a valid update, borrowed for the callback.
    unsafe fn read(p: *const sys::sharplight_transcript_update) -> TranscriptUpdate {
        type T = sys::sharplight_transcript_update;
        TranscriptUpdate {
            kind: if field!(p, T, kind) == sys::SHARPLIGHT_TRANSCRIPT_FINAL as i32 {
                TranscriptKind::Final
            } else {
                TranscriptKind::Partial
            },
            start_ms: field!(p, T, start_ms),
            end_ms: field!(p, T, end_ms),
            received_ms: field!(p, T, received_ms),
            text: util::string(field!(p, T, text, ptr::null())),
            language: util::opt_string(field!(p, T, language, ptr::null())),
        }
    }
}

/// Options of [`Model::transcribe_live`]; 0 / `None` = the default.
#[derive(Debug, Clone, Default)]
pub struct LiveTranscriptionOptions {
    /// ISO 639-1, e.g. "en"; `None` = detected.
    pub language: Option<String>,
    /// Words or spelling to prefer (models with prompts, e.g. Whisper).
    pub prompt: Option<String>,
    /// Translate into English (models that can).
    pub translate: bool,
    /// Only final updates.
    pub no_partials: bool,
    /// How much new audio triggers the next update, 100..30000; 0 = 1000. Models without a streaming form decode the unconfirmed audio
    /// again for each update, so shorter intervals cost more compute.
    pub update_interval_ms: u32,
    /// The longest unconfirmed audio decoded at once, 1000..600000; 0 = 24000.
    pub max_pending_audio_ms: u32,
    /// Consecutive decodes that must agree on a word to confirm it, 1..10; 0 = 2.
    pub agreement_passes: i32,
    /// Cancels the transcription (and is cancelled when a callback panics); `None` = an own one ([`LiveTranscription::cancel`]).
    pub cancellation: Option<Cancellation>,
}

/// A live transcription ([`Model::transcribe_live`]): audio pushed as it arrives, text coming back while it runs, on an engine thread.
/// [`LiveTranscription::finish`] ends it; dropping it unfinished stops it at once (cancelling its own cancellation, not the caller's) and
/// releases it. `Send + Sync`: push from one thread while another reads [`LiveTranscription::updates`].
pub struct LiveTranscription {
    session: Session<TranscriptUpdate>,
}

unsafe extern "C" fn update_trampoline(user_data: *mut c_void, update: *const sys::sharplight_transcript_update) {
    let shared = &*(user_data as *const Shared<TranscriptUpdate>);
    let update = TranscriptUpdate::read(update);
    {
        let mut text = lock(&shared.text);
        if update.is_final() {
            text.0.push_str(&update.text);
            text.1.clear();
        } else {
            text.1.clone_from(&update.text);
        }
    }
    shared.deliver(update);
}

impl LiveTranscription {
    /// Pushes audio: `channels` interleaved float samples (-1..1) at `sample_rate` Hz, any rate and channel count (converted to the
    /// model's; also changing between pushes). Returns at once: the audio is transcribed on the engine's threads. Once the transcription
    /// failed or was cancelled, returns its error; after [`LiveTranscription::finish`], [`Status::InvalidState`].
    pub fn push(&self, samples: &[f32], sample_rate: u32, channels: u32) -> Result<()> {
        self.session.push(samples, sample_rate, channels)
    }

    /// Pushes an [`Audio`].
    pub fn push_audio(&self, audio: &Audio) -> Result<()> {
        self.session.push(&audio.samples, audio.sample_rate, audio.channels)
    }

    /// Ends the input, waits until the rest is transcribed (its last updates are final ones), releases the transcription and returns
    /// the text. Errors: [`Status::Cancelled`] after a cancellation, [`Status::InvalidState`] when the model was unloaded meanwhile; a
    /// panic of the callback continues here. Nothing to do the second time (returns the text again).
    pub fn finish(&mut self) -> Result<String> {
        self.session.finish(true)?;
        Ok(self.text())
    }

    /// Stops the transcription soon (cancels its cancellation: the caller's, if one was given), from any thread;
    /// [`LiveTranscription::finish`] then returns [`Status::Cancelled`]. To cancel while `finish` waits, clone
    /// [`LiveTranscription::cancellation`] first.
    pub fn cancel(&self) {
        if !self.session.finished {
            self.session.cancellation.cancel();
        }
    }

    /// The transcription's cancellation.
    pub fn cancellation(&self) -> &Cancellation {
        &self.session.cancellation
    }

    /// Whether [`LiveTranscription::finish`] was called.
    pub fn is_finished(&self) -> bool {
        self.session.finished
    }

    /// The transcript so far: the final texts and the latest partial text.
    pub fn text(&self) -> String {
        let (confirmed, partial) = self.session.texts();
        confirmed + &partial
    }

    /// The confirmed text so far.
    pub fn final_text(&self) -> String {
        self.session.texts().0
    }

    /// The updates as they come (a transcription started without a callback): an iterator that blocks for the next update and ends
    /// once the transcription is finished. Take it once, typically to another thread; [`Status::InvalidState`] otherwise.
    pub fn updates(&self) -> Result<Events<TranscriptUpdate>> {
        self.session.events()
    }

    /// The updates delivered since the last poll, without waiting (a transcription started without a callback whose updates were not
    /// taken by [`LiveTranscription::updates`]).
    pub fn poll(&self) -> Result<Vec<TranscriptUpdate>> {
        self.session.poll()
    }
}

// ---- Speech conversations --------------------------------------------------------------------------------------------------------

/// Sampling of a speech conversation (temperature 0 = greedy; top_k 0 and top_p 0 / 1 = off).
#[derive(Debug, Clone, Copy, Default, PartialEq)]
pub struct ConversationSampling {
    pub audio_temperature: f32,
    pub audio_top_k: i32,
    pub audio_top_p: f32,
    pub text_temperature: f32,
    pub text_top_k: i32,
    pub text_top_p: f32,
}

/// Options of [`Model::converse`]; 0 / `None` = the default.
#[derive(Debug, Clone, Default)]
pub struct ConversationOptions {
    /// One of the model's voices (Qwen2.5-Omni: "Chelsie", "Ethan"); `None` = its default.
    pub voice: Option<String>,
    /// Reproducible sampling.
    pub seed: Option<u64>,
    /// The audio / text sampling; `None` = the model's own settings (Moshi: audio 0.8 / top-k 250, text 0.7 / top-k 25; chat models
    /// answer greedily).
    pub sampling: Option<ConversationSampling>,
    /// How long a full-duplex model (Moshi) keeps listening to silence after the input ended, up to 600000; 0 = 5000.
    pub listen_after_ms: u32,
    /// Stop when the input ends (full-duplex models; `listen_after_ms` must be 0).
    pub no_listen_after: bool,
    /// Full-duplex models: codec frames per audio chunk (Moshi: 80 ms each), 1..1000; 0 = 4.
    pub chunk_frames: u32,
    /// Cancels the conversation (and is cancelled when a callback panics); `None` = an own one ([`SpeechConversation::cancel`]).
    pub cancellation: Option<Cancellation>,
}

/// What a speech conversation delivers, in order (a chunk's text pieces before its audio).
#[derive(Debug, Clone, PartialEq)]
pub enum ConversationEvent {
    /// A piece of the text the model speaks (with its leading space when it starts a word), `time_ms` from the start of the
    /// conversation.
    Text { text: String, time_ms: f64 },
    /// A piece of the model's audio, `start_ms` from the start of the conversation.
    Audio { audio: Audio, start_ms: f64 },
}

/// A spoken conversation ([`Model::converse`]): the user's audio pushed as it arrives, the model's spoken reply and its text coming back
/// on an engine thread. A speech-to-speech model (Moshi) is full-duplex; a chat model with its own voice (Qwen2.5-Omni, MiniCPM-o)
/// answers once the input is finished. [`SpeechConversation::finish`] ends it; dropping it unfinished stops it at once (cancelling its
/// own cancellation) and releases it.
pub struct SpeechConversation {
    session: Session<ConversationEvent>,
}

unsafe extern "C" fn conversation_text_trampoline(user_data: *mut c_void, text: *const c_char, time_ms: f64) {
    let shared = &*(user_data as *const Shared<ConversationEvent>);
    let text = util::string(text);
    lock(&shared.text).0.push_str(&text);
    shared.deliver(ConversationEvent::Text { text, time_ms });
}

unsafe extern "C" fn conversation_audio_trampoline(user_data: *mut c_void, chunk: *const sys::sharplight_audio_chunk) {
    let shared = &*(user_data as *const Shared<ConversationEvent>);
    let chunk = AudioChunk::read(chunk);
    let audio = Audio { samples: chunk.samples.to_vec(), sample_rate: chunk.sample_rate, channels: chunk.channels };
    shared.deliver(ConversationEvent::Audio { audio, start_ms: chunk.start_ms });
}

impl SpeechConversation {
    /// Pushes the user's audio: `channels` interleaved float samples (-1..1) at `sample_rate` Hz (converted to the model's). Returns at
    /// once. Once the conversation failed or was cancelled, returns its error.
    pub fn push(&self, samples: &[f32], sample_rate: u32, channels: u32) -> Result<()> {
        self.session.push(samples, sample_rate, channels)
    }

    /// Pushes an [`Audio`].
    pub fn push_audio(&self, audio: &Audio) -> Result<()> {
        self.session.push(&audio.samples, audio.sample_rate, audio.channels)
    }

    /// Ends the input, waits until the model's reply is delivered (a full-duplex model also listens for `listen_after_ms`), releases
    /// the conversation and returns the text it spoke. [`Status::Cancelled`] after [`SpeechConversation::cancel`]; a panic of the
    /// callback continues here. Nothing to do the second time.
    pub fn finish(&mut self) -> Result<String> {
        self.session.finish(true)?;
        Ok(self.text())
    }

    /// Stops the conversation soon (cancels its cancellation: the caller's, if one was given), from any thread, also from the callback.
    pub fn cancel(&self) {
        if !self.session.finished {
            self.session.cancellation.cancel();
        }
    }

    /// The conversation's cancellation (clone it to cancel while [`SpeechConversation::finish`] waits).
    pub fn cancellation(&self) -> &Cancellation {
        &self.session.cancellation
    }

    /// Whether [`SpeechConversation::finish`] was called.
    pub fn is_finished(&self) -> bool {
        self.session.finished
    }

    /// The text the model spoke so far.
    pub fn text(&self) -> String {
        self.session.texts().0
    }

    /// The events as they come (a conversation started without a callback): an iterator that blocks for the next event and ends once
    /// the conversation is finished. Take it once; [`Status::InvalidState`] otherwise.
    pub fn events(&self) -> Result<Events<ConversationEvent>> {
        self.session.events()
    }

    /// The events delivered since the last poll, without waiting.
    pub fn poll(&self) -> Result<Vec<ConversationEvent>> {
        self.session.poll()
    }
}

// ---- Starting them ---------------------------------------------------------------------------------------------------------------

impl Model {
    /// Starts a live transcription on a speech recognition model (task "speech-recognition"); its updates are read through
    /// [`LiveTranscription::updates`] / [`LiveTranscription::poll`]. A model runs one transcription at a time: another start, or
    /// [`Model::transcribe`], fails with [`Status::InvalidState`] until it is finished.
    pub fn transcribe_live(&self, options: &LiveTranscriptionOptions) -> Result<LiveTranscription> {
        self.live_raw(options, None)
    }

    /// Starts a live transcription whose updates go to `on_update`, called on an engine thread, one call at a time and in order, never
    /// after [`LiveTranscription::finish`] returned. Return quickly: the transcription waits for it. A panic in it cancels the
    /// transcription and continues in `finish`.
    pub fn transcribe_live_with(
        &self,
        options: &LiveTranscriptionOptions,
        on_update: impl FnMut(TranscriptUpdate) + Send + 'static,
    ) -> Result<LiveTranscription> {
        self.live_raw(options, Some(Box::new(on_update)))
    }

    fn live_raw(
        &self,
        options: &LiveTranscriptionOptions,
        callback: Option<Box<dyn FnMut(TranscriptUpdate) + Send>>,
    ) -> Result<LiveTranscription> {
        let lib = self.lib();
        let session = Session::new(self, Kind::Live, options.cancellation.as_ref(), callback)?;
        let mut arena = Arena::default();
        let mut flags = 0;
        if options.translate {
            flags |= sys::SHARPLIGHT_TRANSCRIBE_TRANSLATE;
        }
        if options.no_partials {
            flags |= sys::SHARPLIGHT_LIVE_NO_PARTIALS;
        }
        let raw = sys::sharplight_live_transcription_options {
            struct_size: std::mem::size_of::<sys::sharplight_live_transcription_options>() as u32,
            flags,
            language: arena.opt(options.language.as_deref())?,
            prompt: arena.opt(options.prompt.as_deref())?,
            cancellation: session.cancellation.ptr,
            on_update: Some(update_trampoline),
            user_data: session.user_data(),
            update_interval_ms: options.update_interval_ms,
            max_pending_audio_ms: options.max_pending_audio_ms,
            agreement_passes: options.agreement_passes,
            reserved: 0,
        };
        let mut handle = ptr::null_mut();
        check(lib, |e| unsafe { lib.sharplight_live_transcription_start(self.ptr(), &raw, &mut handle, e) })?;
        *lock(&session.handle) = handle.cast();
        Ok(LiveTranscription { session })
    }

    /// Starts a spoken conversation on a speech-to-speech model (task "speech-to-speech": Moshi) or a chat model that hears recordings
    /// and speaks in its own voice (Qwen2.5-Omni, MiniCPM-o with their speech models); its events are read through
    /// [`SpeechConversation::events`] / [`SpeechConversation::poll`]. [`Status::InvalidState`] when the model holds a conversation already.
    pub fn converse(&self, options: &ConversationOptions) -> Result<SpeechConversation> {
        self.converse_raw(options, None)
    }

    /// Starts a spoken conversation whose text and audio go to `on_event`, called on an engine thread, one call at a time and in order,
    /// never after [`SpeechConversation::finish`] returned. A panic in it cancels the conversation and continues in `finish`.
    pub fn converse_with(
        &self,
        options: &ConversationOptions,
        on_event: impl FnMut(ConversationEvent) + Send + 'static,
    ) -> Result<SpeechConversation> {
        self.converse_raw(options, Some(Box::new(on_event)))
    }

    fn converse_raw(
        &self,
        options: &ConversationOptions,
        callback: Option<Box<dyn FnMut(ConversationEvent) + Send>>,
    ) -> Result<SpeechConversation> {
        let lib = self.lib();
        let session = Session::new(self, Kind::Conversation, options.cancellation.as_ref(), callback)?;
        let mut arena = Arena::default();
        let mut flags = 0;
        if options.seed.is_some() {
            flags |= sys::SHARPLIGHT_CONVERSATION_SEED;
        }
        if options.sampling.is_some() {
            flags |= sys::SHARPLIGHT_CONVERSATION_SAMPLING;
        }
        if options.no_listen_after {
            flags |= sys::SHARPLIGHT_CONVERSATION_NO_LISTEN_AFTER;
        }
        let s = options.sampling.unwrap_or_default();
        let raw = sys::sharplight_speech_conversation_options {
            struct_size: std::mem::size_of::<sys::sharplight_speech_conversation_options>() as u32,
            flags,
            voice: arena.opt(options.voice.as_deref())?,
            cancellation: session.cancellation.ptr,
            on_text: Some(conversation_text_trampoline),
            on_audio: Some(conversation_audio_trampoline),
            user_data: session.user_data(),
            seed: options.seed.unwrap_or(0),
            listen_after_ms: options.listen_after_ms,
            chunk_frames: options.chunk_frames,
            audio_temperature: s.audio_temperature,
            audio_top_k: s.audio_top_k,
            audio_top_p: s.audio_top_p,
            text_temperature: s.text_temperature,
            text_top_k: s.text_top_k,
            text_top_p: s.text_top_p,
        };
        let mut handle = ptr::null_mut();
        check(lib, |e| unsafe { lib.sharplight_speech_conversation_start(self.ptr(), &raw, &mut handle, e) })?;
        *lock(&session.handle) = handle.cast();
        Ok(SpeechConversation { session })
    }
}
