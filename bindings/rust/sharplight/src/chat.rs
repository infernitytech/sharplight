//! Chat requests: messages with text, image, audio and video parts, tools, JSON schemas, sampling, streaming (docs/c-api.md, "Chat requests").
use std::ffi::{c_char, c_void};
use std::path::Path;
use std::ptr;
use std::sync::mpsc;
use std::thread;

use sharplight_sys as sys;

use crate::error::{check, Error, Result, Status};
use crate::image::{raw_images, Image};
use crate::tasks::{Audio, AudioChunk};
use crate::util::{self, field, Arena, Owned, Panics};
use crate::{Cancellation, Model};

/// A function call: one an earlier assistant message made, or one of [`ChatResult::tool_calls`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ToolCall {
    /// The call's id, which the "tool" message with its result refers to.
    pub id: String,
    /// The function.
    pub name: String,
    /// Its arguments, a JSON object.
    pub arguments: String,
}

/// An image part's token budget level (OpenAI's `image_url.detail`; `SHARPLIGHT_IMAGE_DETAIL_*`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default)]
pub enum ImageDetail {
    /// The model's default budget ([`crate::ModelOptions::default_image_tokens`], else its bound).
    #[default]
    Auto,
    /// A small budget for a quick look (256 tokens).
    Low,
    /// The bound the model's vision encoder is compiled for ([`crate::ModelOptions::image_tokens`]).
    High,
}

/// One part of a message's content.
#[derive(Debug, Clone, PartialEq)]
pub enum Part {
    Text(String),
    /// An encoded picture (PNG, JPEG, WebP, ...) for a vision model; `format` a MIME type, `None` = detected. Its token budget is
    /// `max_tokens` (the most tokens it becomes: larger images are scaled down, capped by the model's bound; 1 ..= `i32::MAX`), else its
    /// `detail` level.
    Image {
        data: Vec<u8>,
        format: Option<String>,
        detail: ImageDetail,
        max_tokens: Option<u32>,
    },
    /// An encoded recording (WAV) for an audio model; `format` e.g. "wav", `None` = detected.
    Audio {
        data: Vec<u8>,
        format: Option<String>,
    },
    /// Decoded audio: interleaved float samples (-1..1).
    AudioSamples {
        samples: Vec<f32>,
        sample_rate: u32,
        channels: u32,
    },
    /// A video for models that take one (Qwen2.5-VL, Qwen2.5-Omni, ...): its decoded frames, of one size, in display order, sampled the
    /// way the model expects them (Qwen2.5-VL / Omni: 2 per second) at `fps` frames per second (> 0; their timestamps for the model),
    /// optionally with its audio track (heard by models that take audio in video). The library decodes no video files.
    Video {
        frames: Vec<Image>,
        fps: f64,
        audio: Option<Audio>,
    },
}

impl Part {
    /// A text part.
    pub fn text(text: impl Into<String>) -> Part {
        Part::Text(text.into())
    }

    /// An image part of an encoded picture's bytes (the format is detected), with the model's default token budget.
    pub fn image(data: impl Into<Vec<u8>>) -> Part {
        Part::Image { data: data.into(), format: None, detail: ImageDetail::Auto, max_tokens: None }
    }

    /// An image part from a file (its bytes; the format is detected).
    pub fn image_file(path: impl AsRef<Path>) -> std::io::Result<Part> {
        Ok(Part::image(std::fs::read(path)?))
    }

    /// This image part with a token budget level; other parts stay as they are.
    pub fn detail(mut self, level: ImageDetail) -> Part {
        if let Part::Image { detail, .. } = &mut self {
            *detail = level;
        }
        self
    }

    /// This image part scaled down to `tokens` tokens at most (wins over its detail level); other parts stay as they are.
    pub fn max_tokens(mut self, tokens: u32) -> Part {
        if let Part::Image { max_tokens, .. } = &mut self {
            *max_tokens = Some(tokens);
        }
        self
    }

    /// An audio part from a WAV file.
    pub fn audio_file(path: impl AsRef<Path>) -> std::io::Result<Part> {
        Ok(Part::Audio { data: std::fs::read(path)?, format: Some("wav".into()) })
    }

    /// A video part of decoded frames at `fps` frames per second, without an audio track.
    pub fn video(frames: impl IntoIterator<Item = Image>, fps: f64) -> Part {
        Part::Video { frames: frames.into_iter().collect(), fps, audio: None }
    }
}

/// One message of a conversation.
#[derive(Debug, Clone, PartialEq)]
pub struct Message {
    /// "system", "user", "assistant" or "tool".
    pub role: String,
    /// The text (`None` when `parts` hold the content, or for an assistant message with only tool calls).
    pub content: Option<String>,
    /// Content parts instead of `content`, in order.
    pub parts: Vec<Part>,
    /// Role "assistant": the calls it made (replayed history).
    pub tool_calls: Vec<ToolCall>,
    /// Role "tool": the id of the call whose result `content` is.
    pub tool_call_id: Option<String>,
    /// Optional author / function name.
    pub name: Option<String>,
    /// Role "assistant": its earlier reasoning, for templates that replay it.
    pub reasoning: Option<String>,
}

impl Message {
    /// A text message.
    pub fn new(role: impl Into<String>, content: impl Into<String>) -> Message {
        Message {
            role: role.into(),
            content: Some(content.into()),
            parts: Vec::new(),
            tool_calls: Vec::new(),
            tool_call_id: None,
            name: None,
            reasoning: None,
        }
    }

    pub fn system(content: impl Into<String>) -> Message {
        Message::new("system", content)
    }

    pub fn user(content: impl Into<String>) -> Message {
        Message::new("user", content)
    }

    pub fn assistant(content: impl Into<String>) -> Message {
        Message::new("assistant", content)
    }

    /// A message of `role` made of parts (text, images, audio).
    pub fn with_parts(role: impl Into<String>, parts: impl IntoIterator<Item = Part>) -> Message {
        Message { content: None, parts: parts.into_iter().collect(), ..Message::new(role, "") }
    }

    /// An assistant message that called tools (replayed history).
    pub fn assistant_calls(tool_calls: impl IntoIterator<Item = ToolCall>) -> Message {
        Message { content: None, tool_calls: tool_calls.into_iter().collect(), ..Message::new("assistant", "") }
    }

    /// The result of a tool call.
    pub fn tool(tool_call_id: impl Into<String>, content: impl Into<String>) -> Message {
        Message { tool_call_id: Some(tool_call_id.into()), ..Message::new("tool", content) }
    }
}

/// A function the model may call.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Tool {
    pub name: String,
    /// What it does, shown to the model.
    pub description: Option<String>,
    /// JSON schema object of its arguments.
    pub parameters: Option<String>,
    /// Enforce the call syntax and `parameters` with constrained decoding even when the model may answer instead.
    pub strict: bool,
}

impl Tool {
    /// A tool with a description and a JSON schema of its arguments.
    pub fn new(name: impl Into<String>, description: impl Into<String>, parameters: impl Into<String>) -> Tool {
        Tool { name: name.into(), description: Some(description.into()), parameters: Some(parameters.into()), strict: false }
    }
}

/// Whether and which tool the model must call.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub enum ToolChoice {
    /// The model decides (default).
    #[default]
    Auto,
    /// Tools are not offered.
    None,
    /// The model must call one of the tools.
    Required,
    /// The model must call this tool.
    Function(String),
}

/// A chat request (`sharplight_chat_request`): the messages and how to answer. The defaults sample from the model's distribution
/// (temperature 1) with at most 1024 new tokens.
#[derive(Debug, Clone)]
pub struct ChatRequest {
    messages: Vec<Message>,
    json_schema: Option<String>,
    json_object: bool,
    no_schema_hint: bool,
    thinking: bool,
    seed: Option<u64>,
    max_tokens: i32,
    temperature: f32,
    top_p: f32,
    top_k: i32,
    min_p: f32,
    repetition_penalty: f32,
    presence_penalty: f32,
    frequency_penalty: f32,
    timeout_ms: u32,
    tools: Vec<Tool>,
    tool_choice: ToolChoice,
    stop: Vec<String>,
    logit_bias: Vec<(i32, f32)>,
    voice: Option<String>,
    cancellation: Option<Cancellation>,
}

impl Default for ChatRequest {
    fn default() -> ChatRequest {
        ChatRequest {
            messages: Vec::new(),
            json_schema: None,
            json_object: false,
            no_schema_hint: false,
            thinking: false,
            seed: None,
            max_tokens: 0,
            temperature: 1.0,
            top_p: 1.0,
            top_k: 0,
            min_p: 0.0,
            repetition_penalty: 1.0,
            presence_penalty: 0.0,
            frequency_penalty: 0.0,
            timeout_ms: 0,
            tools: Vec::new(),
            tool_choice: ToolChoice::Auto,
            stop: Vec::new(),
            logit_bias: Vec::new(),
            voice: None,
            cancellation: None,
        }
    }
}

impl From<&str> for ChatRequest {
    fn from(text: &str) -> ChatRequest {
        ChatRequest::user(text)
    }
}

impl From<String> for ChatRequest {
    fn from(text: String) -> ChatRequest {
        ChatRequest::user(text)
    }
}

impl From<Vec<Message>> for ChatRequest {
    fn from(messages: Vec<Message>) -> ChatRequest {
        ChatRequest::new(messages)
    }
}

impl ChatRequest {
    /// A request with these messages.
    pub fn new(messages: impl IntoIterator<Item = Message>) -> ChatRequest {
        ChatRequest { messages: messages.into_iter().collect(), ..ChatRequest::default() }
    }

    /// One user message.
    pub fn user(text: impl Into<String>) -> ChatRequest {
        ChatRequest::new([Message::user(text)])
    }

    /// The messages.
    pub fn messages(&self) -> &[Message] {
        &self.messages
    }

    /// Appends a message.
    pub fn message(mut self, message: Message) -> Self {
        self.messages.push(message);
        self
    }

    /// A JSON schema the answer must match (constrained decoding).
    pub fn json_schema(mut self, schema: impl Into<String>) -> Self {
        self.json_schema = Some(schema.into());
        self
    }

    /// Without a schema: the answer is any JSON object.
    pub fn json_object(mut self, on: bool) -> Self {
        self.json_object = on;
        self
    }

    /// Do not append the JSON instruction to the system prompt (the grammar enforces the format anyway).
    pub fn no_schema_hint(mut self, on: bool) -> Self {
        self.no_schema_hint = on;
        self
    }

    /// Let a reasoning model think; its reasoning goes to [`ChatResult::reasoning`].
    pub fn thinking(mut self, on: bool) -> Self {
        self.thinking = on;
        self
    }

    /// Reproducible sampling.
    pub fn seed(mut self, seed: u64) -> Self {
        self.seed = Some(seed);
        self
    }

    /// Generated tokens at most; 0 = 1024.
    pub fn max_tokens(mut self, tokens: i32) -> Self {
        self.max_tokens = tokens;
        self
    }

    /// 0 = greedy; default 1.
    pub fn temperature(mut self, value: f32) -> Self {
        self.temperature = value;
        self
    }

    /// Nucleus sampling; 1 = off (default).
    pub fn top_p(mut self, value: f32) -> Self {
        self.top_p = value;
        self
    }

    /// 0 = off (default).
    pub fn top_k(mut self, value: i32) -> Self {
        self.top_k = value;
        self
    }

    /// 0 = off (default).
    pub fn min_p(mut self, value: f32) -> Self {
        self.min_p = value;
        self
    }

    /// 1 = off (default).
    pub fn repetition_penalty(mut self, value: f32) -> Self {
        self.repetition_penalty = value;
        self
    }

    /// OpenAI's presence penalty; 0 = off.
    pub fn presence_penalty(mut self, value: f32) -> Self {
        self.presence_penalty = value;
        self
    }

    /// OpenAI's frequency penalty; 0 = off.
    pub fn frequency_penalty(mut self, value: f32) -> Self {
        self.frequency_penalty = value;
        self
    }

    /// Queue wait plus generation; the answer so far comes back with [`FinishReason::Timeout`]. 0 = no limit.
    pub fn timeout_ms(mut self, ms: u32) -> Self {
        self.timeout_ms = ms;
        self
    }

    /// Adds a function the model may call; its calls come back in [`ChatResult::tool_calls`].
    pub fn tool(mut self, tool: Tool) -> Self {
        self.tools.push(tool);
        self
    }

    pub fn tool_choice(mut self, choice: ToolChoice) -> Self {
        self.tool_choice = choice;
        self
    }

    /// Generation ends where this string appears (not part of the text).
    pub fn stop(mut self, stop: impl Into<String>) -> Self {
        self.stop.push(stop.into());
        self
    }

    /// A bias added to one token's logit (-100 practically bans it, +100 practically forces it).
    pub fn logit_bias(mut self, token: i32, bias: f32) -> Self {
        self.logit_bias.push((token, bias));
        self
    }

    /// With a spoken answer ([`Model::chat_spoken`]): one of the model's voices.
    pub fn voice(mut self, voice: impl Into<String>) -> Self {
        self.voice = Some(voice.into());
        self
    }

    /// Cancels the request (ends it at once with [`Status::Cancelled`]).
    pub fn cancellation(mut self, cancellation: &Cancellation) -> Self {
        self.cancellation = Some(cancellation.clone());
        self
    }
}

/// Why the answer ended.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum FinishReason {
    /// The model ended its answer (or a stop string appeared).
    Stop,
    /// `max_tokens` or the context was reached.
    Length,
    /// The timeout ran out.
    Timeout,
    /// The model called tools.
    ToolCalls,
    Other(i32),
}

/// The answer to a chat request (or a warm-up).
#[derive(Debug, Clone, PartialEq)]
pub struct ChatResult {
    /// The answer (with a JSON schema, a JSON value matching it).
    pub text: String,
    /// The reasoning ([`ChatRequest::thinking`]).
    pub reasoning: Option<String>,
    pub finish_reason: FinishReason,
    /// The tool calls of the answer.
    pub tool_calls: Vec<ToolCall>,
    pub prompt_tokens: u32,
    /// Of the prompt, reused from the session's context.
    pub cached_tokens: u32,
    pub generated_tokens: u32,
    /// Waiting for a free slot.
    pub queue_ms: f64,
    /// Prompt processing.
    pub prefill_ms: f64,
    /// From the first generated token to the end.
    pub decode_ms: f64,
    pub total_ms: f64,
}

impl ChatResult {
    fn read(p: *const sys::sharplight_chat_result) -> ChatResult {
        type T = sys::sharplight_chat_result;
        let finish = field!(p, T, finish_reason);
        let stride = field!(p, T, tool_call_size);
        let count = if stride == 0 { 0 } else { field!(p, T, tool_call_count) };
        let calls = field!(p, T, tool_calls, ptr::null());
        // SAFETY: strings and the strided tool call array of the result.
        unsafe {
            ChatResult {
                text: util::string(field!(p, T, text, ptr::null())),
                reasoning: util::opt_string(field!(p, T, reasoning, ptr::null())),
                finish_reason: match finish as u32 {
                    sys::SHARPLIGHT_FINISH_STOP => FinishReason::Stop,
                    sys::SHARPLIGHT_FINISH_LENGTH => FinishReason::Length,
                    sys::SHARPLIGHT_FINISH_TIMEOUT => FinishReason::Timeout,
                    sys::SHARPLIGHT_FINISH_TOOL_CALLS => FinishReason::ToolCalls,
                    _ => FinishReason::Other(finish),
                },
                tool_calls: if calls.is_null() {
                    Vec::new()
                } else {
                    (0..count)
                        .map(|i| {
                            let c = sys::at(calls, stride, i);
                            ToolCall { id: util::string((*c).id), name: util::string((*c).name), arguments: util::string((*c).arguments) }
                        })
                        .collect()
                },
                prompt_tokens: field!(p, T, prompt_tokens),
                cached_tokens: field!(p, T, cached_tokens),
                generated_tokens: field!(p, T, generated_tokens),
                queue_ms: field!(p, T, queue_ms),
                prefill_ms: field!(p, T, prefill_ms),
                decode_ms: field!(p, T, decode_ms),
                total_ms: field!(p, T, total_ms),
            }
        }
    }
}

/// The C form of a request and everything it points to.
struct Marshalled {
    raw: sys::sharplight_chat_request,
    _arena: Arena,
    _messages: Vec<sys::sharplight_chat_message>,
    _parts: Vec<Vec<sys::sharplight_chat_part>>,
    // Boxed: the parts point to them while the list grows.
    #[allow(clippy::vec_box)]
    _videos: Vec<Box<sys::sharplight_chat_video>>,
    _frames: Vec<Vec<sys::sharplight_image>>,
    _calls: Vec<Vec<sys::sharplight_tool_call>>,
    _tools: Vec<sys::sharplight_tool>,
    _bias: Vec<sys::sharplight_logit_bias>,
}

/// `sharplight_chat_part.image_tokens` of an image part: its `max_tokens`, else its detail level.
fn image_budget(detail: ImageDetail, max_tokens: Option<u32>) -> Result<u32> {
    match (max_tokens, detail) {
        (Some(tokens), _) if tokens == 0 || tokens > i32::MAX as u32 => {
            Err(Error::new(Status::InvalidArgument, format!("an image part's max_tokens is a positive token count, not {tokens}")))
        }
        (Some(tokens), _) => Ok(tokens),
        (None, ImageDetail::Auto) => Ok(0),
        (None, ImageDetail::Low) => Ok(sys::SHARPLIGHT_IMAGE_DETAIL_LOW),
        (None, ImageDetail::High) => Ok(sys::SHARPLIGHT_IMAGE_DETAIL_HIGH),
    }
}

fn marshal(request: &ChatRequest) -> Result<Marshalled> {
    let mut arena = Arena::default();
    let mut parts_store = Vec::new();
    let mut calls_store = Vec::new();
    let mut videos = Vec::new();
    let mut frames_store = Vec::new();
    let mut messages = Vec::with_capacity(request.messages.len());
    for m in &request.messages {
        let mut parts = Vec::with_capacity(m.parts.len());
        for part in &m.parts {
            let mut raw = sys::sharplight_chat_part {
                type_: 0,
                channels: 0,
                text: ptr::null(),
                data: ptr::null(),
                data_size: 0,
                format: ptr::null(),
                samples: ptr::null(),
                frames: 0,
                sample_rate: 0,
                image_tokens: 0,
            };
            match part {
                Part::Text(text) => {
                    raw.type_ = sys::SHARPLIGHT_PART_TEXT;
                    raw.text = arena.str(text)?;
                }
                Part::Image { data, format, detail, max_tokens } => {
                    raw.image_tokens = image_budget(*detail, *max_tokens)?;
                    raw.type_ = sys::SHARPLIGHT_PART_IMAGE;
                    raw.data = data.as_ptr().cast();
                    raw.data_size = data.len();
                    raw.format = arena.opt(format.as_deref())?;
                }
                Part::Audio { data, format } => {
                    raw.type_ = sys::SHARPLIGHT_PART_AUDIO;
                    raw.data = data.as_ptr().cast();
                    raw.data_size = data.len();
                    raw.format = arena.opt(format.as_deref())?;
                }
                Part::AudioSamples { samples, sample_rate, channels } => {
                    if *channels == 0 {
                        return Err(Error::new(Status::InvalidArgument, "an audio part needs at least one channel"));
                    }
                    raw.type_ = sys::SHARPLIGHT_PART_AUDIO;
                    raw.samples = samples.as_ptr();
                    raw.frames = samples.len() / *channels as usize;
                    raw.channels = *channels;
                    raw.sample_rate = *sample_rate;
                }
                Part::Video { frames, fps, audio } => {
                    if frames.is_empty() {
                        return Err(Error::new(Status::InvalidArgument, "a video part needs frames"));
                    }
                    if !(*fps > 0.0 && fps.is_finite()) {
                        return Err(Error::new(Status::InvalidArgument, format!("a video part needs fps > 0, got {fps}")));
                    }
                    let images = raw_images(frames)?;
                    // Boxed: the part points to it, and the box stays put while the lists grow.
                    let video = Box::new(sys::sharplight_chat_video {
                        struct_size: std::mem::size_of::<sys::sharplight_chat_video>() as u32,
                        flags: 0,
                        frames: images.as_ptr(),
                        frame_count: images.len(),
                        frames_per_second: *fps,
                    });
                    raw.type_ = sys::SHARPLIGHT_PART_VIDEO;
                    raw.data = (&*video as *const sys::sharplight_chat_video).cast();
                    if let Some(a) = audio {
                        if a.channels == 0 {
                            return Err(Error::new(Status::InvalidArgument, "a video's audio track needs at least one channel"));
                        }
                        raw.samples = a.samples.as_ptr();
                        raw.frames = a.samples.len() / a.channels as usize;
                        raw.channels = a.channels;
                        raw.sample_rate = a.sample_rate;
                    }
                    videos.push(video);
                    frames_store.push(images);
                }
            }
            parts.push(raw);
        }
        let mut calls = Vec::with_capacity(m.tool_calls.len());
        for c in &m.tool_calls {
            calls.push(sys::sharplight_tool_call { id: arena.str(&c.id)?, name: arena.str(&c.name)?, arguments: arena.str(&c.arguments)? });
        }
        messages.push(sys::sharplight_chat_message {
            role: arena.str(&m.role)?,
            content: arena.opt(m.content.as_deref())?,
            parts: if parts.is_empty() { ptr::null() } else { parts.as_ptr() },
            part_count: parts.len(),
            tool_calls: if calls.is_empty() { ptr::null() } else { calls.as_ptr() },
            tool_call_count: calls.len(),
            tool_call_id: arena.opt(m.tool_call_id.as_deref())?,
            name: arena.opt(m.name.as_deref())?,
            reasoning: arena.opt(m.reasoning.as_deref())?,
        });
        parts_store.push(parts);
        calls_store.push(calls);
    }
    let mut tools = Vec::with_capacity(request.tools.len());
    for t in &request.tools {
        tools.push(sys::sharplight_tool {
            name: arena.str(&t.name)?,
            description: arena.opt(t.description.as_deref())?,
            parameters: arena.opt(t.parameters.as_deref())?,
            flags: if t.strict { sys::SHARPLIGHT_TOOL_STRICT } else { 0 },
            reserved: 0,
        });
    }
    let bias: Vec<_> = request.logit_bias.iter().map(|&(token, bias)| sys::sharplight_logit_bias { token, bias }).collect();
    let (tool_choice, tool_choice_function) = match &request.tool_choice {
        ToolChoice::Auto => (sys::SHARPLIGHT_TOOL_CHOICE_AUTO, ptr::null()),
        ToolChoice::None => (sys::SHARPLIGHT_TOOL_CHOICE_NONE, ptr::null()),
        ToolChoice::Required => (sys::SHARPLIGHT_TOOL_CHOICE_REQUIRED, ptr::null()),
        ToolChoice::Function(name) => (sys::SHARPLIGHT_TOOL_CHOICE_FUNCTION, arena.str(name)?),
    };
    let mut flags = 0;
    if request.seed.is_some() {
        flags |= sys::SHARPLIGHT_CHAT_SEED;
    }
    if request.json_object {
        flags |= sys::SHARPLIGHT_CHAT_JSON_OBJECT;
    }
    if request.no_schema_hint {
        flags |= sys::SHARPLIGHT_CHAT_NO_SCHEMA_HINT;
    }
    if request.thinking {
        flags |= sys::SHARPLIGHT_CHAT_THINKING;
    }
    let raw = sys::sharplight_chat_request {
        struct_size: std::mem::size_of::<sys::sharplight_chat_request>() as u32,
        flags,
        messages: messages.as_ptr(),
        message_count: messages.len(),
        json_schema: arena.opt(request.json_schema.as_deref())?,
        seed: request.seed.unwrap_or(0),
        cancellation: request.cancellation.as_ref().map_or(ptr::null_mut(), |c| c.ptr),
        on_text: None,
        user_data: ptr::null_mut(),
        max_tokens: request.max_tokens,
        temperature: request.temperature,
        top_p: request.top_p,
        top_k: request.top_k,
        min_p: request.min_p,
        repetition_penalty: request.repetition_penalty,
        timeout_ms: request.timeout_ms,
        message_size: std::mem::size_of::<sys::sharplight_chat_message>() as u32,
        tools: if tools.is_empty() { ptr::null() } else { tools.as_ptr() },
        tool_count: tools.len(),
        tool_choice,
        stop_count: request.stop.len() as u32,
        tool_choice_function,
        stop: arena.strs(&request.stop)?,
        presence_penalty: request.presence_penalty,
        frequency_penalty: request.frequency_penalty,
        logit_bias: if bias.is_empty() { ptr::null() } else { bias.as_ptr() },
        logit_bias_count: bias.len(),
        on_audio: None,
        voice: arena.opt(request.voice.as_deref())?,
    };
    Ok(Marshalled {
        raw,
        _arena: arena,
        _messages: messages,
        _parts: parts_store,
        _videos: videos,
        _frames: frames_store,
        _calls: calls_store,
        _tools: tools,
        _bias: bias,
    })
}

struct ChatSink<'a> {
    on_text: Option<&'a mut dyn FnMut(&str)>,
    on_audio: Option<&'a mut dyn FnMut(&AudioChunk<'_>)>,
    panics: Panics,
}

unsafe extern "C" fn text_trampoline(user_data: *mut c_void, text: *const c_char) {
    let sink = &mut *(user_data as *mut ChatSink);
    let ChatSink { on_text, panics, .. } = sink;
    if let Some(f) = on_text.as_mut() {
        let text = util::string(text);
        panics.guard(|| f(&text));
    }
}

pub(crate) unsafe extern "C" fn audio_trampoline_for<S: AudioSink>(user_data: *mut c_void, chunk: *const sys::sharplight_audio_chunk) {
    let sink = &mut *(user_data as *mut S);
    let chunk = AudioChunk::read(chunk);
    sink.audio(&chunk);
}

/// A callback context that takes audio chunks (chat and speech synthesis).
pub(crate) trait AudioSink {
    fn audio(&mut self, chunk: &AudioChunk<'_>);
}

impl AudioSink for ChatSink<'_> {
    fn audio(&mut self, chunk: &AudioChunk<'_>) {
        let ChatSink { on_audio, panics, .. } = self;
        if let Some(f) = on_audio.as_mut() {
            panics.guard(|| f(chunk));
        }
    }
}

impl Model {
    fn chat_raw<'a>(
        &self,
        request: &ChatRequest,
        on_text: Option<&'a mut (dyn FnMut(&str) + 'a)>,
        on_audio: Option<&'a mut (dyn FnMut(&AudioChunk<'_>) + 'a)>,
        warm_up: bool,
    ) -> Result<ChatResult> {
        let lib = self.lib();
        let mut m = marshal(request)?;
        let mut sink = ChatSink { on_text, on_audio, panics: Panics::default() };
        if sink.on_text.is_some() {
            m.raw.on_text = Some(text_trampoline);
        }
        if sink.on_audio.is_some() {
            m.raw.on_audio = Some(audio_trampoline_for::<ChatSink>);
        }
        m.raw.user_data = &mut sink as *mut ChatSink as *mut c_void;
        let mut result = ptr::null_mut();
        let status = check(lib, |e| unsafe {
            if warm_up {
                lib.sharplight_model_warm_up(self.ptr(), &m.raw, &mut result, e)
            } else {
                lib.sharplight_model_chat(self.ptr(), &m.raw, &mut result, e)
            }
        });
        sink.panics.resume();
        status?;
        let r = Owned::new(lib, result)?;
        Ok(ChatResult::read(r.ptr))
    }

    /// Answers a chat request on the loaded model; blocks until the answer is complete.
    pub fn chat(&self, request: &ChatRequest) -> Result<ChatResult> {
        self.chat_raw(request, None, None, false)
    }

    /// Answers a chat request, passing the pieces of the text to `on_text` as they are generated (on this thread). A panic in the
    /// callback stops further calls and continues once the request is done.
    pub fn chat_with(&self, request: &ChatRequest, mut on_text: impl FnMut(&str)) -> Result<ChatResult> {
        self.chat_raw(request, Some(&mut on_text), None, false)
    }

    /// Answers with text and speech in the model's own voice (MiniCPM-o, Qwen2.5-Omni with their speech models): the audio comes to
    /// `on_audio` between the text pieces; mono at the voice's rate.
    pub fn chat_spoken(
        &self,
        request: &ChatRequest,
        mut on_text: impl FnMut(&str),
        mut on_audio: impl FnMut(&AudioChunk<'_>),
    ) -> Result<ChatResult> {
        self.chat_raw(request, Some(&mut on_text), Some(&mut on_audio), false)
    }

    /// Prefills the prompt prefix requests starting with these messages share (the system message, the schema's instruction), so later
    /// requests reuse it ([`ChatResult::cached_tokens`]).
    pub fn warm_up(&self, prefix: &ChatRequest) -> Result<ChatResult> {
        self.chat_raw(prefix, None, None, true)
    }

    /// Answers a chat request on another thread and yields the pieces of the text as they come. Dropping the stream before its end
    /// cancels the request. The stream cancels through its own [`ChatStream::cancellation`] (a cancellation of the request is replaced).
    pub fn stream(&self, request: impl Into<ChatRequest>) -> Result<ChatStream> {
        let cancellation = Cancellation::new()?;
        let mut request = request.into();
        request.cancellation = Some(cancellation.clone());
        let (sender, receiver) = mpsc::channel();
        let model = self.clone();
        let stop = cancellation.clone();
        let handle = thread::Builder::new()
            .name("sharplight-chat-stream".into())
            .spawn(move || {
                let pieces = sender.clone();
                let result = model.chat_with(&request, |piece| {
                    if pieces.send(StreamEvent::Text(piece.to_owned())).is_err() {
                        stop.cancel();
                    }
                });
                let _ = sender.send(StreamEvent::Done(result));
            })
            .map_err(|e| Error::new(Status::Internal, format!("cannot start the stream's thread: {e}")))?;
        Ok(ChatStream { receiver, handle: Some(handle), cancellation, result: None, done: false })
    }
}

enum StreamEvent {
    Text(String),
    Done(Result<ChatResult>),
}

/// The pieces of an answer as they are generated ([`Model::stream`]): an iterator of `Result<String>` that ends with the answer; a
/// failed request yields its error last. [`ChatStream::result`] then holds the whole result.
pub struct ChatStream {
    receiver: mpsc::Receiver<StreamEvent>,
    handle: Option<thread::JoinHandle<()>>,
    cancellation: Cancellation,
    result: Option<ChatResult>,
    done: bool,
}

impl ChatStream {
    /// The whole result, once the iterator has ended without an error.
    pub fn result(&self) -> Option<&ChatResult> {
        self.result.as_ref()
    }

    /// Reads the rest of the stream and returns the whole result.
    pub fn finish(mut self) -> Result<ChatResult> {
        for piece in self.by_ref() {
            piece?;
        }
        self.result.take().ok_or_else(|| Error::new(Status::Internal, "the stream ended without a result"))
    }

    /// Cancels the request from anywhere (the iterator then yields a [`Status::Cancelled`] error).
    pub fn cancellation(&self) -> &Cancellation {
        &self.cancellation
    }
}

impl Iterator for ChatStream {
    type Item = Result<String>;

    fn next(&mut self) -> Option<Result<String>> {
        if self.done {
            return None;
        }
        match self.receiver.recv() {
            Ok(StreamEvent::Text(piece)) => Some(Ok(piece)),
            Ok(StreamEvent::Done(result)) => {
                self.done = true;
                match result {
                    Ok(result) => {
                        self.result = Some(result);
                        None
                    }
                    Err(e) => Some(Err(e)),
                }
            }
            Err(_) => {
                self.done = true;
                Some(Err(Error::new(Status::Internal, "the stream's thread ended without a result")))
            }
        }
    }
}

impl Drop for ChatStream {
    fn drop(&mut self) {
        if !self.done {
            self.cancellation.cancel();
        }
        if let Some(handle) = self.handle.take() {
            let _ = handle.join();
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn image_parts_carry_their_token_budget() {
        let png = || Part::image(vec![1u8, 2, 3]);
        let parts = [
            png(),
            png().detail(ImageDetail::Low),
            png().detail(ImageDetail::High),
            png().max_tokens(300),
            png().detail(ImageDetail::Low).max_tokens(300), // max_tokens wins
            Part::text("no image").detail(ImageDetail::Low).max_tokens(300),
        ];
        let request = ChatRequest::new([Message::with_parts("user", parts)]);
        let marshalled = marshal(&request).unwrap();
        let budgets: Vec<u32> = marshalled._parts[0].iter().map(|p| p.image_tokens).collect();
        assert_eq!(budgets, [0, sys::SHARPLIGHT_IMAGE_DETAIL_LOW, sys::SHARPLIGHT_IMAGE_DETAIL_HIGH, 300, 300, 0]);
        assert_eq!((sys::SHARPLIGHT_IMAGE_DETAIL_LOW, sys::SHARPLIGHT_IMAGE_DETAIL_HIGH), (0xFFFF_FFFE, 0xFFFF_FFFF));
    }

    #[test]
    fn an_image_budget_outside_the_token_counts_is_refused() {
        for tokens in [0, i32::MAX as u32 + 1, sys::SHARPLIGHT_IMAGE_DETAIL_HIGH] {
            let request = ChatRequest::new([Message::with_parts("user", [Part::image(vec![1u8]).max_tokens(tokens)])]);
            assert_eq!(marshal(&request).err().map(|e| e.status()), Some(Status::InvalidArgument));
        }
    }
}
