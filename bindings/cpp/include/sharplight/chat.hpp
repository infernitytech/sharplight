// Sharplight C++ bindings: chat requests and results (docs/c-api.md, "Chat requests").
#pragma once

#include "engine.hpp"
#include "image.hpp"

#include <cstdint>
#include <fstream>
#include <iterator>
#include <optional>
#include <string>
#include <vector>

namespace sharplight {

/// Audio: interleaved float samples (-1..1).
struct Audio {
    std::vector<float> samples;
    uint32_t sample_rate = 0;
    uint32_t channels = 1;

    /// Frames (samples per channel).
    size_t frames() const noexcept { return channels == 0 ? 0 : samples.size() / channels; }

    /// Length in milliseconds.
    double duration_ms() const noexcept { return sample_rate == 0 ? 0.0 : 1000.0 * static_cast<double>(frames()) / sample_rate; }
};

/// A piece of generated audio, borrowed: valid during the callback only (sharplight_audio_chunk).
struct AudioChunk {
    const float *samples = nullptr;
    size_t frames = 0;
    uint32_t channels = 1;
    uint32_t sample_rate = 0;
    /// From the start of the speech.
    double start_ms = 0;

    /// The samples as a copy.
    std::vector<float> copy() const { return detail::copy(samples, frames * channels); }
};

/// Receives the answer's text as it is generated (borrowed: valid during the call). Runs on the calling thread.
using TextCallback = std::function<void(std::string_view)>;

/// Receives generated audio as it comes. Runs on the calling thread.
using AudioCallback = std::function<void(const AudioChunk &)>;

/// Reads a whole file (images and recordings for chat parts).
inline std::vector<uint8_t> read_file(const std::string &path) {
    std::ifstream in(path, std::ios::binary);
    if (!in) {
        throw Error(Status::file, "cannot read " + path);
    }
    return std::vector<uint8_t>(std::istreambuf_iterator<char>(in), std::istreambuf_iterator<char>());
}

/// Kinds of message parts (sharplight_chat_part_type).
enum class PartType : uint32_t {
    text = SHARPLIGHT_PART_TEXT,
    image = SHARPLIGHT_PART_IMAGE,
    audio = SHARPLIGHT_PART_AUDIO,
    video = SHARPLIGHT_PART_VIDEO,
};

/// An image part's token budget level (OpenAI's image_url.detail; SHARPLIGHT_IMAGE_DETAIL_*).
enum class ImageDetail : uint32_t {
    /// The model's default budget (ModelOptions::default_image_tokens, else its bound).
    automatic = 0,
    /// A small budget for a quick look (256 tokens).
    low = SHARPLIGHT_IMAGE_DETAIL_LOW,
    /// The bound the model's vision encoder is compiled for (ModelOptions::image_tokens).
    high = SHARPLIGHT_IMAGE_DETAIL_HIGH,
};

/// One part of a message's content: text, an encoded image, audio (an encoded recording or samples) or a video (decoded frames, optionally
/// with its audio track) (sharplight_chat_part).
struct ChatPart {
    PartType type = PartType::text;
    std::string text;
    /// Image / encoded audio: the file's bytes.
    std::vector<uint8_t> data;
    /// Of `data`: a MIME type ("image/png", "audio/wav") or "wav"; nullopt = detected.
    std::optional<std::string> format;
    /// Audio as samples instead of `data`; a video part's audio track (empty = none).
    Audio audio_samples;
    /// Video: the decoded frames, all of one size, in display order, sampled the way the model expects (e.g. 2 per second for Qwen2.5-VL /
    /// Omni; video files are not decoded by the library).
    std::vector<Image> frames;
    /// Video: the rate of `frames` (> 0), their timestamps for the model.
    double frames_per_second = 0;
    /// Video: do not let the model hear `audio_samples`.
    bool no_audio = false;
    /// Image: its token budget level; `max_tokens` wins when set.
    ImageDetail detail = ImageDetail::automatic;
    /// Image: the most tokens it becomes (larger images are scaled down; capped by the model's bound); 0 = `detail` decides.
    int32_t max_tokens = 0;

    static ChatPart from_text(std::string text) {
        ChatPart part;
        part.type = PartType::text;
        part.text = std::move(text);
        return part;
    }

    /// An encoded picture (PNG, JPEG, WebP, ...); needs a vision model.
    static ChatPart image(std::vector<uint8_t> bytes, std::optional<std::string> format = std::nullopt) {
        ChatPart part;
        part.type = PartType::image;
        part.data = std::move(bytes);
        part.format = std::move(format);
        return part;
    }

    /// A picture file.
    static ChatPart image_file(const std::string &path) { return image(read_file(path)); }

    /// This image part with a token budget level.
    ChatPart with_detail(ImageDetail level) && {
        detail = level;
        return std::move(*this);
    }

    /// This image part scaled down to `tokens` tokens at most (> 0).
    ChatPart with_max_tokens(int32_t tokens) && {
        max_tokens = tokens;
        return std::move(*this);
    }

    /// An encoded recording (WAV); needs an audio model.
    static ChatPart audio(std::vector<uint8_t> bytes, std::optional<std::string> format = std::string("wav")) {
        ChatPart part;
        part.type = PartType::audio;
        part.data = std::move(bytes);
        part.format = std::move(format);
        return part;
    }

    /// A WAV file.
    static ChatPart audio_file(const std::string &path) { return audio(read_file(path)); }

    /// Decoded audio samples.
    static ChatPart audio(Audio samples) {
        ChatPart part;
        part.type = PartType::audio;
        part.audio_samples = std::move(samples);
        return part;
    }

    /// A video of decoded frames at `frames_per_second`, optionally with its audio track (heard by models that take audio in video);
    /// needs a model that takes video (Qwen2.5-VL, Qwen2.5-Omni, ...).
    static ChatPart video(std::vector<Image> frames, double frames_per_second, Audio track = {}) {
        ChatPart part;
        part.type = PartType::video;
        part.frames = std::move(frames);
        part.frames_per_second = frames_per_second;
        part.audio_samples = std::move(track);
        return part;
    }
};

/// A tool call the model made, or one replayed in an assistant message (sharplight_tool_call).
struct ToolCall {
    std::string id;
    std::string name;
    /// Its arguments, a JSON object.
    std::string arguments;
};

/// One message of a conversation (sharplight_chat_message).
struct ChatMessage {
    /// "system", "user", "assistant", "tool".
    std::string role;
    /// The text; nullopt when `parts` holds the content, or for an assistant message with only tool calls.
    std::optional<std::string> content;
    std::vector<ChatPart> parts;
    /// Role "assistant": the calls it made.
    std::vector<ToolCall> tool_calls;
    /// Role "tool": the id of the call whose result `content` is.
    std::optional<std::string> tool_call_id;
    std::optional<std::string> name;
    /// Role "assistant": its earlier reasoning, for templates that replay it.
    std::optional<std::string> reasoning;

    ChatMessage() = default;
    ChatMessage(std::string role_, std::string content_) : role(std::move(role_)), content(std::move(content_)) {}

    static ChatMessage system(std::string content) { return ChatMessage("system", std::move(content)); }
    static ChatMessage user(std::string content) { return ChatMessage("user", std::move(content)); }
    static ChatMessage assistant(std::string content) { return ChatMessage("assistant", std::move(content)); }

    /// A message of parts (text, images, audio).
    static ChatMessage with_parts(std::string role, std::vector<ChatPart> parts) {
        ChatMessage message;
        message.role = std::move(role);
        message.parts = std::move(parts);
        return message;
    }

    /// An assistant message that made tool calls (replayed history).
    static ChatMessage assistant_calls(std::vector<ToolCall> calls) {
        ChatMessage message;
        message.role = "assistant";
        message.tool_calls = std::move(calls);
        return message;
    }

    /// The result of a tool call.
    static ChatMessage tool(std::string tool_call_id, std::string content) {
        ChatMessage message("tool", std::move(content));
        message.tool_call_id = std::move(tool_call_id);
        return message;
    }
};

/// A function the model may call (sharplight_tool).
struct Tool {
    std::string name;
    std::optional<std::string> description;
    /// JSON schema object of its arguments.
    std::optional<std::string> parameters;
    /// Enforce the call syntax and `parameters` with constrained decoding.
    bool strict = false;

    Tool() = default;
    Tool(std::string name_, std::string description_, std::string parameters_)
        : name(std::move(name_)), description(std::move(description_)), parameters(std::move(parameters_)) {}
};

/// Whether and which tool the model must call (sharplight_tool_choice).
struct ToolChoice {
    enum class Kind : uint32_t {
        automatic = SHARPLIGHT_TOOL_CHOICE_AUTO,
        none = SHARPLIGHT_TOOL_CHOICE_NONE,
        required = SHARPLIGHT_TOOL_CHOICE_REQUIRED,
        function = SHARPLIGHT_TOOL_CHOICE_FUNCTION,
    };

    Kind kind = Kind::automatic;
    /// Kind::function: the tool's name.
    std::string function;

    static ToolChoice automatic() { return {}; }
    static ToolChoice none() { return {Kind::none, {}}; }
    static ToolChoice required() { return {Kind::required, {}}; }
    static ToolChoice named(std::string name) { return {Kind::function, std::move(name)}; }
};

/// A bias added to one token's logit before sampling.
struct LogitBias {
    int32_t token = 0;
    float bias = 0;
};

/// A chat request (sharplight_chat_request). The defaults are the C API's: temperature 1, no top-p / top-k, 1024 tokens at most.
struct ChatRequest {
    std::vector<ChatMessage> messages;
    /// A JSON schema the answer must match (constrained decoding).
    std::optional<std::string> json_schema;
    /// Without json_schema: the answer is any JSON object.
    bool json_object = false;
    /// Do not append the JSON instruction to the system prompt.
    bool no_schema_hint = false;
    /// Let a reasoning model think; its reasoning goes to ChatResult::reasoning.
    bool thinking = false;
    /// Reproducible sampling.
    std::optional<uint64_t> seed;
    /// Generated tokens at most; 0 = 1024.
    int32_t max_tokens = 0;
    float temperature = 1.0f;
    float top_p = 1.0f;
    int32_t top_k = 0;
    float min_p = 0.0f;
    float repetition_penalty = 1.0f;
    float presence_penalty = 0.0f;
    float frequency_penalty = 0.0f;
    std::vector<LogitBias> logit_bias;
    /// Generation ends where one of these appears.
    std::vector<std::string> stop;
    /// Queue wait plus generation; 0 = no limit (the answer so far comes back with FinishReason::timeout).
    uint32_t timeout_ms = 0;
    std::vector<Tool> tools;
    ToolChoice tool_choice;
    /// Spoken answers (Model::chat_spoken): one of the model's voices; nullopt = its default.
    std::optional<std::string> voice;
    std::optional<Cancellation> cancellation;

    ChatRequest() = default;
    explicit ChatRequest(std::vector<ChatMessage> messages_) : messages(std::move(messages_)) {}

    /// One user message.
    static ChatRequest user(std::string text) { return ChatRequest({ChatMessage::user(std::move(text))}); }
};

/// Why an answer ended (sharplight_finish_reason).
enum class FinishReason : int32_t {
    stop = SHARPLIGHT_FINISH_STOP,
    length = SHARPLIGHT_FINISH_LENGTH,
    timeout = SHARPLIGHT_FINISH_TIMEOUT,
    tool_calls = SHARPLIGHT_FINISH_TOOL_CALLS,
};

/// An answer (sharplight_chat_result).
struct ChatResult {
    FinishReason finish_reason = FinishReason::stop;
    std::string text;
    std::optional<std::string> reasoning;
    std::vector<ToolCall> tool_calls;
    uint32_t prompt_tokens = 0;
    uint32_t cached_tokens = 0;
    uint32_t generated_tokens = 0;
    double queue_ms = 0;
    double prefill_ms = 0;
    double decode_ms = 0;
    double total_ms = 0;
};

namespace detail {

/// The C form of a ChatRequest; points into the request, which must outlive it.
class ChatCall {
public:
    explicit ChatCall(const ChatRequest &request) {
        // Reserve first: the messages point into these vectors.
        size_t part_total = 0;
        size_t call_total = 0;
        size_t video_total = 0;
        size_t frame_total = 0;
        for (const ChatMessage &message : request.messages) {
            part_total += message.parts.size();
            call_total += message.tool_calls.size();
            for (const ChatPart &p : message.parts) {
                if (p.type == PartType::video) {
                    ++video_total;
                    frame_total += p.frames.size();
                }
            }
        }
        parts_.reserve(part_total);
        videos_.reserve(video_total);
        frames_.reserve(frame_total);
        calls_.reserve(call_total);
        messages_.reserve(request.messages.size());
        for (const ChatMessage &m : request.messages) {
            sharplight_chat_message raw{};
            raw.role = arg(m.role, "role");
            raw.content = arg(m.content, "message");
            size_t first_part = parts_.size();
            for (const ChatPart &p : m.parts) {
                parts_.push_back(part(p));
            }
            raw.parts = m.parts.empty() ? nullptr : parts_.data() + first_part;
            raw.part_count = m.parts.size();
            size_t first_call = calls_.size();
            for (const ToolCall &c : m.tool_calls) {
                calls_.push_back({arg(c.id, "tool call id"), arg(c.name, "tool name"), arg(c.arguments, "tool arguments")});
            }
            raw.tool_calls = m.tool_calls.empty() ? nullptr : calls_.data() + first_call;
            raw.tool_call_count = m.tool_calls.size();
            raw.tool_call_id = arg(m.tool_call_id, "tool call id");
            raw.name = arg(m.name, "name");
            raw.reasoning = arg(m.reasoning, "reasoning");
            messages_.push_back(raw);
        }
        tools_.reserve(request.tools.size());
        for (const Tool &t : request.tools) {
            sharplight_tool raw{};
            raw.name = arg(t.name, "tool name");
            raw.description = arg(t.description, "tool description");
            raw.parameters = arg(t.parameters, "tool parameters");
            raw.flags = detail::flag(t.strict, SHARPLIGHT_TOOL_STRICT);
            tools_.push_back(raw);
        }
        stop_ = args(request.stop, "stop string");
        bias_.reserve(request.logit_bias.size());
        for (const LogitBias &b : request.logit_bias) {
            bias_.push_back({b.token, b.bias});
        }

        raw_ = SHARPLIGHT_CHAT_REQUEST_INIT;
        raw_.flags = detail::flag(request.seed.has_value(), SHARPLIGHT_CHAT_SEED) | detail::flag(request.json_object, SHARPLIGHT_CHAT_JSON_OBJECT) |
                     detail::flag(request.no_schema_hint, SHARPLIGHT_CHAT_NO_SCHEMA_HINT) | detail::flag(request.thinking, SHARPLIGHT_CHAT_THINKING);
        raw_.messages = data_or_null(messages_);
        raw_.message_count = messages_.size();
        raw_.json_schema = arg(request.json_schema, "JSON schema");
        raw_.seed = request.seed.value_or(0);
        raw_.cancellation = handle(request.cancellation);
        raw_.max_tokens = request.max_tokens;
        raw_.temperature = request.temperature;
        raw_.top_p = request.top_p;
        raw_.top_k = request.top_k;
        raw_.min_p = request.min_p;
        raw_.repetition_penalty = request.repetition_penalty;
        raw_.timeout_ms = request.timeout_ms;
        raw_.tools = data_or_null(tools_);
        raw_.tool_count = tools_.size();
        raw_.tool_choice = static_cast<sharplight_tool_choice>(request.tool_choice.kind);
        raw_.tool_choice_function = request.tool_choice.kind == ToolChoice::Kind::function
                                        ? arg(request.tool_choice.function, "tool choice")
                                        : nullptr;
        raw_.stop = data_or_null(stop_);
        raw_.stop_count = static_cast<uint32_t>(stop_.size());
        raw_.presence_penalty = request.presence_penalty;
        raw_.frequency_penalty = request.frequency_penalty;
        raw_.logit_bias = data_or_null(bias_);
        raw_.logit_bias_count = bias_.size();
        raw_.voice = arg(request.voice, "voice");
    }

    ChatCall(const ChatCall &) = delete;
    ChatCall &operator=(const ChatCall &) = delete;

    sharplight_chat_request &raw() noexcept { return raw_; }

private:
    sharplight_chat_part part(const ChatPart &p) {
        sharplight_chat_part raw{};
        raw.type = static_cast<sharplight_chat_part_type>(p.type);
        switch (p.type) {
        case PartType::text:
            raw.text = arg(p.text, "text part");
            break;
        case PartType::image:
            if (p.max_tokens < 0) {
                throw Error(Status::invalid_argument, "an image part's max_tokens must not be negative");
            }
            raw.image_tokens = p.max_tokens > 0 ? static_cast<uint32_t>(p.max_tokens) : static_cast<uint32_t>(p.detail);
            [[fallthrough]];
        case PartType::audio:
            if (!p.data.empty()) {
                raw.data = p.data.data();
                raw.data_size = p.data.size();
                raw.format = arg(p.format, "part format");
            } else if (p.type == PartType::audio) { // an image without data keeps the sample fields 0
                raw.samples = data_or_null(p.audio_samples.samples);
                raw.frames = p.audio_samples.frames();
                raw.channels = p.audio_samples.channels;
                raw.sample_rate = p.audio_samples.sample_rate;
            }
            break;
        case PartType::video: {
            size_t first = frames_.size();
            for (const Image &frame : p.frames) {
                frames_.push_back(image_arg(frame, "video frame"));
            }
            sharplight_chat_video video = SHARPLIGHT_CHAT_VIDEO_INIT;
            video.flags = detail::flag(p.no_audio, SHARPLIGHT_VIDEO_NO_AUDIO);
            video.frames = p.frames.empty() ? nullptr : frames_.data() + first;
            video.frame_count = p.frames.size();
            video.frames_per_second = p.frames_per_second;
            videos_.push_back(video);
            raw.data = &videos_.back();
            raw.data_size = 0;
            if (!p.audio_samples.samples.empty()) { // fields a part does not use must be 0
                raw.samples = p.audio_samples.samples.data();
                raw.frames = p.audio_samples.frames();
                raw.channels = p.audio_samples.channels;
                raw.sample_rate = p.audio_samples.sample_rate;
            }
            break;
        }
        }
        return raw;
    }

    std::vector<sharplight_chat_message> messages_;
    std::vector<sharplight_chat_part> parts_;
    std::vector<sharplight_chat_video> videos_;
    std::vector<sharplight_image> frames_;
    std::vector<sharplight_tool_call> calls_;
    std::vector<sharplight_tool> tools_;
    std::vector<const char *> stop_;
    std::vector<sharplight_logit_bias> bias_;
    sharplight_chat_request raw_{};
};

inline ChatResult chat_result(const sharplight_chat_result *r) {
    ChatResult out;
    out.finish_reason = static_cast<FinishReason>(r->finish_reason);
    out.queue_ms = r->queue_ms;
    out.prefill_ms = r->prefill_ms;
    out.decode_ms = r->decode_ms;
    out.total_ms = r->total_ms;
    out.text = str(r->text);
    out.reasoning = opt(r->reasoning);
    out.prompt_tokens = r->prompt_tokens;
    out.cached_tokens = r->cached_tokens;
    out.generated_tokens = r->generated_tokens;
    uint32_t stride = field(r, &sharplight_chat_result::tool_call_size);
    size_t count = field(r, &sharplight_chat_result::tool_call_count);
    const sharplight_tool_call *calls = field(r, &sharplight_chat_result::tool_calls);
    if (stride != 0 && calls != nullptr) {
        for (size_t i = 0; i < count; ++i) {
            const sharplight_tool_call *c = at(calls, stride, i);
            out.tool_calls.push_back({str(c->id), str(c->name), str(c->arguments)});
        }
    }
    return out;
}

inline AudioChunk audio_chunk(const sharplight_audio_chunk *chunk) {
    AudioChunk out;
    out.samples = chunk->samples;
    out.frames = chunk->frames;
    out.channels = chunk->channels;
    out.start_ms = chunk->start_ms;
    out.sample_rate = field(chunk, &sharplight_audio_chunk::sample_rate);
    return out;
}

struct StreamSink {
    const TextCallback *on_text = nullptr;
    const AudioCallback *on_audio = nullptr;
    CallbackGuard guard;
};

inline void SHARPLIGHT_CALL text_trampoline(void *user_data, const char *text) {
    auto *sink = static_cast<StreamSink *>(user_data);
    sink->guard.run([&] { (*sink->on_text)(text != nullptr ? std::string_view(text) : std::string_view()); });
}

inline void SHARPLIGHT_CALL audio_trampoline(void *user_data, const sharplight_audio_chunk *chunk) {
    auto *sink = static_cast<StreamSink *>(user_data);
    sink->guard.run([&] { (*sink->on_audio)(audio_chunk(chunk)); });
}

} // namespace detail

} // namespace sharplight
