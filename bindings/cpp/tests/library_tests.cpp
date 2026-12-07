// Tests of the C++ bindings against the real library (docs/cpp.md, "Development and tests"). Models (each test skips without its file):
//
//   SHARPLIGHT_TEST_CHAT_MODEL        a small GGUF chat model (default ~/models/gguf/SmolLM2-135M/SmolLM2-135M.Q8_0.gguf); also used as a
//                                     decoder embedder and reranker
//   SHARPLIGHT_TEST_SPEECH_MODEL      a speech recognition GGUF (default ~/models/whisper-gguf/handy-computer/whisper-tiny-Q8_0.gguf)
//   SHARPLIGHT_TEST_SPEECH_WAV        a recording of it (default ~/models/audio/jfk.wav; "country" must be in its transcript)
//   SHARPLIGHT_TEST_TTS_MODEL         a speech synthesis GGUF, its projector in SHARPLIGHT_TEST_TTS_PROJECTOR (default pocket-tts english f32)
//   SHARPLIGHT_TEST_CLASSIFIER_MODEL  a text classification .slm (no default: skips without it)
//   SHARPLIGHT_TEST_DEVICE            the device of every model (default cpu)
//
// Usage: sharplight_tests [name filter]. Exit code 0 when no test failed; skipped tests are listed.
#include <sharplight/sharplight.hpp>

#include <atomic>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <filesystem>
#include <functional>
#include <iostream>
#include <mutex>
#include <optional>
#include <sstream>
#include <stdexcept>
#include <string>
#include <thread>
#include <vector>

#if defined(_WIN32)
#include <process.h>
#define SL_GETPID _getpid
#else
#include <unistd.h>
#define SL_GETPID getpid
#endif

namespace sl = sharplight;
namespace fs = std::filesystem;

namespace {

struct Skip {
    std::string reason;
};

struct Failure : std::runtime_error {
    using std::runtime_error::runtime_error;
};

#define CHECK(condition)                                                                                                                   \
    do {                                                                                                                                   \
        if (!(condition)) {                                                                                                                \
            std::ostringstream where;                                                                                                      \
            where << __FILE__ << ":" << __LINE__ << ": CHECK(" #condition ") failed";                                                    \
            throw Failure(where.str());                                                                                                    \
        }                                                                                                                                  \
    } while (0)

#define CHECK_MSG(condition, message)                                                                                                      \
    do {                                                                                                                                   \
        if (!(condition)) {                                                                                                                \
            std::ostringstream where;                                                                                                      \
            where << __FILE__ << ":" << __LINE__ << ": CHECK(" #condition ") failed: " << message;                                       \
            throw Failure(where.str());                                                                                                    \
        }                                                                                                                                  \
    } while (0)

template <class F>
sl::Error expect_error(F &&f) {
    try {
        f();
    } catch (const sl::Error &error) {
        return error;
    }
    throw Failure("expected a sharplight::Error");
}

std::vector<std::pair<std::string, std::function<void()>>> &registry() {
    static std::vector<std::pair<std::string, std::function<void()>>> tests;
    return tests;
}

struct Register {
    Register(const char *name, std::function<void()> test) { registry().emplace_back(name, std::move(test)); }
};

#define TEST(name)                                                                                                                         \
    void name();                                                                                                                           \
    const Register register_##name(#name, name);                                                                                           \
    void name()

std::string env(const char *name) {
    const char *value = std::getenv(name);
    return value != nullptr ? std::string(value) : std::string();
}

fs::path home() {
    std::string h = env("HOME");
    return h.empty() ? fs::path(env("USERPROFILE")) : fs::path(h);
}

std::string need_file(const char *variable, const std::optional<fs::path> &fallback) {
    std::string value = env(variable);
    fs::path path = !value.empty() ? fs::path(value) : (fallback ? *fallback : fs::path());
    if (path.empty()) {
        throw Skip{std::string(variable) + " is not set"};
    }
    if (!fs::exists(path)) {
        throw Skip{std::string(variable) + ": " + path.string() + " is missing"};
    }
    return path.string();
}

std::string device() {
    std::string d = env("SHARPLIGHT_TEST_DEVICE");
    return d.empty() ? std::string("cpu") : d;
}

std::string storage() {
    std::string s = env("SHARPLIGHT_TEST_STORAGE");
    if (!s.empty()) {
        return s;
    }
    return (fs::temp_directory_path() / ("sharplight-cpp-tests-" + std::to_string(SL_GETPID()))).string();
}

sl::EngineOptions engine_options() {
    sl::EngineOptions options;
    options.storage_root = storage();
    options.log_level = sl::LogLevel::warning;
    return options;
}

sl::Engine &engine() {
    static sl::Engine shared(engine_options());
    return shared;
}

std::string chat_model_path() {
    return need_file("SHARPLIGHT_TEST_CHAT_MODEL", home() / "models/gguf/SmolLM2-135M/SmolLM2-135M.Q8_0.gguf");
}

sl::ModelOptions chat_options(const std::string &path) {
    sl::ModelOptions options(path);
    options.device = device();
    options.context_length = 512;
    options.slots = 2;
    return options;
}

/// The shared loaded chat model.
sl::Model chat_model() {
    static std::optional<sl::Model> model;
    if (!model) {
        model = engine().load_model(chat_options(chat_model_path()));
    }
    return *model;
}

sl::ChatRequest request(const std::string &text, int32_t max_tokens, float temperature = 0.0f) {
    sl::ChatRequest r = sl::ChatRequest::user(text);
    r.max_tokens = max_tokens;
    r.temperature = temperature;
    return r;
}

// ---- Without a library call -----------------------------------------------------------------------------------------------------

TEST(wav_round_trips_16_bit_and_float) {
    sl::Audio audio{{0.0f, 0.5f, -0.5f, 1.0f}, 16000, 2};
    for (bool float_samples : {false, true}) {
        fs::path path = fs::temp_directory_path() / ("sharplight-cpp-wav-" + std::to_string(SL_GETPID()) + (float_samples ? "-f.wav" : ".wav"));
        sl::write_wav(path.string(), audio, float_samples);
        sl::Audio back = sl::read_wav(path.string());
        fs::remove(path);
        CHECK(back.sample_rate == 16000 && back.channels == 2 && back.frames() == 2);
        for (size_t i = 0; i < audio.samples.size(); ++i) {
            CHECK_MSG(std::fabs(audio.samples[i] - back.samples[i]) < 1e-4f, audio.samples[i] << " vs " << back.samples[i]);
        }
    }
}

TEST(wav_rejects_other_files) {
    std::string text = "not a wave file";
    sl::Error error = expect_error([&] { sl::parse_wav(reinterpret_cast<const uint8_t *>(text.data()), text.size()); });
    CHECK(error.status() == sl::Status::invalid_argument);
}

TEST(rerank_ranking_sorts_by_score) {
    sl::Rerank r;
    r.scores = {0.2f, 0.9f, 0.5f};
    CHECK((r.ranking() == std::vector<size_t>{1, 2, 0}));
}

// ---- Engine ---------------------------------------------------------------------------------------------------------------------

TEST(versions) {
    CHECK(sl::abi_version() == sl::header_abi_version);
    CHECK(!sl::version().empty());
    CHECK(std::string(sl::status_name(sl::Status::cancelled)) == "cancelled");
}

TEST(devices_list_the_cpu) {
    std::vector<sl::Device> devices = engine().devices();
    bool cpu = false;
    for (const sl::Device &d : devices) {
        cpu = cpu || d.provider == "cpu";
    }
    CHECK(cpu);
    sl::Device selected = engine().select_device("cpu");
    CHECK(selected.kind == sl::DeviceKind::cpu);
    CHECK(selected.id.rfind("cpu", 0) == 0);
}

TEST(unknown_device_is_an_invalid_argument) {
    sl::Error error = expect_error([] { engine().select_device("nonexistent:7"); });
    CHECK_MSG(error.status() == sl::Status::invalid_argument, error.what());
    CHECK(std::string(error.what()).size() > 0);
}

TEST(unknown_provider_is_refused) {
    sl::EngineOptions options = engine_options();
    options.providers = {"nonexistent"};
    sl::Error error = expect_error([&] { sl::Engine other(options); });
    CHECK_MSG(error.status() == sl::Status::invalid_argument, error.what());
}

TEST(missing_model_is_a_file_error) {
    sl::ModelOptions options((fs::path(storage()) / "missing.gguf").string());
    options.device = "cpu";
    sl::Error error = expect_error([&] { engine().load_model(options); });
    CHECK_MSG(error.status() == sl::Status::file, error.what());
    CHECK_MSG(std::string(error.what()).find("missing.gguf") != std::string::npos, error.what());
}

TEST(restart_not_required) {
    CHECK(!engine().restart_required().has_value());
}

TEST(a_string_with_nul_is_an_invalid_argument) {
    sl::Error error = expect_error([] { engine().select_device(std::string("cpu\0x", 5)); });
    CHECK(error.status() == sl::Status::invalid_argument);
}

TEST(log_callback_receives_messages) {
    auto lines = std::make_shared<std::vector<std::string>>();
    auto mutex = std::make_shared<std::mutex>();
    {
        sl::EngineOptions options = engine_options();
        options.log_level = sl::LogLevel::debug;
        options.on_log = [lines, mutex](sl::LogLevel, std::string_view category, std::string_view message) {
            std::lock_guard<std::mutex> lock(*mutex);
            lines->push_back(std::string(category) + ": " + std::string(message));
        };
        sl::Engine logging(options);
        logging.devices();
        logging.select_device("cpu");
    }
    // The engine logs at least its library folder at debug level (docs/c-api.md, "Build and files").
    CHECK(!lines->empty());
}

TEST(a_throwing_log_callback_is_swallowed) {
    sl::EngineOptions options = engine_options();
    options.log_level = sl::LogLevel::debug;
    options.on_log = [](sl::LogLevel, std::string_view, std::string_view) { throw std::runtime_error("from on_log"); };
    sl::Engine logging(options);
    CHECK(!logging.devices().empty());
}

// ---- Models ---------------------------------------------------------------------------------------------------------------------

TEST(plan_fit) {
    sl::Fit fit = engine().plan_fit(chat_options(chat_model_path()));
    CHECK(fit.required_bytes > 0 && fit.weight_bytes > 0);
    CHECK(!fit.device_id.empty());
}

TEST(load_reports_progress_and_statistics) {
    sl::Model model = engine().create_model(chat_options(chat_model_path()));
    CHECK(model.info().state == sl::ModelState::unloaded);
    std::vector<sl::Phase> phases;
    sl::LoadOptions load;
    load.on_progress = [&](const sl::Progress &p) { phases.push_back(p.phase); };
    model.load(load);
    CHECK(!phases.empty() && phases.back() == sl::Phase::ready);
    sl::ModelInfo info = model.info();
    CHECK(info.state == sl::ModelState::loaded);
    CHECK(info.device_id.has_value());
    CHECK(model.load_statistics().device_count >= 1);
    CHECK(model.task_info().task == "chat");
    model.unload();
    CHECK(model.info().state == sl::ModelState::unloaded);
}

TEST(an_exception_in_progress_is_rethrown_after_the_load) {
    sl::Model model = engine().create_model(chat_options(chat_model_path()));
    sl::LoadOptions load;
    int calls = 0;
    load.on_progress = [&](const sl::Progress &) {
        ++calls;
        throw std::logic_error("from progress");
    };
    bool thrown = false;
    try {
        model.load(load);
    } catch (const std::logic_error &e) {
        thrown = std::string(e.what()) == "from progress";
    }
    CHECK(thrown);
    CHECK(calls == 1); // later reports skip the callback
}

TEST(cancelled_load) {
    sl::Model model = engine().create_model(chat_options(chat_model_path()));
    sl::Cancellation cancellation;
    cancellation.cancel();
    sl::LoadOptions load;
    load.cancellation = cancellation;
    sl::Error error = expect_error([&] { model.load(load); });
    CHECK_MSG(error.cancelled(), error.what());
}

TEST(request_on_an_unloaded_model_is_an_invalid_state) {
    sl::Model model = engine().create_model(chat_options(chat_model_path()));
    sl::Error error = expect_error([&] { model.chat(sl::ChatRequest::user("Hi")); });
    CHECK_MSG(error.status() == sl::Status::invalid_state, error.what());
}

TEST(a_model_keeps_its_engine) {
    sl::Model model = [] {
        sl::Engine own(engine_options());
        return own.create_model(chat_options(chat_model_path()));
    }();
    // The engine object is gone; the model still holds it.
    CHECK(model.info().state == sl::ModelState::unloaded);
    CHECK(!model.engine().devices().empty());
}

// ---- Chat -----------------------------------------------------------------------------------------------------------------------

TEST(chat) {
    sl::ChatRequest r({sl::ChatMessage::system("You are terse."), sl::ChatMessage::user("What is the capital of France?")});
    r.max_tokens = 16;
    r.temperature = 0.0f;
    sl::ChatResult result = chat_model().chat(r);
    CHECK(!result.text.empty());
    CHECK(result.prompt_tokens > 0 && result.generated_tokens > 0 && result.generated_tokens <= 16);
    CHECK(result.finish_reason == sl::FinishReason::stop || result.finish_reason == sl::FinishReason::length);
    CHECK(result.total_ms > 0.0);
}

TEST(on_text_pieces_make_the_text) {
    std::string pieces;
    sl::ChatResult result = chat_model().chat(request("Count to five.", 16), [&](std::string_view p) { pieces += p; });
    CHECK(pieces == result.text);
}

TEST(stream) {
    sl::Model model = chat_model();
    sl::ChatStream stream = model.stream(request("Tell me a story.", 16));
    std::string text;
    for (const std::string &piece : stream) {
        text += piece;
    }
    CHECK(stream.finish().text == text);
    sl::ChatResult finished = model.stream(request("Hello", 8)).finish();
    CHECK(finished.generated_tokens > 0);
}

TEST(destroying_a_stream_cancels_it) {
    sl::Model model = chat_model();
    {
        sl::ChatStream stream = model.stream(request("Write a long story.", 400));
        std::optional<std::string> first = stream.next();
        CHECK(first.has_value() && !first->empty());
    }
    // The model serves the next request (the slot was freed).
    CHECK(!model.chat(request("Hi", 4)).text.empty());
}

TEST(a_cancelled_stream_throws_from_finish) {
    sl::ChatStream stream = chat_model().stream(request("Write a long story.", 400));
    stream.next();
    stream.cancel();
    while (stream.next()) {
    }
    sl::Error error = expect_error([&] { stream.finish(); });
    CHECK_MSG(error.cancelled(), error.what());
}

TEST(an_exception_in_on_text_is_rethrown) {
    sl::Model model = chat_model();
    int calls = 0;
    bool thrown = false;
    try {
        model.chat(request("Hi", 8), [&](std::string_view) {
            ++calls;
            throw std::logic_error("from on_text");
        });
    } catch (const std::logic_error &) {
        thrown = true;
    }
    CHECK(thrown);
    CHECK(calls == 1);
    CHECK(!model.chat(request("Hi", 4)).text.empty());
}

TEST(cancellation_from_the_callback) {
    sl::Cancellation cancellation;
    sl::ChatRequest r = request("Write a long story.", 400, 1.0f);
    r.cancellation = cancellation;
    sl::Error error = expect_error([&] { chat_model().chat(r, [&](std::string_view) { cancellation.cancel(); }); });
    CHECK_MSG(error.cancelled(), error.what());
}

TEST(json_schema) {
    sl::ChatRequest r = request("Name a city.", 64);
    r.json_schema =
        R"({"type":"object","properties":{"city":{"type":"string"},"population":{"type":"integer"}},"required":["city","population"]})";
    sl::ChatResult result = chat_model().chat(r);
    size_t first = result.text.find_first_not_of(" \t\r\n");
    CHECK_MSG(first != std::string::npos && result.text[first] == '{', result.text);
    if (result.finish_reason == sl::FinishReason::stop) {
        CHECK_MSG(result.text.find("\"city\"") != std::string::npos && result.text.find("\"population\"") != std::string::npos,
                  result.text);
    }
}

TEST(stop_strings_and_seed) {
    sl::Model model = chat_model();
    sl::ChatRequest seeded = request("Say something.", 16, 0.8f);
    seeded.seed = 7;
    CHECK(model.chat(seeded).text == model.chat(seeded).text);
    sl::ChatRequest stopped = request("List: a, b, c, d", 32);
    stopped.stop = {","};
    std::string text = model.chat(stopped).text;
    CHECK_MSG(text.find(',') == std::string::npos, text);
}

TEST(tools_are_accepted) {
    sl::ChatRequest r = request("What's the weather in Paris?", 48);
    r.tools.push_back(
        sl::Tool("weather", "The weather in a city", R"({"type":"object","properties":{"city":{"type":"string"}},"required":["city"]})"));
    r.tool_choice = sl::ToolChoice::required();
    sl::ChatResult result = chat_model().chat(r);
    if (result.finish_reason == sl::FinishReason::tool_calls) {
        CHECK(!result.tool_calls.empty());
        CHECK(result.tool_calls[0].name == "weather");
        CHECK(result.tool_calls[0].arguments.rfind("{", 0) == 0);
        // Replay the call with its result.
        sl::ChatRequest next = r;
        next.messages.push_back(sl::ChatMessage::assistant_calls(result.tool_calls));
        next.messages.push_back(sl::ChatMessage::tool(result.tool_calls[0].id, R"({"sky":"clear"})"));
        next.tool_choice = sl::ToolChoice::none();
        next.max_tokens = 8;
        chat_model().chat(next);
    }
}

TEST(concurrent_requests) {
    sl::Model model = chat_model();
    std::vector<std::thread> threads;
    std::atomic<int> answered{0};
    std::mutex errors_mutex;
    std::vector<std::string> errors;
    for (int i = 0; i < 4; ++i) {
        threads.emplace_back([&, i] {
            try {
                model.chat(request("Number " + std::to_string(i) + ":", 8));
                ++answered;
            } catch (const std::exception &e) {
                std::lock_guard<std::mutex> lock(errors_mutex);
                errors.push_back(e.what());
            }
        });
    }
    for (std::thread &t : threads) {
        t.join();
    }
    CHECK_MSG(answered == 4, (errors.empty() ? std::string() : errors[0]));
}

TEST(warm_up) {
    sl::Model model = chat_model();
    std::string text;
    for (int i = 0; i < 8; ++i) {
        text += "You answer questions about geography. ";
    }
    sl::ChatMessage system = sl::ChatMessage::system(text);
    sl::ChatResult warm = model.warm_up(sl::ChatRequest({system}));
    CHECK(warm.text.empty() && warm.prompt_tokens > 0);
    sl::ChatRequest r({system, sl::ChatMessage::user("Where is Lyon?")});
    r.max_tokens = 4;
    r.temperature = 0.0f;
    CHECK(!model.chat(r).text.empty());
}

// ---- Tasks ----------------------------------------------------------------------------------------------------------------------

float cosine(const std::vector<float> &a, const std::vector<float> &b) {
    float dot = 0;
    float na = 0;
    float nb = 0;
    for (size_t i = 0; i < a.size(); ++i) {
        dot += a[i] * b[i];
        na += a[i] * a[i];
        nb += b[i] * b[i];
    }
    return dot / (std::sqrt(na) * std::sqrt(nb));
}

TEST(embed) {
    sl::ModelOptions options(chat_model_path(), "text-embedding");
    options.device = device();
    sl::Model model = engine().load_model(options);
    sl::Embeddings result = model.embed({"The cat sat on the mat.", "A cat was sitting on a mat.", "Stock markets fell sharply."});
    CHECK(result.size() == 3);
    CHECK(static_cast<int32_t>(result.dimensions) == model.task_info().dimensions);
    for (int32_t count : result.token_counts) {
        CHECK(count > 0);
    }
    CHECK(cosine(result.get(0), result.get(1)) > cosine(result.get(0), result.get(2)));
    sl::Error error = expect_error([&] { model.chat(sl::ChatRequest::user("Hi")); });
    CHECK_MSG(error.status() == sl::Status::model_unsupported, error.what());
}

TEST(rerank) {
    sl::ModelOptions options(chat_model_path(), "text-reranking");
    options.device = device();
    sl::Model model = engine().load_model(options);
    sl::Rerank result = model.rerank("cats", {"The cat sat on the mat.", "Stock markets fell."});
    CHECK(result.scores.size() == 2);
    for (float s : result.scores) {
        CHECK(s >= 0.0f && s <= 1.0f);
    }
    CHECK(result.ranking().size() == 2);
}

TEST(classify_text) {
    sl::ModelOptions options(need_file("SHARPLIGHT_TEST_CLASSIFIER_MODEL", std::nullopt), "text-classification");
    options.device = device();
    sl::Model model = engine().load_model(options);
    std::vector<std::string> labels = model.task_info().labels;
    sl::ClassificationOptions classify;
    classify.top_k = 1;
    sl::Classifications result = model.classify_text({"I love it.", "I hate it."}, {}, classify);
    CHECK(result.texts.size() == 2);
    CHECK(result.texts[0].labels.size() == 1);
    bool known = false;
    for (const std::string &label : labels) {
        known = known || label == result.texts[0].labels[0].label;
    }
    CHECK(known);
    sl::Error error = expect_error([&] { model.classify_text({"a", "b"}, {"only one"}); });
    CHECK(error.status() == sl::Status::invalid_argument);
}

TEST(transcribe) {
    std::string path = need_file("SHARPLIGHT_TEST_SPEECH_MODEL", home() / "models/whisper-gguf/handy-computer/whisper-tiny-Q8_0.gguf");
    sl::Audio audio = sl::read_wav(need_file("SHARPLIGHT_TEST_SPEECH_WAV", home() / "models/audio/jfk.wav"));
    sl::ModelOptions options(path, "speech-recognition");
    options.device = device();
    sl::Model model = engine().load_model(options);
    sl::TranscriptionOptions transcription;
    transcription.language = "en";
    sl::Transcription result = model.transcribe(audio, transcription);
    std::string lower = result.text;
    for (char &c : lower) {
        c = static_cast<char>(std::tolower(static_cast<unsigned char>(c)));
    }
    CHECK_MSG(lower.find("country") != std::string::npos, result.text);
    CHECK(!result.segments.empty() && result.duration_ms > 1000.0);
    CHECK(model.task_info().sample_rate == 16000);
}

TEST(synthesize_speech) {
    std::string path = need_file("SHARPLIGHT_TEST_TTS_MODEL", home() / "models/tts/pocket-tts-gguf/pocket-tts-english-f32.gguf");
    std::string projector =
        need_file("SHARPLIGHT_TEST_TTS_PROJECTOR", fs::path(path).parent_path() / "mmproj-pocket-tts-english-f32.gguf");
    sl::ModelOptions options(path, "speech-synthesis");
    options.projector = projector;
    options.device = device();
    sl::Model model = engine().load_model(options);
    size_t frames = 0;
    sl::SpeechOptions speech_options;
    speech_options.seed = 1;
    sl::Speech speech = model.synthesize_speech("Hello there.", speech_options, [&](const sl::AudioChunk &chunk) { frames += chunk.frames; });
    CHECK(frames > 0);
    CHECK(frames == speech.audio.frames());
    CHECK(speech.audio.sample_rate > 0 && speech.audio.frames() > 1000);
}

#include "text_tasks_tests.inc"
#include "audio_tasks_tests.inc"
#include "vision_tests.inc"
#include "generation_tests.inc"
#include "sessions_tests.inc"

} // namespace

int main(int argc, char **argv) {
    std::string filter = argc > 1 ? argv[1] : "";
    int passed = 0;
    int failed = 0;
    int skipped = 0;
    for (auto &[name, test] : registry()) {
        if (!filter.empty() && name.find(filter) == std::string::npos) {
            continue;
        }
        try {
            test();
            ++passed;
            std::cout << "ok      " << name << std::endl;
        } catch (const Skip &skip) {
            ++skipped;
            std::cout << "skipped " << name << ": " << skip.reason << std::endl;
        } catch (const std::exception &e) {
            ++failed;
            std::cout << "FAILED  " << name << ": " << e.what() << std::endl;
        }
    }
    std::cout << passed << " passed, " << failed << " failed, " << skipped << " skipped" << std::endl;
    std::error_code ignored;
    if (env("SHARPLIGHT_TEST_STORAGE").empty()) {
        fs::remove_all(storage(), ignored);
    }
    return failed == 0 ? 0 : 1;
}
