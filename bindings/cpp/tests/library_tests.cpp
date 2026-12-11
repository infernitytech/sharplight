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
// Part 2 (#2116; the Rust tests' variables and defaults; the .slm files come from the artifacts models/text-task-session-slm-issue-2104,
// models/vision-slm-issue-2105 and models/python-task-models-issue-2046, extracted into ~/models):
//
//   SHARPLIGHT_TEST_VIDEO_CHAT_MODEL  a chat model that takes video (default ~/models/slm/tiny-random-qwen2_5-omni.slm)
//   SHARPLIGHT_TEST_SPEAKING_MODEL    a chat model that hears and speaks (default ~/models/slm/tiny-random-qwen2_5-omni-speech.slm)
//   SHARPLIGHT_TEST_COLBERT_MODEL     multi-vector embeddings (default ~/models/slm/answerai-colbert-small-v1.slm)
//   SHARPLIGHT_TEST_SPLADE_MODEL      sparse embeddings (default ~/models/slm/granite-embedding-30m-sparse.slm)
//   SHARPLIGHT_TEST_ZERO_SHOT_MODEL   NLI (default ~/models/slm/nli-deberta-v3-xsmall.slm)
//   SHARPLIGHT_TEST_NER_MODEL         token classification (default ~/models/slm/bert-base-NER.slm)
//   SHARPLIGHT_TEST_GLINER_MODEL      entity extraction (default ~/models/slm/tiny-random-gliner.slm)
//   SHARPLIGHT_TEST_DECISION_MODEL    span scoring / decisions (default ~/models/gguf/tiny-random-vllm-decision2-f32.gguf)
//   SHARPLIGHT_TEST_FORECAST_MODEL    time series (default ~/models/slm/chronos-bolt-tiny.slm)
//
// Task models: SHARPLIGHT_TEST_<NAME>, else SHARPLIGHT_SMOKE_<NAME>, else the default (no default: skips without the variable):
//
//   VAD_MODEL ~/models/python-tests/silero.slm, VAD_STREAM_MODEL ~/models/audio-models/silero-vad/silero-vad-v6.3.gguf (artifact
//   refs/silero-vad-issue-2873.tar.gz), CODEC_MODEL encodec.slm, AUDIO_GENERATION_MODEL stable-audio.slm,
//   AUDIO_EMBED_MODEL, SEPARATION_MODEL, MUSIC_MODEL (no default);
//   LANGUAGE_ID_MODEL ~/models/audio-models/lang-id-voxlingua107-ecapa.slm (artifact models/lang-id-voxlingua107-ecapa.tar.gz, converted
//   with sharplight-convert convert), SHARPLIGHT_TEST_FRENCH_WAV ~/models/audio/fleurs-fr-1913-cut.wav;
//   IMAGE_MODEL ~/models/python-tests/tiny-flux.slm, VIDEO_MODEL cogvideo.slm, VIDEO_I2V_MODEL cogvideo-i2v.slm, ENHANCE_MODEL, MESH_MODEL
//   (no default);
//   in ~/models/vision/slm/: IMAGE_CLASSIFY_MODEL resnet-18.slm, IMAGE_EMBED_MODEL siglip-base-patch16-224.slm, DETECT_MODEL
//   rtdetr-r18vd.slm, DEPTH_MODEL depth-anything-v2-small.slm, SEGMENT_MODEL sam2.1-hiera-tiny.slm, SEMANTIC_MODEL
//   segformer-b0-ade-512.slm, OCR_MODEL pp-ocrv5-mobile.slm, UPSCALE_MODEL real-esrgan-x4plus.slm
//
// Usage: sharplight_tests [name filter]. Exit code 0 when no test failed; skipped tests are listed.
#include <sharplight/sharplight.hpp>

#include <algorithm>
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
    return sl::detail::env(name);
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
        if (d.provider == "cpu") {
            cpu = true;
            // #2395: capabilities by name.
            CHECK(d.capabilities.count("threads") == 1 && std::stoi(d.capabilities.at("threads")) > 0);
        }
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

TEST(image_parts_carry_their_token_budget) {
    sl::ChatRequest request;
    request.messages.push_back(sl::ChatMessage::with_parts("user", {
        sl::ChatPart::image({1, 2, 3}),
        sl::ChatPart::image({1, 2, 3}).with_detail(sl::ImageDetail::low),
        sl::ChatPart::image({1, 2, 3}).with_detail(sl::ImageDetail::high),
        sl::ChatPart::image({1, 2, 3}).with_max_tokens(300),
        sl::ChatPart::image({1, 2, 3}).with_detail(sl::ImageDetail::low).with_max_tokens(300), // max_tokens wins
        sl::ChatPart::audio({1, 2, 3}),
    }));
    sl::detail::ChatCall call(request);
    const sharplight_chat_part *parts = call.raw().messages[0].parts;
    CHECK(parts[0].image_tokens == 0 && parts[1].image_tokens == SHARPLIGHT_IMAGE_DETAIL_LOW && parts[2].image_tokens == SHARPLIGHT_IMAGE_DETAIL_HIGH);
    CHECK(parts[3].image_tokens == 300 && parts[4].image_tokens == 300 && parts[5].image_tokens == 0);
    request.messages[0].parts[0].max_tokens = -1;
    sl::Error error = expect_error([&] { sl::detail::ChatCall refused(request); });
    CHECK(error.status() == sl::Status::invalid_argument);
}

TEST(model_options_carry_the_image_budgets) {
    sl::ModelOptions options("model.gguf");
    sharplight_model_options plain = sl::detail::model_options(options);
    CHECK(plain.image_tokens == 0 && plain.default_image_tokens == 0);
    options.image_tokens = 2048;
    options.default_image_tokens = 512;
    sharplight_model_options raw = sl::detail::model_options(options);
    CHECK(raw.struct_size == sizeof(sharplight_model_options) && raw.image_tokens == 2048 && raw.default_image_tokens == 512);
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

// ---- Text tasks and time series (#2116) ----

sl::Model load_task_model(const char *variable, const char *default_path, const char *task) {
    std::string path = need_file(variable, home() / "models" / default_path);
    sl::ModelOptions options(path, task);
    options.device = device();
    return engine().load_model(options);
}

TEST(text_embed_multi_vector) {
    sl::Model model = load_task_model("SHARPLIGHT_TEST_COLBERT_MODEL", "slm/answerai-colbert-small-v1.slm", "multi-vector-embedding");
    sl::MultiVectorOptions query_options;
    query_options.query = true;
    sl::MultiVectorEmbeddings query = model.embed_multi_vector({"where do cats sit?"}, query_options);
    sl::MultiVectorOptions document_options;
    document_options.document = true;
    std::vector<std::string> texts = {"The cat sat on the mat.", "Stock markets fell sharply today."};
    sl::MultiVectorEmbeddings documents = model.embed_multi_vector(texts, document_options);
    CHECK(query.size() == 1 && documents.size() == 2);
    CHECK(documents.dimensions == query.dimensions && query.dimensions > 0);
    CHECK(documents.offsets[0] == 0 && documents.rows(0) > 0 && documents.rows(1) > 0);
    CHECK(documents.values.size() == documents.offsets[2] * documents.dimensions);
    CHECK(documents.token_ids.size() == documents.offsets[2]);
    CHECK(documents.token_counts.size() == 2);
    CHECK(documents.get(1).size() == documents.rows(1) * documents.dimensions);
    CHECK(query.max_sim(0, documents, 0) > query.max_sim(0, documents, 1));
    CHECK(query.max_sim(0, documents, 0) == sl::max_sim(query.get(0), documents.get(0), query.dimensions));
    sl::Error range = expect_error([&] { documents.rows(2); });
    CHECK(range.status() == sl::Status::invalid_argument);

    // Into the caller's vector.
    std::vector<float> values;
    sl::Output output = sl::Output::vector(values);
    sl::MultiVectorEmbeddings placed = model.embed_multi_vector_into(texts, output, document_options);
    CHECK(placed.values.empty() && placed.offsets == documents.offsets);
    CHECK(values == documents.values);
}

TEST(text_embed_sparse) {
    sl::Model model = load_task_model("SHARPLIGHT_TEST_SPLADE_MODEL", "slm/granite-embedding-30m-sparse.slm", "sparse-embedding");
    sl::SparseEmbeddings result = model.embed_sparse({"cats sit on mats", "a cat on a mat", "stock markets fell"});
    CHECK(result.vectors.size() == 3 && result.vocabulary_size > 1000);
    for (const sl::SparseVector &v : result.vectors) {
        CHECK(!v.empty() && v.token_count > 0 && v.indices.size() == v.weights.size());
        for (size_t i = 1; i < v.indices.size(); ++i) {
            CHECK(v.indices[i - 1] < v.indices[i]);
        }
        for (size_t i = 0; i < v.indices.size(); ++i) {
            CHECK(v.indices[i] >= 0 && static_cast<uint32_t>(v.indices[i]) < result.vocabulary_size && v.weights[i] != 0.0f);
        }
    }
    CHECK(result.vectors[0].dot(result.vectors[1]) > result.vectors[0].dot(result.vectors[2]));
    sl::SparseEmbeddingOptions few;
    few.max_entries = 8;
    CHECK(model.embed_sparse({"cats sit on mats"}, few).vectors[0].size() <= 8);
}

TEST(text_classify_zero_shot) {
    sl::Model model = load_task_model("SHARPLIGHT_TEST_ZERO_SHOT_MODEL", "slm/nli-deberta-v3-xsmall.slm", "zero-shot-classification");
    std::vector<std::string> labels = {"technology", "sports", "politics"};
    sl::Classifications result =
        model.classify_zero_shot({"The new phone has a great camera.", "The striker scored twice in the final."}, labels);
    CHECK(result.texts.size() == 2);
    CHECK(result.texts[0].labels[0].label == "technology" && result.texts[1].labels[0].label == "sports");
    std::vector<int32_t> indices;
    float sum = 0;
    for (const sl::LabelScore &l : result.texts[0].labels) {
        indices.push_back(l.index);
        sum += l.score;
    }
    std::sort(indices.begin(), indices.end());
    CHECK((indices == std::vector<int32_t>{0, 1, 2}));
    CHECK(std::fabs(sum - 1.0f) < 1e-3f);
    sl::ZeroShotOptions options;
    options.multi_label = true;
    options.hypothesis_template = "It is about {}.";
    sl::Classifications multi = model.classify_zero_shot({"The new phone has a great camera."}, labels, options);
    CHECK(multi.texts[0].labels.size() == 3 && multi.texts[0].labels[0].label == "technology");
}

TEST(text_classify_tokens) {
    sl::Model model = load_task_model("SHARPLIGHT_TEST_NER_MODEL", "slm/bert-base-NER.slm", "token-classification");
    // A non-ASCII character first: the offsets are UTF-8 bytes.
    std::string text = "Caf\xC3\xA9 owner Angela Merkel visited Paris.";
    std::vector<sl::TextEntities> result = model.classify_tokens({text});
    CHECK(result.size() == 1);
    const sl::TextEntities &entities = result[0];
    CHECK(entities.entities.size() == 2);
    CHECK(entities.entities[0].label == "PER" && entities.entities[0].text == "Angela Merkel");
    CHECK(entities.entities[1].label == "LOC" && entities.entities[1].text == "Paris");
    for (const sl::Entity &e : entities.entities) {
        CHECK(text.substr(e.start, e.end - e.start) == e.text);
        CHECK(e.score > 0.0f && e.score <= 1.0f);
    }
    CHECK(entities.entities[0].char_range(text).first == entities.entities[0].start - 1);
    sl::TokenClassificationOptions options;
    options.aggregation = sl::Aggregation::none;
    options.ignore_labels = std::vector<std::string>{};
    std::vector<sl::TextEntities> token_result = model.classify_tokens({text}, options);
    const sl::TextEntities &tokens = token_result[0];
    CHECK(tokens.entities.size() >= 6);
    bool outside = false;
    bool begin = false;
    for (const sl::Entity &e : tokens.entities) {
        CHECK(e.token_index.has_value());
        outside = outside || e.label == "O";
        begin = begin || e.label.rfind("B-", 0) == 0;
    }
    CHECK(outside && begin);
}

TEST(text_extract_entities) {
    // The random-weight tiny GLiNER by default, so only the shape of the answer is checked.
    sl::Model model = load_task_model("SHARPLIGHT_TEST_GLINER_MODEL", "slm/tiny-random-gliner.slm", "entity-extraction");
    std::string text = "Caf\xC3\xA9 M\xC3\xBCller works at Apple in Cupertino.";
    sl::EntityOptions options;
    options.threshold = 0.01f;
    std::vector<sl::TextEntities> entities = model.extract_entities({text, "Nothing here."}, {"person", "company"}, options);
    CHECK(entities.size() == 2 && entities[0].token_count > 0);
    for (const sl::Entity &e : entities[0].entities) {
        CHECK(e.label == "person" || e.label == "company");
        CHECK(text.substr(e.start, e.end - e.start) == e.text);
        CHECK(!e.token_index.has_value() && e.score > 0.01f);
    }
    sl::EntityOptions strict;
    strict.threshold = 0.999f;
    CHECK(model.extract_entities({text}, {"person"}, strict)[0].entities.size() <= entities[0].entities.size());
}

sl::Model decision_model() {
    static std::optional<sl::Model> model;
    if (!model) {
        model = load_task_model("SHARPLIGHT_TEST_DECISION_MODEL", "gguf/tiny-random-vllm-decision2-f32.gguf", "span-scoring");
    }
    return *model;
}

TEST(text_score_spans) {
    sl::Model model = decision_model();
    std::vector<sl::Segment> segments = {
        sl::Segment::plain("Context:\nThe app crashes on start.\n\nQuestion:\nWhich team?\nOptions:"),
        sl::Segment::plain("\n<option>\n"),
        sl::Segment::option("mobile\n</option>"),
        sl::Segment::plain("\n<option>\n"),
        sl::Segment::option("billing\n</option>"),
        sl::Segment::question("\n\nDecision:", sl::QuestionKind::choice),
    };
    sl::SpanScores result = model.score_spans(segments);
    CHECK(result.scores.size() == 2 && result.probabilities.size() == 2);
    CHECK((result.option_questions == std::vector<int32_t>{0, 0}));
    CHECK(std::fabs(result.probabilities[0] + result.probabilities[1] - 1.0f) < 1e-4f);
    CHECK(result.best_options.size() == 1 && result.token_count > 10);
    CHECK(result.best_options[0] == (result.scores[0] >= result.scores[1] ? 0 : 1));
    sl::Error error = expect_error([&] { model.score_spans({sl::Segment::question("Question?", sl::QuestionKind::choice)}); });
    CHECK_MSG(error.status() == sl::Status::invalid_argument, "a question without options: " << error.what());
}

TEST(text_decide) {
    sl::Model model = decision_model();
    std::vector<sl::Question> questions = {
        sl::Question::choice("team", "Which team owns it?", {{"mobile", "The apps"}, {"billing", "Invoices"}}),
        sl::Question::score("urgency", "How urgent is it?", {"not urgent", "soon", "now"}),
        sl::Question::binary("bug", "Is it a bug report?"),
    };
    sl::Decisions decisions = model.decide("Ticket: the app crashes on start.", questions);
    CHECK(decisions.answers.size() == 3);
    CHECK(decisions.answers[0].id == "team" && decisions.answers[1].id == "urgency" && decisions.answers[2].id == "bug");
    CHECK(decisions.input_tokens > 0);
    const sl::DecisionAnswer *team = decisions.get("team");
    CHECK(team != nullptr && team->kind == sl::QuestionKind::choice);
    CHECK(team->choice && (*team->choice == "mobile" || *team->choice == "billing") && !team->score);
    double total = 0;
    std::vector<std::string> keys;
    for (const auto &p : team->probabilities) {
        keys.push_back(p.first);
        total += p.second;
    }
    std::sort(keys.begin(), keys.end());
    CHECK((keys == std::vector<std::string>{"billing", "mobile"}));
    CHECK(std::fabs(total - 1.0) < 1e-6);
    const sl::DecisionAnswer *urgency = decisions.get("urgency");
    CHECK(urgency != nullptr && !urgency->choice && urgency->score && *urgency->score >= 0.0 && *urgency->score <= 2.0);
    CHECK(urgency->probabilities.size() == 3 && urgency->probabilities[0].first == "0" && urgency->probabilities[2].first == "2");
    const sl::DecisionAnswer *bug = decisions.get("bug");
    CHECK(bug != nullptr && bug->probability_true && bug->probability("true"));
    CHECK(std::fabs(*bug->probability_true - *bug->probability("true")) < 1e-9);
    CHECK(decisions.get("nothing") == nullptr);

    sl::DecisionOptions json;
    json.json = true;
    sl::Decisions as_json = model.decide(R"({"ticket": "the app crashes"})", {sl::Question::binary("bug", R"("Is it a bug?")")}, json);
    CHECK(as_json.get("bug") != nullptr && as_json.get("bug")->probability_true);
    sl::Question duplicate = sl::Question::choice("team", "Which?", {{"a", "x"}, {"a", "y"}});
    sl::Error error = expect_error([&] { model.decide("x", {duplicate}); });
    CHECK(error.status() == sl::Status::invalid_argument);
    CHECK_MSG(std::string(error.what()).find("team") != std::string::npos, error.what());
}

TEST(text_forecast) {
    sl::Model model = load_task_model("SHARPLIGHT_TEST_FORECAST_MODEL", "slm/chronos-bolt-tiny.slm", "time-series");
    std::vector<float> history;
    for (int i = 0; i < 96; ++i) {
        history.push_back(std::sin(static_cast<float>(i) / 4.0f));
    }
    sl::ForecastOptions options;
    options.horizon = 12;
    options.quantile_levels = {0.1f, 0.5f, 0.9f};
    sl::Forecasts result = model.forecast({history}, options);
    CHECK(result.forecasts.size() == 1);
    const sl::Forecast &f = result.forecasts[0];
    CHECK(f.horizon == 12 && f.mean.size() == 12 && f.quantiles.size() == 3);
    CHECK(f.quantile_levels.size() == 3 && std::fabs(f.quantile_levels[0] - 0.1f) < 1e-4f && std::fabs(f.quantile_levels[2] - 0.9f) < 1e-4f);
    const std::vector<float> *low = f.quantile(0.1f);
    const std::vector<float> *high = f.quantile(0.9f);
    CHECK(low != nullptr && high != nullptr && f.quantile(0.3f) == nullptr);
    for (size_t i = 0; i < 12; ++i) {
        CHECK((*low)[i] <= (*high)[i]);
    }
    for (size_t i = 0; i < 3; ++i) {
        float truth = std::sin(static_cast<float>(96 + i) / 4.0f);
        CHECK_MSG(std::fabs(f.mean[i] - truth) < 0.3f, "step " << i << ": " << f.mean[i] << " vs " << truth);
    }
    sl::ForecastOptions six;
    six.horizon = 6;
    sl::Forecasts several = model.forecast({history, std::vector<float>(history.begin(), history.begin() + 50)}, six);
    CHECK(several.forecasts.size() == 2 && several.forecasts[0].horizon == 6 && several.forecasts[1].horizon == 6);
    sl::ForecastOptions bad;
    bad.quantile_levels = {1.5f};
    sl::Error error = expect_error([&] { model.forecast({history}, bad); });
    CHECK(error.status() == sl::Status::invalid_argument);
}

// ---- Audio tasks (#2116) ----

std::string audio_task_model(const std::string &name, const std::optional<fs::path> &fallback) {
    for (const char *prefix : {"SHARPLIGHT_TEST_", "SHARPLIGHT_SMOKE_"}) {
        std::string value = env((prefix + name).c_str());
        if (!value.empty()) {
            if (!fs::exists(value)) {
                throw Skip{prefix + name + ": " + value + " is missing"};
            }
            return value;
        }
    }
    if (!fallback) {
        throw Skip{"SHARPLIGHT_TEST_" + name + " is not set"};
    }
    if (!fs::exists(*fallback)) {
        throw Skip{fallback->string() + " is missing"};
    }
    return fallback->string();
}

sl::Model load_audio_task_model(const std::string &name, const std::optional<fs::path> &fallback, const char *task) {
    sl::ModelOptions options(audio_task_model(name, fallback), task);
    options.device = device();
    return engine().load_model(options);
}

sl::Audio audio_task_recording() {
    return sl::read_wav(need_file("SHARPLIGHT_TEST_SPEECH_WAV", home() / "models/audio/jfk.wav"));
}

sl::Audio audio_task_tone(float seconds, uint32_t rate) {
    sl::Audio audio;
    audio.sample_rate = rate;
    audio.channels = 1;
    size_t count = static_cast<size_t>(seconds * static_cast<float>(rate));
    for (size_t i = 0; i < count; ++i) {
        audio.samples.push_back(0.3f * std::sin(2.0f * 3.14159265f * 440.0f * static_cast<float>(i) / static_cast<float>(rate)));
    }
    return audio;
}

TEST(detect_voice) {
    sl::Model model = load_audio_task_model("VAD_MODEL", home() / "models/python-tests/silero.slm", "voice-activity");
    sl::Audio audio = audio_task_recording();
    sl::VoiceActivity result = model.detect_voice(audio);
    CHECK(result.segments.size() >= 2 && result.duration_ms > 10000.0 && result.frame_ms > 0.0);
    const sl::VoiceSegment first = result.segments[0];
    CHECK(0.0 <= first.start_ms && first.start_ms < first.end_ms && first.start_frame < first.end_frame);
    CHECK(first.probability >= 0.5f && first.probability <= 1.0f);
    CHECK(std::fabs(static_cast<double>(result.probabilities.size()) - result.duration_ms / result.frame_ms) <= 2.0);
    sl::VoiceActivityOptions options;
    options.speech_pad_ms = 0;
    sl::VoiceActivity unpadded = model.detect_voice(audio, options);
    CHECK(unpadded.segments[0].start_ms >= first.start_ms);
    sl::Audio silence;
    silence.samples.assign(16000, 0.0f);
    silence.sample_rate = 16000;
    CHECK(model.detect_voice(silence).segments.empty());
}

// The streaming form (#2878): jfk.wav pushed in uneven pieces gives the whole-buffer detect_voice probabilities.
TEST(voice_activity_stream) {
    sl::Model model = load_audio_task_model("VAD_STREAM_MODEL", home() / "models/audio-models/silero-vad/silero-vad-v6.3.gguf", "voice-activity");
    sl::Audio audio = audio_task_recording();
    CHECK(audio.channels == 1);
    std::vector<float> expected = model.detect_voice(audio).probabilities;
    CHECK(expected.size() > 100);
    sl::VoiceActivityStream stream = model.create_voice_activity_stream(audio.sample_rate);
    sl::VoiceActivityStreamInfo info = stream.info();
    CHECK(info.sample_rate == audio.sample_rate && info.detector_sample_rate == audio.sample_rate && info.frame_samples > 0);
    CHECK(std::fabs(info.frame_ms - info.frame_samples * 1000.0 / info.detector_sample_rate) < 1e-6);
    const size_t pieces[] = {1, 300, 777, 4096, 5003};
    std::vector<float> actual;
    for (size_t position = 0, i = 0; position < audio.samples.size(); ++i) {
        size_t count = std::min(pieces[i % 5], audio.samples.size() - position);
        size_t needed = stream.frame_count(count);
        std::vector<float> piece = stream.push(audio.samples.data() + position, count);
        CHECK(piece.size() == needed);
        actual.insert(actual.end(), piece.begin(), piece.end());
        position += count;
    }
    std::vector<float> last = stream.flush();
    CHECK(last.size() <= 2);
    actual.insert(actual.end(), last.begin(), last.end());
    CHECK(actual.size() == expected.size());
    for (size_t i = 0; i < std::min(actual.size(), expected.size()); ++i) {
        CHECK(std::fabs(actual[i] - expected[i]) < 1e-5f);
    }
    // Flush started over; reset() drops what was pushed: the same audio again gives the same probabilities.
    stream.push(audio.samples.data(), 1000);
    stream.reset();
    std::vector<float> again = stream.push(audio.samples);
    std::vector<float> tail = stream.flush();
    again.insert(again.end(), tail.begin(), tail.end());
    CHECK(again.size() == expected.size() && std::fabs(again.back() - expected.back()) < 1e-5f);
    sl::VoiceActivityStream moved = std::move(stream);
    CHECK(moved.handle() != nullptr && stream.handle() == nullptr);
    CHECK(expect_error([&] { stream.reset(); }).status() == sl::Status::invalid_state);
    model.unload();
    CHECK(expect_error([&] { moved.push(audio.samples); }).status() == sl::Status::invalid_state);
}

TEST(codec_round_trip) {
    sl::Model model = load_audio_task_model("CODEC_MODEL", home() / "models/python-tests/encodec.slm", "audio-codec");
    sl::Audio audio = audio_task_recording();
    sl::AudioCodecOptions options;
    options.codebooks = 4;
    sl::AudioCodes codes = model.encode_audio(audio, options);
    CHECK(codes.codebooks == 4 && codes.frames > 0 && codes.codebook_size > 0 && codes.sample_rate > 0);
    CHECK(codes.codes.size() == codes.codebooks * codes.frames);
    CHECK(codes.codebook_data(3) != nullptr && codes.codebook_data(4) == nullptr);
    sl::GeneratedAudio decoded = model.decode_audio(codes);
    CHECK(decoded.audio.sample_rate == codes.sample_rate && decoded.audio.frames() > 0);
    sl::AudioCodes mine;
    mine.codebooks = codes.codebooks;
    mine.frames = codes.frames;
    mine.codes = codes.codes;
    mine.scales = codes.scales;
    CHECK(model.decode_audio(mine).audio.samples == decoded.audio.samples);
    sl::AudioCodes shorter;
    shorter.codebooks = 2;
    shorter.frames = 2;
    shorter.codes = {1, 2, 3};
    CHECK(expect_error([&] { model.decode_audio(shorter); }).status() == sl::Status::invalid_argument);
}

TEST(generate_audio) {
    sl::Model model = load_audio_task_model("AUDIO_GENERATION_MODEL", home() / "models/python-tests/stable-audio.slm", "audio-generation");
    sl::AudioGenerationOptions options;
    options.duration_ms = 500;
    options.steps = 3;
    options.seed = 5;
    std::vector<sl::AudioProgress> progress;
    sl::GeneratedAudio result = model.generate_audio("rain on a roof", options, [&](const sl::AudioProgress &p) { progress.push_back(p); });
    CHECK(result.seed == 5 && result.audio.frames() > 0 && result.audio.sample_rate > 0);
    CHECK(!progress.empty() && std::fabs(progress.back().fraction - 1.0) < 1e-6);
    CHECK(model.generate_audio("rain on a roof", options).audio.samples == result.audio.samples);
    bool thrown = false;
    try {
        model.generate_audio("rain", options, [](const sl::AudioProgress &) { throw std::runtime_error("stop"); });
    } catch (const std::runtime_error &e) {
        thrown = std::string(e.what()) == "stop";
    }
    CHECK(thrown);
}

TEST(audio_embeddings) {
    sl::Model model = load_audio_task_model("AUDIO_EMBED_MODEL", std::nullopt, "audio-embedding");
    sl::Audio tone = audio_task_tone(2.0f, 48000);
    sl::AudioEmbeddingOptions options;
    options.long_audio = sl::LongAudio::average;
    sl::Embeddings audio = model.embed_audio(tone, options);
    sl::Embeddings texts = model.embed_audio_text({"a pure sine tone", "a dog barking"});
    CHECK(audio.size() == 1 && texts.size() == 2 && audio.dimensions == texts.dimensions);
    std::vector<float> values;
    sl::Output output = sl::Output::vector(values);
    sl::Embeddings into = model.embed_audio_into(tone, output, options);
    CHECK(into.values.empty() && values == audio.values);
    sl::AudioClassificationOptions classify;
    classify.top_k = 2;
    sl::AudioClassification result = model.classify_audio(tone, {"a dog barking", "a beep"}, classify);
    CHECK(result.labels.size() == 2 && result.label() != nullptr);
    CHECK(std::fabs(result.labels[0].score + result.labels[1].score - 1.0f) < 1e-3f);
}

TEST(identify_language_checks_its_arguments) {
    // Created, never loaded: the binding refuses these before the native call.
    sl::Model model = engine().create_model(sl::ModelOptions(
        audio_task_model("LANGUAGE_ID_MODEL", home() / "models/audio-models/lang-id-voxlingua107-ecapa.slm"), "spoken-language-identification"));
    sl::LanguageIdOptions options;
    options.candidates = {std::string("e\0n", 3)};
    CHECK(expect_error([&] { model.identify_language(audio_task_tone(1.0f, 16000), options); }).status() == sl::Status::invalid_argument);
}

TEST(identify_language) {
    sl::Model model = load_audio_task_model("LANGUAGE_ID_MODEL", home() / "models/audio-models/lang-id-voxlingua107-ecapa.slm",
                                            "spoken-language-identification");
    sl::Audio audio = audio_task_recording();
    sl::Audio french = sl::read_wav(need_file("SHARPLIGHT_TEST_FRENCH_WAV", home() / "models/audio/fleurs-fr-1913-cut.wav"));
    sl::LanguageIdOptions top;
    top.top_k = 3;
    sl::LanguageIdentification result = model.identify_language(audio, top);
    CHECK(result.language() != nullptr && *result.language() == "en");
    CHECK(result.languages.size() == 3 && result.total_ms > 0);
    CHECK(result.languages[0].score > 0.5f && result.languages[0].score >= result.languages[1].score);
    sl::LanguageIdentification everything = model.identify_language(french);
    CHECK(everything.language() != nullptr && *everything.language() == "fr" && everything.languages.size() > 100);
    sl::LanguageIdOptions restricted;
    restricted.candidates = {"de", "en-US"};
    sl::LanguageIdentification chosen = model.identify_language(audio, restricted);
    CHECK(chosen.languages.size() == 2 && chosen.languages[0].label == "en-US" && chosen.languages[1].label == "de");
    CHECK(std::fabs(chosen.languages[0].score + chosen.languages[1].score - 1.0f) < 1e-4f);
    sl::LanguageIdOptions unknown;
    unknown.candidates = {"klingon"};
    CHECK(expect_error([&] { model.identify_language(audio_task_tone(1.0f, 16000), unknown); }).status() == sl::Status::invalid_argument);
}

TEST(separate_audio) {
    sl::Model model = load_audio_task_model("SEPARATION_MODEL", std::nullopt, "audio-separation");
    sl::Audio tone = audio_task_tone(1.0f, 44100);
    int reports = 0;
    sl::Separation result = model.separate_audio(tone, {}, [&](const sl::AudioProgress &) { ++reports; });
    CHECK(result.stems.size() >= 2 && !result.stems[0].name.empty() && result.stems[0].audio.frames() > 0 && reports > 0);
    CHECK(result.stem(result.stems[0].name) == &result.stems[0]);
}

TEST(generate_music) {
    sl::Model model = load_audio_task_model("MUSIC_MODEL", std::nullopt, "music-generation");
    int pieces = 0;
    sl::MusicOptions options;
    options.duration_ms = 1000;
    options.seed = 1;
    sl::GeneratedAudio result = model.generate_music("lo-fi beat", options, {}, [&](const sl::AudioChunk &) { ++pieces; });
    CHECK(result.audio.frames() > 0 && pieces > 0);
}

// ---- Vision (#2116) ----

std::string vision_model_path(const char *name, const char *file) {
    std::string test = std::string("SHARPLIGHT_TEST_") + name;
    if (!env(test.c_str()).empty()) {
        return need_file(test.c_str(), std::nullopt);
    }
    std::string smoke = std::string("SHARPLIGHT_SMOKE_") + name;
    if (!env(smoke.c_str()).empty()) {
        return need_file(smoke.c_str(), std::nullopt);
    }
    return need_file(test.c_str(), home() / "models/vision/slm" / file);
}

sl::Model load_vision(const char *name, const char *file, const char *task) {
    std::string path = vision_model_path(name, file);
    sl::ModelOptions options(path);
    options.device = device();
    options.task = task;
    return engine().load_model(options);
}

/// 320x240: a red 120x120 square on a blue-green gradient.
sl::Image vision_picture() {
    const uint32_t width = 320;
    const uint32_t height = 240;
    std::vector<uint8_t> pixels;
    pixels.reserve(width * height * 3);
    for (uint32_t y = 0; y < height; ++y) {
        for (uint32_t x = 0; x < width; ++x) {
            if (x >= 100 && x < 220 && y >= 60 && y < 180) {
                pixels.insert(pixels.end(), {200, 40, static_cast<uint8_t>(40 + x / 2)});
            } else {
                pixels.insert(pixels.end(), {0, static_cast<uint8_t>(y / 2), static_cast<uint8_t>(x / 2)});
            }
        }
    }
    return sl::Image::rgb(width, height, std::move(pixels));
}

sl::Image vision_bgra(const sl::Image &image) {
    std::vector<uint8_t> pixels;
    for (size_t i = 0; i + 2 < image.pixels.size(); i += 3) {
        pixels.insert(pixels.end(), {image.pixels[i + 2], image.pixels[i + 1], image.pixels[i], 255});
    }
    return sl::Image(image.width, image.height, sl::PixelFormat::bgra8, std::move(pixels));
}

float vision_norm(const float *v, size_t n) {
    float sum = 0;
    for (size_t i = 0; i < n; ++i) {
        sum += v[i] * v[i];
    }
    return std::sqrt(sum);
}

TEST(vision_classify_image) {
    sl::Model model = load_vision("IMAGE_CLASSIFY_MODEL", "resnet-18.slm", "image-classification");
    sl::VisionOptions options;
    options.top_k = 3;
    sl::ImageClassification result = model.classify_image(vision_picture(), {}, options);
    CHECK(result.labels.size() == 3 && result.label() != nullptr && !result.label()->empty());
    CHECK(result.labels[0].score >= result.labels[1].score && result.labels[1].score >= result.labels[2].score);
    options.top_k = -1;
    CHECK(model.classify_image(vision_picture(), {}, options).labels.size() > 100);
    options.top_k = 1;
    sl::ImageClassification same = model.classify_image(vision_bgra(vision_picture()), {}, options);
    CHECK(same.labels[0].index == result.labels[0].index);
    CHECK(expect_error([&] { model.estimate_depth(vision_picture()); }).status() == sl::Status::model_unsupported);
    sl::Image shorty = sl::Image::rgb(4, 4, std::vector<uint8_t>(10));
    CHECK(expect_error([&] { model.classify_image(shorty); }).status() == sl::Status::invalid_argument);
}

TEST(vision_image_embeddings_and_zero_shot) {
    sl::Model model = load_vision("IMAGE_EMBED_MODEL", "siglip-base-patch16-224.slm", "image-embedding");
    sl::Embeddings images = model.embed_images({vision_picture(), vision_bgra(vision_picture())});
    sl::Embeddings texts = model.embed_image_texts({"a red square", "a photo of a dog"});
    CHECK(images.size() == 2 && texts.size() == 2 && images.dimensions == texts.dimensions && images.dimensions > 0);
    CHECK(std::fabs(vision_norm(images.data(0), images.dimensions) - 1.0f) < 1e-3f);
    for (uint32_t i = 0; i < images.dimensions; ++i) {
        CHECK(std::fabs(images.data(0)[i] - images.data(1)[i]) < 1e-3f);
    }
    sl::VisionOptions raw;
    raw.no_normalize = true;
    sl::Embeddings unnormalized = model.embed_images({vision_picture()}, raw);
    CHECK(unnormalized.size() == 1 && std::fabs(vision_norm(unnormalized.data(0), unnormalized.dimensions) - 1.0f) > 1e-3f);
    sl::ImageClassification zero_shot = model.classify_image(vision_picture(), {"a photo of a dog", "a red square"});
    CHECK(zero_shot.label() != nullptr && *zero_shot.label() == "a red square" && zero_shot.labels[0].index == 1);
}

TEST(vision_detect_objects) {
    sl::Model model = load_vision("DETECT_MODEL", "rtdetr-r18vd.slm", "object-detection");
    sl::VisionOptions options;
    options.score_threshold = 0.1f;
    options.max_detections = 5;
    sl::Detection result = model.detect_objects(vision_picture(), options);
    CHECK(!result.objects.empty() && result.objects.size() <= 5);
    const sl::DetectedObject &best = result.objects[0];
    CHECK(!best.label.empty() && best.score >= 0.1f && best.score <= 1.0f && best.width > 0);
    CHECK(best.x + best.width <= 320.5f);
    for (const sl::DetectedObject &o : result.objects) {
        CHECK(o.score >= 0.1f);
    }
}

TEST(vision_estimate_depth) {
    sl::Model model = load_vision("DEPTH_MODEL", "depth-anything-v2-small.slm", "depth-estimation");
    sl::Depth depth = model.estimate_depth(vision_picture());
    CHECK(depth.width == 320 && depth.height == 240 && depth.values.size() == 320u * 240u);
    CHECK(depth.min < depth.max && depth.at(0, 0) >= depth.min && depth.at(0, 0) <= depth.max);
    sl::VisionOptions options;
    options.model_size = true;
    sl::Depth small = model.estimate_depth(vision_picture(), options);
    CHECK(small.values.size() == static_cast<size_t>(small.width) * static_cast<size_t>(small.height));
}

TEST(vision_segment_image) {
    sl::Model model = load_vision("SEGMENT_MODEL", "sam2.1-hiera-tiny.slm", "image-segmentation");
    const double square = 120.0 * 120.0;
    sl::Segmentation result = model.segment_image(vision_picture(), sl::SegmentPrompt::point(160, 120));
    CHECK(result.masks.size() > 1 && result.masks[0].score >= result.masks.back().score);
    const sl::SegmentMask &best = result.masks[0];
    CHECK(best.mask.width == 320 && best.mask.height == 240 && best.mask.format == sl::PixelFormat::gray8);
    CHECK_MSG(std::fabs(static_cast<double>(best.area) - square) < square * 0.1, best.area);
    uint64_t set = 0;
    for (uint8_t v : best.mask.pixels) {
        set += v != 0 ? 1 : 0;
    }
    CHECK(set == best.area);

    sl::VisionOptions single;
    single.single_mask = true;
    sl::EncodedImage encoded = model.encode_image(vision_picture());
    CHECK(encoded.size() == std::make_pair(320, 240));
    sl::Segmentation one = encoded.segment(sl::SegmentPrompt::point(160, 120), single);
    CHECK(one.masks.size() == 1 && std::fabs(static_cast<double>(one.masks[0].area) - square) < square * 0.1);
    sl::Segmentation boxed = encoded.segment(sl::SegmentPrompt::bbox(100, 60, 220, 180), single);
    CHECK(std::fabs(static_cast<double>(boxed.masks[0].area) - square) < square * 0.1);
    sl::EncodedImage other = encoded;
    uint64_t area = 0;
    std::thread worker([&] { area = other.segment(sl::SegmentPrompt::point(160, 120), single).masks[0].area; });
    worker.join();
    CHECK(area == one.masks[0].area);
    CHECK(expect_error([&] { model.segment_image(vision_picture(), sl::SegmentPrompt()); }).status() == sl::Status::invalid_argument);

    // Unloading the model invalidates the encoding; releasing it afterwards is still fine.
    model.unload(0);
    CHECK(expect_error([&] { encoded.size(); }).status() == sl::Status::invalid_state);
}

TEST(vision_segment_semantic) {
    sl::Model model = load_vision("SEMANTIC_MODEL", "segformer-b0-ade-512.slm", "image-segmentation-semantic");
    sl::VisionOptions options;
    options.logits = true;
    sl::SemanticSegmentation result = model.segment_semantic(vision_picture(), options);
    CHECK(result.width == 320 && result.height == 240 && result.classes.size() == 320u * 240u);
    CHECK(result.class_count > 1 && result.class_names.size() == static_cast<size_t>(result.class_count));
    for (size_t i = 0; i < result.classes.size(); i += 97) {
        CHECK(result.classes[i] >= 0 && result.classes[i] < result.class_count);
    }
    CHECK(result.logits.size() == static_cast<size_t>(result.class_count) * static_cast<size_t>(result.logits_width) *
                                      static_cast<size_t>(result.logits_height));
    CHECK(result.class_name(result.class_at(0, 0)) != nullptr);
}

TEST(vision_recognize_text) {
    sl::Model model = load_vision("OCR_MODEL", "pp-ocrv5-mobile.slm", "ocr");
    // A white canvas with black bars: no font rendering here, so only the result's shape is checked.
    const uint32_t w = 480;
    const uint32_t h = 96;
    std::vector<uint8_t> pixels(w * h * 3, 255);
    for (uint32_t y = 30; y < 66; ++y) {
        for (uint32_t x = 40; x < 440; ++x) {
            if (x % 24 < 12) {
                size_t i = (static_cast<size_t>(y) * w + x) * 3;
                pixels[i] = pixels[i + 1] = pixels[i + 2] = 0;
            }
        }
    }
    sl::TextRecognition result = model.recognize_text(sl::Image::rgb(w, h, std::move(pixels)));
    CHECK(result.total_ms > 0);
    for (const sl::TextRegion &r : result.regions) {
        CHECK(!r.confidence || (*r.confidence >= 0.0f && *r.confidence <= 1.0f));
    }
}

TEST(vision_upscale_image) {
    sl::Model model = load_vision("UPSCALE_MODEL", "real-esrgan-x4plus.slm", "image-upscaling");
    sl::Image picture = vision_picture();
    sl::Image small = sl::Image::rgb(48, 32, std::vector<uint8_t>(picture.pixels.begin(), picture.pixels.begin() + 48 * 32 * 3));
    sl::Upscaled result = model.upscale_image(small);
    uint32_t s = static_cast<uint32_t>(result.scale);
    CHECK(s > 1 && result.image.width == 48 * s && result.image.height == 32 * s);
    CHECK(result.image.pixels.size() == static_cast<size_t>(48 * 32 * 3) * s * s);
}

// ---- Generation (#2116) ----

namespace {

sl::Model load_task_model(const char *name, const std::optional<fs::path> &fallback, const char *task) {
    std::string path;
    for (const char *prefix : {"SHARPLIGHT_TEST_", "SHARPLIGHT_SMOKE_"}) {
        std::string value = env((std::string(prefix) + name).c_str());
        if (!value.empty()) {
            path = value;
            break;
        }
    }
    if (path.empty()) {
        if (!fallback) {
            throw Skip{std::string("SHARPLIGHT_TEST_") + name + " is not set"};
        }
        path = fallback->string();
    }
    if (!fs::exists(path)) {
        throw Skip{std::string(name) + ": " + path + " is missing"};
    }
    sl::ModelOptions options(path, task);
    options.device = device();
    return engine().load_model(options);
}

sl::ImageGenerationOptions small_image(std::optional<uint64_t> seed) {
    sl::ImageGenerationOptions options;
    options.width = 64;
    options.height = 64;
    options.steps = 2;
    options.seed = seed;
    return options;
}

sl::Model image_model() {
    return load_task_model("IMAGE_MODEL", home() / "models/python-tests/tiny-flux.slm", "image-generation");
}

TEST(generate_image) {
    sl::Model model = image_model();
    sl::ImageGenerationInfo info = model.image_generation_info();
    CHECK(info.width > 0 && info.steps > 0 && info.sampler.has_value());
    CHECK(info.size_multiple > 0 && 64 % info.size_multiple == 0); // the 64-pixel runs below are multiples of it
    std::vector<sl::GenerationProgress> progress;
    sl::ImageGenerationOptions options = small_image(7);
    options.count = 2;
    options.preview_interval = 1;
    sl::GeneratedImages result = model.generate_image("a cat", options, [&](const sl::GenerationProgress &p) { progress.push_back(p); });
    CHECK(result.images.size() == 2 && result.seed == 7);
    for (const sl::Image &image : result.images) {
        CHECK(image.width == 64 && image.height == 64 && image.format == sl::PixelFormat::rgb8 && image.pixels.size() == 64 * 64 * 3);
    }
    bool denoising = false;
    bool previews = false;
    for (const sl::GenerationProgress &p : progress) {
        denoising = denoising || (p.phase == sl::GenerationPhase::denoising && p.total_steps > 0);
        previews = previews || !p.previews.empty();
    }
    CHECK(denoising && previews && progress.back().fraction > 0.0);
    sl::GeneratedImages again = model.generate_image("a cat", small_image(7));
    CHECK(again.images[0].pixels == result.images[0].pixels);
}

TEST(image_to_image) {
    sl::Model model = image_model();
    std::vector<uint8_t> pixels(64 * 64 * 3);
    for (size_t i = 0; i < pixels.size(); ++i) {
        pixels[i] = static_cast<uint8_t>(i);
    }
    sl::ImageGenerationOptions options;
    options.image = sl::Image::rgb(64, 64, pixels);
    options.strength = 0.5f;
    options.steps = 2;
    options.seed = 1;
    sl::GeneratedImages result = model.generate_image("a cat", options);
    CHECK(result.images.size() == 1 && result.images[0].width == 64 && result.images[0].height == 64);
}

TEST(generation_callback_exception_and_cancellation) {
    sl::Model model = image_model();
    bool caught = false;
    try {
        model.generate_image("a cat", small_image(std::nullopt), [](const sl::GenerationProgress &) { throw std::runtime_error("stop here"); });
    } catch (const std::runtime_error &e) {
        caught = std::string(e.what()) == "stop here";
    }
    CHECK(caught);
    sl::Cancellation cancelled;
    cancelled.cancel();
    sl::ImageGenerationOptions options = small_image(std::nullopt);
    options.cancellation = cancelled;
    CHECK(expect_error([&] { model.generate_image("a cat", options); }).status() == sl::Status::cancelled);
    sl::Cancellation cancellation;
    options.cancellation = cancellation;
    sl::Error error = expect_error([&] { model.generate_image("a cat", options, [&](const sl::GenerationProgress &) { cancellation.cancel(); }); });
    CHECK_MSG(error.status() == sl::Status::cancelled, error.what());
    options.negative_prompt = std::string("a\0b", 3);
    options.cancellation.reset();
    CHECK(expect_error([&] { model.generate_image("a cat", options); }).status() == sl::Status::invalid_argument);
}

TEST(generate_video) {
    sl::Model model = load_task_model("VIDEO_MODEL", home() / "models/python-tests/cogvideo.slm", "video-generation");
    sl::VideoGenerationInfo info = model.video_generation_info();
    CHECK(info.size_multiple > 0 && info.frame_step > 0);
    int32_t size = 2 * info.size_multiple;
    std::vector<sl::GenerationPhase> phases;
    sl::VideoGenerationOptions options;
    options.width = size;
    options.height = size;
    options.frames = 1 + info.frame_step;
    options.steps = 2;
    options.seed = 3;
    sl::Video video = model.generate_video("a cat", options, [&](const sl::GenerationProgress &p) { phases.push_back(p.phase); });
    CHECK(!video.frames.empty() && video.seed == 3 && video.frames_per_second > 0.0);
    CHECK(video.frames[0].width == static_cast<uint32_t>(size) && video.frames[0].height == static_cast<uint32_t>(size));
    auto seen = [&](sl::GenerationPhase phase) { return std::find(phases.begin(), phases.end(), phase) != phases.end(); };
    CHECK(seen(sl::GenerationPhase::denoising) && seen(sl::GenerationPhase::decoding));
}

TEST(image_to_video) {
    sl::Model model = load_task_model("VIDEO_I2V_MODEL", home() / "models/python-tests/cogvideo-i2v.slm", "video-generation");
    sl::VideoGenerationInfo info = model.video_generation_info();
    CHECK(info.image);
    sl::VideoGenerationOptions options;
    options.image = sl::Image::filled(64, 64, sl::PixelFormat::rgb8, {128, 128, 128});
    options.frames = 1 + info.frame_step;
    options.steps = 2;
    options.seed = 1;
    CHECK(!model.generate_video("a cat", options).frames.empty());
}

TEST(enhance_video) {
    sl::Model model = load_task_model("ENHANCE_MODEL", std::nullopt, "video-enhancement");
    sl::VideoEnhancementInfo info = model.video_enhancement_info();
    std::vector<uint8_t> pixels(32 * 32 * 3);
    for (size_t i = 0; i < pixels.size(); ++i) {
        pixels[i] = static_cast<uint8_t>(i);
    }
    sl::Image frame = sl::Image::rgb(32, 32, pixels);
    int reports = 0;
    sl::VideoEnhancementOptions options;
    options.scale = 2.0f;
    options.seed = 1;
    sl::Video video = model.enhance_video({frame, frame}, options, [&](const sl::GenerationProgress &) { ++reports; });
    CHECK(!video.frames.empty() && video.frames[0].width == 64 && video.frames[0].height == 64 && reports > 0);
    CHECK(info.size_multiple > 0);
}

TEST(generate_mesh) {
    sl::Model model = load_task_model("MESH_MODEL", std::nullopt, "3d-generation");
    sl::MeshGenerationInfo info = model.mesh_generation_info();
    std::vector<uint8_t> pixels(64 * 64 * 3);
    for (size_t i = 0; i < pixels.size(); ++i) {
        size_t x = (i / 3) % 64;
        pixels[i] = x >= 16 && x < 48 ? 200 : 30;
    }
    std::vector<sl::MeshView> views;
    if (info.takes_images) {
        views.emplace_back(sl::Image::rgb(64, 64, pixels));
    }
    sl::MeshGenerationOptions options;
    if (!info.takes_images) {
        options.prompt = "a cube";
    }
    options.seed = 1;
    options.resolution = 64;
    options.glb = true;
    std::vector<double> fractions;
    sl::Mesh mesh = model.generate_mesh(views, options, [&](const sl::GenerationProgress &p) { fractions.push_back(p.fraction); });
    CHECK(mesh.vertex_count() > 0 && mesh.positions.size() == 3 * mesh.vertex_count());
    if (!mesh.point_cloud) {
        CHECK(mesh.triangle_count() > 0 && mesh.glb.size() > 4 && std::string(mesh.glb.begin(), mesh.glb.begin() + 4) == "glTF");
    }
    CHECK(!fractions.empty());
    for (double f : fractions) {
        CHECK(f >= 0.0 && f <= 1.0);
    }
}

} // namespace

// ---- Live transcription, speech conversations, video chat parts, Output overloads (#2116) ----

sl::Model recognizer() {
    std::string path = need_file("SHARPLIGHT_TEST_SPEECH_MODEL", home() / "models/whisper-gguf/handy-computer/whisper-tiny-Q8_0.gguf");
    sl::ModelOptions options(path, "speech-recognition");
    options.device = device();
    return engine().load_model(options);
}

sl::Audio recording() {
    return sl::read_wav(need_file("SHARPLIGHT_TEST_SPEECH_WAV", home() / "models/audio/jfk.wav"));
}

std::string lowercase(std::string text) {
    for (char &c : text) {
        c = static_cast<char>(std::tolower(static_cast<unsigned char>(c)));
    }
    return text;
}

sl::LiveTranscriptionOptions english() {
    sl::LiveTranscriptionOptions options;
    options.language = "en";
    return options;
}

/// Pushes a recording in half-second pieces (faster than real time).
template <class Session>
void push_in_pieces(const Session &session, const sl::Audio &audio) {
    size_t step = audio.sample_rate / 2;
    for (size_t frame = 0; frame < audio.frames(); frame += step) {
        size_t frames = std::min(step, audio.frames() - frame);
        session.push(audio.samples.data() + frame * audio.channels, frames, audio.sample_rate, audio.channels);
    }
}

TEST(live_transcription_with_a_callback) {
    sl::Audio audio = recording();
    sl::Model model = recognizer();
    std::mutex mutex;
    std::vector<sl::TranscriptUpdate> updates;
    std::atomic<bool> on_this_thread{false};
    std::thread::id caller = std::this_thread::get_id();
    sl::LiveTranscriptionOptions options = english();
    options.update_interval_ms = 500;
    options.on_update = [&](const sl::TranscriptUpdate &u) {
        if (std::this_thread::get_id() == caller) {
            on_this_thread = true;
        }
        std::lock_guard<std::mutex> lock(mutex);
        updates.push_back(u);
    };
    sl::LiveTranscription live = model.transcribe_live(options);
    push_in_pieces(live, audio);
    std::string text = live.finish();
    CHECK_MSG(lowercase(text).find("country") != std::string::npos, text);
    CHECK(live.finished());
    CHECK(!on_this_thread);
    std::string finals;
    for (const sl::TranscriptUpdate &u : updates) {
        if (u.is_final()) {
            finals += u.text;
            CHECK(u.end_ms >= u.start_ms && u.received_ms > 0);
        }
    }
    CHECK(finals == text);
    CHECK(live.text() == text);
    CHECK(expect_error([&] { live.push(audio); }).status() == sl::Status::invalid_state);
    CHECK(expect_error([&] { live.finish(); }).status() == sl::Status::invalid_state);
    CHECK(expect_error([&] { live.poll(); }).status() == sl::Status::invalid_state);
}

TEST(live_transcription_polled) {
    sl::Audio audio = recording();
    sl::Model model = recognizer();
    sl::LiveTranscriptionOptions options = english();
    options.no_partials = true;
    sl::LiveTranscription live = model.transcribe_live(options);
    live.push(audio);
    std::string text = live.finish();
    std::string finals;
    for (const sl::TranscriptUpdate &u : live.poll()) {
        CHECK(u.is_final());
        finals += u.text;
    }
    CHECK(finals == text);
    CHECK(live.poll().empty());
    CHECK_MSG(lowercase(text).find("country") != std::string::npos, text);
}

TEST(live_transcription_cancelled_and_destroyed) {
    sl::Audio audio = recording();
    sl::Model model = recognizer();
    sl::Cancellation cancellation;
    sl::LiveTranscriptionOptions options = english();
    options.cancellation = cancellation;
    sl::LiveTranscription live = model.transcribe_live(options);
    live.push(audio);
    cancellation.cancel();
    CHECK(expect_error([&] { live.finish(); }).status() == sl::Status::cancelled);

    // Destroyed unfinished: stopped and released, so the model takes another one; a second start meanwhile is refused.
    {
        sl::LiveTranscription first = model.transcribe_live(english());
        first.push(audio);
        CHECK(expect_error([&] { model.transcribe_live(english()); }).status() == sl::Status::invalid_state);
    }
    sl::LiveTranscription next = model.transcribe_live(english());
    next.push(audio);
    CHECK(lowercase(next.finish()).find("country") != std::string::npos);
}

TEST(live_transcription_callback_exception_is_rethrown) {
    sl::Audio audio = recording();
    sl::Model model = recognizer();
    std::atomic<int> calls{0};
    sl::LiveTranscriptionOptions options = english();
    options.update_interval_ms = 500;
    options.on_update = [&](const sl::TranscriptUpdate &) {
        ++calls;
        throw std::runtime_error("from the callback");
    };
    sl::LiveTranscription live = model.transcribe_live(options);
    try {
        push_in_pieces(live, audio);
    } catch (const sl::Error &e) {
        CHECK(e.status() == sl::Status::cancelled); // the exception stopped it
    }
    bool thrown = false;
    try {
        live.finish();
    } catch (const std::runtime_error &e) {
        thrown = std::string(e.what()) == "from the callback";
    }
    CHECK(thrown);
    CHECK(calls == 1);
}

TEST(live_transcription_moved_session_keeps_working) {
    sl::Audio audio = recording();
    sl::LiveTranscription live = [&] {
        sl::Model model = recognizer(); // the session keeps the model alive
        return model.transcribe_live(english());
    }();
    sl::LiveTranscription moved = std::move(live);
    moved.push(audio);
    CHECK(lowercase(moved.finish()).find("country") != std::string::npos);
}

sl::Model omni(const char *variable, const char *file) {
    std::string path = need_file(variable, home() / "models/slm" / file);
    sl::ModelOptions options(path);
    options.device = device();
    options.context_length = 2048;
    return engine().load_model(options);
}

TEST(video_chat_part) {
    sl::Model model = omni("SHARPLIGHT_TEST_VIDEO_CHAT_MODEL", "tiny-random-qwen2_5-omni.slm");
    std::vector<sl::Image> frames;
    for (uint8_t i = 0; i < 4; ++i) {
        frames.push_back(sl::Image::filled(56, 56, sl::PixelFormat::rgb8, {static_cast<uint8_t>(40 * i), static_cast<uint8_t>(40 * i),
                                                                          static_cast<uint8_t>(40 * i)}));
    }
    auto request = [](std::vector<sl::ChatPart> parts) {
        sl::ChatRequest r({sl::ChatMessage::with_parts("user", std::move(parts))});
        r.max_tokens = 4;
        r.temperature = 0;
        return r;
    };
    sl::ChatResult plain = model.chat(request({sl::ChatPart::from_text("Describe the video.")}));
    sl::ChatResult video = model.chat(request({sl::ChatPart::video(frames, 2.0), sl::ChatPart::from_text("Describe the video.")}));
    CHECK_MSG(video.prompt_tokens > plain.prompt_tokens + 8, video.prompt_tokens << " vs " << plain.prompt_tokens);
    CHECK(video.generated_tokens > 0);
    // The same frames as BGRA (copied from a padded bitmap) give the same prompt and answer.
    std::vector<sl::Image> bgra;
    for (const sl::Image &f : frames) {
        std::vector<uint8_t> padded;
        for (uint32_t y = 0; y < 56; ++y) {
            for (uint32_t x = 0; x < 56; ++x) {
                const uint8_t *p = f.pixel(x, y);
                padded.insert(padded.end(), {p[2], p[1], p[0], 255});
            }
            padded.insert(padded.end(), 16, 0);
        }
        bgra.push_back(sl::Image::copy_of(padded.data(), 56, 56, sl::PixelFormat::bgra8, 56 * 4 + 16));
    }
    sl::ChatResult same = model.chat(request({sl::ChatPart::video(bgra, 2.0), sl::ChatPart::from_text("Describe the video.")}));
    CHECK(same.prompt_tokens == video.prompt_tokens && same.text == video.text);
    sl::Error error = expect_error([&] { model.chat(request({sl::ChatPart::video(frames, 0.0)})); });
    CHECK(error.status() == sl::Status::invalid_argument);
    CHECK_MSG(std::string(error.what()).find("frames_per_second") != std::string::npos, error.what());
    sl::Image short_frame = frames[0];
    short_frame.pixels.resize(10);
    CHECK(expect_error([&] { model.chat(request({sl::ChatPart::video({short_frame}, 2.0)})); }).status() ==
          sl::Status::invalid_argument);
}

TEST(speech_conversation) {
    // The random-weight tiny Qwen2.5-Omni with its talker and token2wav (turn-based). Its random reply does not end on its own, so the
    // conversation is cancelled after a few audio chunks.
    sl::Audio audio = recording();
    sl::Model model = omni("SHARPLIGHT_TEST_SPEAKING_MODEL", "tiny-random-qwen2_5-omni-speech.slm");
    std::mutex mutex;
    size_t chunks = 0;
    size_t frames = 0;
    std::string texts;
    sl::ConversationOptions options;
    options.seed = 1;
    sl::Cancellation stop;
    options.cancellation = stop;
    options.on_text = [&](std::string_view text, double time_ms) {
        std::lock_guard<std::mutex> lock(mutex);
        CHECK(time_ms >= 0);
        texts += std::string(text);
    };
    options.on_audio = [&](const sl::AudioChunk &chunk) {
        std::lock_guard<std::mutex> lock(mutex);
        CHECK(chunk.sample_rate > 0 && chunk.frames > 0);
        frames += chunk.frames;
        if (++chunks == 3) {
            stop.cancel();
        }
    };
    sl::SpeechConversation conversation = model.converse(options);
    CHECK(expect_error([&] { model.converse(options); }).status() == sl::Status::invalid_state);
    conversation.push(audio);
    CHECK(expect_error([&] { conversation.finish(); }).status() == sl::Status::cancelled);
    std::lock_guard<std::mutex> lock(mutex);
    CHECK(chunks >= 3 && frames > 0);
    CHECK(!texts.empty());
    CHECK(conversation.text() == texts);
    CHECK(expect_error([&] { conversation.poll(); }).status() == sl::Status::invalid_state);
}

TEST(speech_conversation_polled_and_destroyed) {
    sl::Audio audio = recording();
    sl::Model model = omni("SHARPLIGHT_TEST_SPEAKING_MODEL", "tiny-random-qwen2_5-omni-speech.slm");
    {
        // Destroyed unfinished: stopped (its own cancellation) and released, so the model takes the next one.
        sl::ConversationOptions options;
        options.seed = 1;
        sl::SpeechConversation conversation = model.converse(options);
        conversation.push(audio);
    }
    // Events without callbacks are queued. A turn-based model replies once the input is finished, so another thread polls while
    // finish() waits, and cancels once audio arrived.
    sl::ConversationOptions options;
    options.seed = 1;
    sl::SpeechConversation conversation = model.converse(options);
    conversation.push(audio);
    std::vector<sl::ConversationEvent> events;
    std::atomic<bool> done{false};
    std::thread poller([&] {
        while (!done) {
            for (sl::ConversationEvent &e : conversation.poll()) {
                bool is_audio = e.kind == sl::ConversationEvent::Kind::audio;
                events.push_back(std::move(e));
                if (is_audio) {
                    conversation.cancel();
                }
            }
            std::this_thread::sleep_for(std::chrono::milliseconds(20));
        }
    });
    sl::Error error = expect_error([&] { conversation.finish(); });
    done = true;
    poller.join();
    CHECK(error.status() == sl::Status::cancelled);
    for (sl::ConversationEvent &e : conversation.poll()) {
        events.push_back(std::move(e));
    }
    size_t audio_events = 0;
    for (const sl::ConversationEvent &e : events) {
        if (e.kind == sl::ConversationEvent::Kind::audio) {
            ++audio_events;
            CHECK(e.audio.sample_rate > 0 && !e.audio.samples.empty());
        }
    }
    CHECK(audio_events > 0);
}

TEST(embed_into_an_output) {
    sl::ModelOptions options(chat_model_path(), "text-embedding");
    options.device = device();
    sl::Model model = engine().load_model(options);
    std::vector<std::string> texts = {"The cat sat on the mat.", "Stocks fell sharply."};
    sl::Embeddings plain = model.embed(texts);
    std::vector<float> values;
    sl::Output output = sl::Output::vector(values);
    sl::Embeddings into = model.embed_into(texts, output);
    CHECK(into.size() == 2 && into.values.empty() && into.dimensions == plain.dimensions);
    CHECK(values.size() == plain.values.size());
    for (size_t i = 0; i < values.size(); ++i) {
        CHECK(std::fabs(values[i] - plain.values[i]) < 1e-5f);
    }
    CHECK(output.placed() == std::vector<size_t>{values.size()});
    // A buffer that is too small fails the call with the Output's error.
    std::vector<float> small(4);
    sl::Output too_small = sl::Output::buffer(small.data(), small.size());
    CHECK(expect_error([&] { model.embed_into(texts, too_small); }).status() == sl::Status::invalid_argument);
    // A refusing callback is out of memory; one that throws rethrows its exception.
    sl::Output refusing = sl::Output::with([](size_t) { return static_cast<float *>(nullptr); });
    CHECK(expect_error([&] { model.embed_into(texts, refusing); }).status() == sl::Status::out_of_memory);
    sl::Output throwing = sl::Output::with([](size_t) -> float * { throw std::runtime_error("no memory here"); });
    bool thrown = false;
    try {
        model.embed_into(texts, throwing);
    } catch (const std::runtime_error &e) {
        thrown = std::string(e.what()) == "no memory here";
    }
    CHECK(thrown);
}

TEST(synthesize_speech_into_an_output) {
    std::string path = need_file("SHARPLIGHT_TEST_TTS_MODEL", home() / "models/tts/pocket-tts-gguf/pocket-tts-english-f32.gguf");
    std::string projector =
        need_file("SHARPLIGHT_TEST_TTS_PROJECTOR", fs::path(path).parent_path() / "mmproj-pocket-tts-english-f32.gguf");
    sl::ModelOptions options(path, "speech-synthesis");
    options.projector = projector;
    options.device = device();
    sl::Model model = engine().load_model(options);
    sl::SpeechOptions speech_options;
    speech_options.seed = 1;
    std::vector<float> samples;
    sl::Output output = sl::Output::vector(samples);
    sl::Speech speech = model.synthesize_speech_into("Hello there.", output, speech_options);
    CHECK(speech.audio.samples.empty() && samples.size() > 1000);
    CHECK(speech.audio.sample_rate > 0);
}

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
