// Sharplight C++ bindings: image, video and 3D generation and video enhancement (docs/c-api.md, "Image generation", "Video generation",
// "Video enhancement", "3D generation") with progress callbacks (preview images) and cancellation. The pixels, frames, sound tracks and
// mesh arrays of the results are written straight into the result's vectors (an internal output allocator: no copy).
#pragma once

#include "tasks.hpp"

#include <cstdint>
#include <functional>
#include <optional>
#include <string>
#include <vector>

namespace sharplight {

/// What a generation is doing (sharplight_generation_phase).
enum class GenerationPhase : int32_t {
    /// Diffusion steps.
    denoising = SHARPLIGHT_GENERATION_DENOISING,
    /// Encoding the prompt and the input images.
    conditioning = SHARPLIGHT_GENERATION_CONDITIONING,
    /// Decoding latents to pixels (video: frames or tiles).
    decoding = SHARPLIGHT_GENERATION_DECODING,
    /// Video enhancement: encoding the input frames.
    encoding = SHARPLIGHT_GENERATION_ENCODING,
    /// Video enhancement: restoring the frames' latents.
    restoring = SHARPLIGHT_GENERATION_RESTORING,
    /// 3D generation: no steps, only a fraction.
    working = SHARPLIGHT_GENERATION_WORKING,
};

/// One progress report of an image, video or 3D generation (sharplight_generation_progress).
struct GenerationProgress {
    /// A value outside the enumerators is a phase of a newer library.
    GenerationPhase phase = GenerationPhase::denoising;
    /// Steps of the phase done.
    int32_t step = 0;
    /// Steps of the phase; 0 = unknown.
    int32_t total_steps = 0;
    /// 0..1, the phase's progress.
    double fraction = 0;
    /// RGB8 previews (the options' preview_interval; a video preview has several frames), copies; empty in most reports.
    std::vector<Image> previews;
};

/// Receives the progress of a generation, on the calling thread, one call at a time. May cancel the options' Cancellation. An exception
/// it throws ends the generation and is rethrown by the call.
using GenerationCallback = std::function<void(const GenerationProgress &)>;

/// What an image generation model does by default and supports (sharplight_image_generation_info).
struct ImageGenerationInfo {
    /// Default size.
    int32_t width = 0;
    int32_t height = 0;
    /// Default steps.
    int32_t steps = 0;
    float guidance_scale = 0;
    float image_guidance_scale = 0;
    float aesthetic_score = 0;
    /// The default sampler.
    std::optional<std::string> sampler;
    /// 0 = no reference images.
    int32_t max_reference_images = 0;
    /// ControlNets the model was loaded with.
    int32_t control_nets = 0;
    /// The modes of a union ControlNet (ImageControl::mode).
    std::vector<int32_t> control_modes;
    /// What a requested width / height must be a multiple of (64 SD 1.5 / 2.x, 32 SDXL, 16 FLUX / SD3 / ...); 0 = not known.
    int32_t size_multiple = 0;
    /// Classifier-free guidance: the negative prompt and guidance scale have an effect.
    bool guidance = false;
    /// ImageGenerationOptions::image_guidance_scale applies (instruction editing).
    bool image_guidance = false;
    /// ImageGenerationOptions::aesthetic_score applies.
    bool aesthetic = false;
    /// ImageGenerationOptions::tiny_autoencoder applies.
    bool tiny_autoencoder = false;
    /// ImageGenerationOptions::controls apply.
    bool control = false;
    /// An inpainting ControlNet: controls take the request's image and mask.
    bool inpainting_control = false;
    /// A latent ControlNet: ImageControl::half_byte_range applies.
    bool control_encoding = false;
};

/// One control condition (ControlNet) of an image generation (sharplight_image_control).
struct ImageControl {
    /// The condition image; nullopt = the request's image (inpainting ControlNets).
    std::optional<Image> image;
    /// Union ControlNets: one of ImageGenerationInfo::control_modes.
    std::optional<int32_t> mode;
    /// Conditioning scale; 0 = 1.
    float scale = 0;
    /// The fraction of the steps where the control starts, 0..1.
    float start = 0;
    /// ... and where it ends; 0 = 1.
    float end = 0;
    /// Latent ControlNets: encode the image as x * 255 * 0.5 + 0.5 instead of 2x - 1 (SD 3.5 Large canny).
    bool half_byte_range = false;

    ImageControl() = default;
    /// A control from `image` at `scale`.
    ImageControl(Image image_, float scale_) : image(std::move(image_)), scale(scale_) {}
};

/// Options of Model::generate_image (sharplight_image_generation_options; 0 / nullopt = the model's default).
struct ImageGenerationOptions {
    /// What not to generate (models with classifier-free guidance).
    std::optional<std::string> negative_prompt;
    /// A sampler name, e.g. "euler", "dpm++".
    std::optional<std::string> sampler;
    /// An input image: image-to-image (with `strength`), inpainting (with `mask`) or the image to edit (instruction editing models).
    std::optional<Image> image;
    /// Inpainting: white (255) = regenerate, black = keep; the size of `image` (GRAY8, or the first channel).
    std::optional<Image> mask;
    /// Reference images of editing models (ImageGenerationInfo::max_reference_images).
    std::vector<Image> reference_images;
    /// ControlNet conditions (ImageGenerationInfo::control).
    std::vector<ImageControl> controls;
    /// Reproducible noise (image i uses seed + i).
    std::optional<uint64_t> seed;
    /// Pixels; 0 = the model's default (or the input image's size).
    int32_t width = 0;
    int32_t height = 0;
    /// Denoising steps.
    int32_t steps = 0;
    /// Images to generate; 0 = 1.
    int32_t count = 0;
    /// With a progress callback: a low-resolution preview every n steps; 0 = none.
    int32_t preview_interval = 0;
    /// Classifier-free guidance (or the distilled guidance of FLUX dev); 0 = the default, 1 = off.
    float guidance_scale = 0;
    /// Instruction editing models: how closely to keep the input image.
    float image_guidance_scale = 0;
    /// Image-to-image: how much to change the input image, 0..1; 0 = 0.75.
    float strength = 0;
    /// SDXL refiner micro-conditioning.
    float aesthetic_score = 0;
    float negative_aesthetic_score = 0;
    /// Models with a refiner: the fraction of the steps where it takes over, 0..1; 0 = 0.8.
    float refiner_start = 0;
    /// Decode with the model's tiny autoencoder: faster, visibly lower fidelity.
    bool tiny_autoencoder = false;
    std::optional<Cancellation> cancellation;
};

/// The result of Model::generate_image (sharplight_image_generation_result).
struct GeneratedImages {
    /// RGB8, tightly packed.
    std::vector<Image> images;
    /// The seed of the first image (image i used seed + i): pass it back to reproduce the run.
    uint64_t seed = 0;
    double total_ms = 0;
};

/// What a video generation model does by default and supports (sharplight_video_generation_info).
struct VideoGenerationInfo {
    /// Defaults.
    int32_t width = 0;
    int32_t height = 0;
    int32_t frames = 0;
    int32_t steps = 0;
    double frames_per_second = 0;
    float guidance_scale = 0;
    /// Width and height must be multiples of it.
    int32_t size_multiple = 0;
    /// Frame counts the model takes are 1 + a multiple of it.
    int32_t frame_step = 0;
    std::optional<std::string> sampler;
    /// The default negative prompt.
    std::optional<std::string> negative_prompt;
    /// Takes a first frame (image-to-video).
    bool image = false;
    /// Needs one (an image-to-video model).
    bool requires_image = false;
    /// Takes a last frame.
    bool last_image = false;
    /// Dynamic guidance is on by default.
    bool dynamic_guidance = false;
};

/// Options of Model::generate_video (sharplight_video_generation_options; 0 / nullopt = the model's default).
struct VideoGenerationOptions {
    /// nullopt = the model's default negative prompt.
    std::optional<std::string> negative_prompt;
    std::optional<std::string> sampler;
    /// Image-to-video: the first frame (VideoGenerationInfo::image).
    std::optional<Image> image;
    /// The last frame (VideoGenerationInfo::last_image).
    std::optional<Image> last_image;
    /// Reproducible noise.
    std::optional<uint64_t> seed;
    double frames_per_second = 0;
    /// A multiple of VideoGenerationInfo::size_multiple; 0 = the default (or the image's size).
    int32_t width = 0;
    int32_t height = 0;
    /// Frames to generate (the model may round to its frame step).
    int32_t frames = 0;
    int32_t steps = 0;
    /// With a progress callback: a preview clip every n denoising steps; 0 = none.
    int32_t preview_interval = 0;
    float guidance_scale = 0;
    /// The low-noise expert's guidance (Wan 2.2 A14B); 0 = guidance_scale.
    float guidance_scale_2 = 0;
    /// Force CogVideoX's dynamic guidance on or off (nullopt = the model's default).
    std::optional<bool> dynamic_guidance;
    /// Force the tiled VAE decode on or off (nullopt = by the video's size).
    std::optional<bool> tiled_decode;
    std::optional<Cancellation> cancellation;
};

/// A video: the result of Model::generate_video and Model::enhance_video (sharplight_video_result).
struct Video {
    /// RGB8, tightly packed, all of one size.
    std::vector<Image> frames;
    double frames_per_second = 0;
    /// Pass it back to reproduce the run.
    uint64_t seed = 0;
    /// The sound track, if the model makes one (LTX-2).
    std::optional<Audio> audio;
    double total_ms = 0;
};

/// Colour correction of a video enhancement (SHARPLIGHT_COLOR_CORRECTION_*).
enum class ColorCorrection : int32_t {
    /// The model's default.
    model_default = SHARPLIGHT_COLOR_CORRECTION_DEFAULT,
    none = SHARPLIGHT_COLOR_CORRECTION_NONE,
    wavelet = SHARPLIGHT_COLOR_CORRECTION_WAVELET,
    adain = SHARPLIGHT_COLOR_CORRECTION_ADAIN,
};

/// What a video enhancement model does by default (sharplight_video_enhancement_info).
struct VideoEnhancementInfo {
    ColorCorrection color_correction = ColorCorrection::model_default;
    /// Default upscaling factor.
    float scale = 0;
    int32_t frames_per_batch = 0;
    /// The network works on multiples of it (other sizes are padded and cropped back).
    int32_t size_multiple = 0;
    /// Frame counts are padded to 1 + a multiple of it.
    int32_t frame_multiple = 0;
};

/// Options of Model::enhance_video (sharplight_video_enhancement_options; 0 / nullopt = the model's default).
struct VideoEnhancementOptions {
    /// Reproducible noise.
    std::optional<uint64_t> seed;
    /// Of the input; 0 = 24.
    double frames_per_second = 0;
    /// Output size; only one of width / height keeps the input's aspect ratio; neither = input size * scale.
    int32_t width = 0;
    int32_t height = 0;
    /// Upscaling factor when width / height are 0.
    float scale = 0;
    /// Frames restored at once (memory vs. temporal consistency).
    int32_t frames_per_batch = 0;
    ColorCorrection color_correction = ColorCorrection::model_default;
    std::optional<Cancellation> cancellation;
};

/// Which side of the object a MeshView shows (SHARPLIGHT_SIDE_*; multi-view models).
enum class Side : int32_t {
    unknown = SHARPLIGHT_SIDE_UNKNOWN,
    front = SHARPLIGHT_SIDE_FRONT,
    left = SHARPLIGHT_SIDE_LEFT,
    back = SHARPLIGHT_SIDE_BACK,
    right = SHARPLIGHT_SIDE_RIGHT,
};

/// One input view of a 3D generation (sharplight_mesh_view).
struct MeshView {
    /// The photo of the object.
    Image image;
    /// The object's mask (255 = object), the size of `image`: GRAY8, or the alpha of RGBA8 / BGRA8; nullopt = the model removes the
    /// background itself (or the image's own alpha).
    std::optional<Image> foreground;
    Side side = Side::unknown;

    MeshView() = default;
    MeshView(Image image_, Side side_ = Side::unknown) : image(std::move(image_)), side(side_) {}
};

/// Options of Model::generate_mesh (sharplight_mesh_generation_options; 0 / nullopt = the model's default).
struct MeshGenerationOptions {
    /// Text-to-3D models.
    std::optional<std::string> prompt;
    /// Diffusion models: reproducible noise.
    std::optional<uint64_t> seed;
    /// Marching-cubes grid resolution.
    int32_t resolution = 0;
    /// Diffusion steps.
    int32_t steps = 0;
    float guidance_scale = 0;
    /// How much of the image the object fills after cropping, 0..1.
    float foreground_ratio = 0;
    /// Force the background removal on or off (nullopt = the model's default).
    std::optional<bool> remove_background;
    /// Also write the mesh as binary glTF (Mesh::glb).
    bool glb = false;
    std::optional<Cancellation> cancellation;
};

/// The result of Model::generate_mesh (sharplight_mesh_result).
struct Mesh {
    /// vertex_count() * 3: x, y, z.
    std::vector<float> positions;
    /// vertex_count() * 3, or empty.
    std::vector<float> normals;
    /// vertex_count() * 3: r, g, b, or empty.
    std::vector<uint8_t> colors;
    /// triangle_count() * 3 vertex indices (counter-clockwise); empty for a point cloud.
    std::vector<int32_t> indices;
    /// With MeshGenerationOptions::glb: the mesh as a .glb file.
    std::vector<uint8_t> glb;
    /// A coloured point cloud, not a triangle mesh.
    bool point_cloud = false;
    uint64_t seed = 0;
    double total_ms = 0;

    size_t vertex_count() const noexcept { return positions.size() / 3; }
    size_t triangle_count() const noexcept { return indices.size() / 3; }
};

/// What a 3D generation model does by default and supports (sharplight_mesh_generation_info).
struct MeshGenerationInfo {
    /// Views per call.
    int32_t max_images = 0;
    /// Defaults; 0 = not applicable.
    int32_t steps = 0;
    float guidance_scale = 0;
    int32_t resolution = 0;
    /// Its output is a point cloud.
    bool point_cloud = false;
    /// Takes images.
    bool takes_images = false;
    /// Takes a prompt.
    bool takes_prompt = false;
    /// Vertices have colours.
    bool colors = false;
    /// A diffusion model (steps, guidance scale, seed).
    bool diffusion = false;
};

namespace detail {

struct GenerationSink {
    const GenerationCallback *callback = nullptr;
    CallbackGuard guard;
};

inline void SHARPLIGHT_CALL generation_trampoline(void *user_data, const sharplight_generation_progress *progress) {
    auto *sink = static_cast<GenerationSink *>(user_data);
    sink->guard.run([&] {
        GenerationProgress p;
        p.phase = static_cast<GenerationPhase>(progress->phase);
        p.step = progress->step;
        p.total_steps = progress->total_steps;
        p.fraction = progress->fraction;
        const sharplight_image *previews = field(progress, &sharplight_generation_progress::previews, static_cast<const sharplight_image *>(nullptr));
        if (previews != nullptr) {
            uint32_t stride = field(progress, &sharplight_generation_progress::preview_size);
            size_t count = field(progress, &sharplight_generation_progress::preview_count);
            for (size_t i = 0; i < count; ++i) {
                p.previews.push_back(image_result(at(previews, stride, i)));
            }
        }
        (*sink->callback)(p);
    });
}

/// Wires an options struct's on_progress / user_data to `sink` when there is a callback.
template <class Options>
void set_progress(Options &raw, GenerationSink &sink, const GenerationCallback &on_progress) {
    sink.callback = &on_progress;
    if (on_progress) {
        raw.on_progress = generation_trampoline;
        raw.user_data = &sink;
    }
}

inline uint32_t seed_flag(const std::optional<uint64_t> &seed) {
    return detail::flag(seed.has_value(), SHARPLIGHT_GENERATE_SEED);
}

/// A forced on / off flag pair (nullopt = the model's default).
inline uint32_t tri_flag(const std::optional<bool> &value, uint32_t on, uint32_t off) {
    return value ? (*value ? on : off) : 0u;
}

inline const sharplight_image *opt_ptr(const std::optional<sharplight_image> &image) {
    return image ? &*image : nullptr;
}

inline std::optional<sharplight_image> opt_image_arg(const std::optional<Image> &image, const char *what) {
    if (!image) {
        return std::nullopt;
    }
    return image_arg(*image, what);
}

/// The images of a strided result array; their pixels are taken from `buffers`.
inline std::vector<Image> image_results(const sharplight_image *base, uint32_t stride, size_t count, Buffers &buffers) {
    std::vector<Image> out;
    if (base == nullptr) {
        return out;
    }
    out.reserve(count);
    for (size_t i = 0; i < count; ++i) {
        out.push_back(image_result(at(base, stride, i), &buffers));
    }
    return out;
}

inline ImageGenerationInfo image_generation_info(sharplight_model *model) {
    sharplight_image_generation_info *raw = nullptr;
    check([&](char **e) { return sharplight_model_get_image_generation_info(model, &raw, e); });
    Owned<sharplight_image_generation_info> r(raw);
    using T = sharplight_image_generation_info;
    uint32_t flags = field(r.get(), &T::flags);
    auto has = [&](uint32_t f) { return (flags & f) != 0; };
    ImageGenerationInfo out;
    out.width = field(r.get(), &T::width);
    out.height = field(r.get(), &T::height);
    out.steps = field(r.get(), &T::steps);
    out.guidance_scale = field(r.get(), &T::guidance_scale);
    out.image_guidance_scale = field(r.get(), &T::image_guidance_scale);
    out.aesthetic_score = field(r.get(), &T::aesthetic_score);
    out.sampler = opt(field(r.get(), &T::sampler));
    out.max_reference_images = field(r.get(), &T::max_reference_images);
    out.control_nets = field(r.get(), &T::control_nets);
    out.control_modes = copy(field(r.get(), &T::control_modes), field(r.get(), &T::control_mode_count));
    out.size_multiple = field(r.get(), &T::size_multiple);
    out.guidance = has(SHARPLIGHT_IMAGE_GENERATION_GUIDANCE);
    out.image_guidance = has(SHARPLIGHT_IMAGE_GENERATION_IMAGE_GUIDANCE);
    out.aesthetic = has(SHARPLIGHT_IMAGE_GENERATION_AESTHETIC_SCORE);
    out.tiny_autoencoder = has(SHARPLIGHT_IMAGE_GENERATION_TINY_AUTOENCODER);
    out.control = has(SHARPLIGHT_IMAGE_GENERATION_CONTROL);
    out.inpainting_control = has(SHARPLIGHT_IMAGE_GENERATION_INPAINTING_CONTROL);
    out.control_encoding = has(SHARPLIGHT_IMAGE_GENERATION_CONTROL_ENCODING);
    return out;
}

inline GeneratedImages generate_image(sharplight_model *model, const std::string &prompt, const ImageGenerationOptions &options,
                                      const GenerationCallback &on_progress) {
    const char *text = arg(prompt, "prompt");
    std::optional<sharplight_image> image = opt_image_arg(options.image, "image");
    std::optional<sharplight_image> mask = opt_image_arg(options.mask, "mask");
    std::vector<sharplight_image> references = image_args(options.reference_images, "reference image");
    std::vector<std::optional<sharplight_image>> control_images;
    control_images.reserve(options.controls.size());
    for (const ImageControl &c : options.controls) {
        control_images.push_back(opt_image_arg(c.image, "control image"));
    }
    std::vector<sharplight_image_control> controls;
    controls.reserve(options.controls.size());
    for (size_t i = 0; i < options.controls.size(); ++i) {
        const ImageControl &c = options.controls[i];
        sharplight_image_control raw = SHARPLIGHT_IMAGE_CONTROL_INIT;
        raw.mode = c.mode ? *c.mode + 1 : 0;
        raw.scale = c.scale;
        raw.start = c.start;
        raw.end = c.end;
        raw.encoding = c.half_byte_range ? SHARPLIGHT_CONTROL_ENCODING_HALF_BYTE_RANGE : SHARPLIGHT_CONTROL_ENCODING_SIGNED;
        raw.image = opt_ptr(control_images[i]);
        controls.push_back(raw);
    }
    Buffers buffers;
    sharplight_output_allocator output = buffers.raw();
    GenerationSink sink;
    sharplight_image_generation_options raw = SHARPLIGHT_IMAGE_GENERATION_OPTIONS_INIT;
    raw.flags = seed_flag(options.seed) | detail::flag(options.tiny_autoencoder, SHARPLIGHT_GENERATE_TINY_AUTOENCODER);
    raw.negative_prompt = arg(options.negative_prompt, "negative prompt");
    raw.sampler = arg(options.sampler, "sampler");
    raw.image = opt_ptr(image);
    raw.mask = opt_ptr(mask);
    raw.reference_images = data_or_null(references);
    raw.reference_image_count = references.size();
    raw.controls = data_or_null(controls);
    raw.control_count = controls.size();
    raw.cancellation = handle(options.cancellation);
    set_progress(raw, sink, on_progress);
    raw.seed = options.seed.value_or(0);
    raw.width = options.width;
    raw.height = options.height;
    raw.steps = options.steps;
    raw.count = options.count;
    raw.preview_interval = options.preview_interval;
    raw.guidance_scale = options.guidance_scale;
    raw.image_guidance_scale = options.image_guidance_scale;
    raw.strength = options.strength;
    raw.aesthetic_score = options.aesthetic_score;
    raw.negative_aesthetic_score = options.negative_aesthetic_score;
    raw.refiner_start = options.refiner_start;
    raw.output = &output;
    sharplight_image_generation_result *result = nullptr;
    check_guarded(sink.guard, [&](char **e) { return sharplight_model_generate_image(model, text, &raw, &result, e); });
    Owned<sharplight_image_generation_result> owned(result);
    using T = sharplight_image_generation_result;
    GeneratedImages out;
    out.images = image_results(field(result, &T::images, static_cast<const sharplight_image *>(nullptr)), field(result, &T::image_size),
                               field(result, &T::image_count), buffers);
    out.seed = field(result, &T::seed);
    out.total_ms = field(result, &T::total_ms);
    return out;
}

inline VideoGenerationInfo video_generation_info(sharplight_model *model) {
    sharplight_video_generation_info *raw = nullptr;
    check([&](char **e) { return sharplight_model_get_video_generation_info(model, &raw, e); });
    Owned<sharplight_video_generation_info> r(raw);
    using T = sharplight_video_generation_info;
    uint32_t flags = field(r.get(), &T::flags);
    VideoGenerationInfo out;
    out.width = field(r.get(), &T::width);
    out.height = field(r.get(), &T::height);
    out.frames = field(r.get(), &T::frames);
    out.steps = field(r.get(), &T::steps);
    out.frames_per_second = field(r.get(), &T::frames_per_second);
    out.guidance_scale = field(r.get(), &T::guidance_scale);
    out.size_multiple = field(r.get(), &T::size_multiple);
    out.frame_step = field(r.get(), &T::frame_step);
    out.sampler = opt(field(r.get(), &T::sampler));
    out.negative_prompt = opt(field(r.get(), &T::negative_prompt));
    out.image = (flags & SHARPLIGHT_VIDEO_GENERATION_IMAGE) != 0;
    out.requires_image = (flags & SHARPLIGHT_VIDEO_GENERATION_REQUIRES_IMAGE) != 0;
    out.last_image = (flags & SHARPLIGHT_VIDEO_GENERATION_LAST_IMAGE) != 0;
    out.dynamic_guidance = (flags & SHARPLIGHT_VIDEO_GENERATION_DYNAMIC_GUIDANCE) != 0;
    return out;
}

inline Video video_result(const sharplight_video_result *r, Buffers &buffers) {
    using T = sharplight_video_result;
    Video out;
    out.frames = image_results(field(r, &T::frames, static_cast<const sharplight_image *>(nullptr)), field(r, &T::frame_size),
                               field(r, &T::frame_count), buffers);
    out.frames_per_second = field(r, &T::frames_per_second);
    out.seed = field(r, &T::seed);
    out.total_ms = field(r, &T::total_ms);
    const float *samples = field(r, &T::audio_samples, static_cast<const float *>(nullptr));
    if (samples != nullptr) {
        Audio audio;
        audio.channels = field(r, &T::audio_channels);
        audio.sample_rate = field(r, &T::audio_sample_rate);
        audio.samples = buffers.take(samples, field(r, &T::audio_frames) * audio.channels);
        out.audio = std::move(audio);
    }
    return out;
}

inline Video generate_video(sharplight_model *model, const std::string &prompt, const VideoGenerationOptions &options,
                            const GenerationCallback &on_progress) {
    const char *text = arg(prompt, "prompt");
    std::optional<sharplight_image> image = opt_image_arg(options.image, "image");
    std::optional<sharplight_image> last = opt_image_arg(options.last_image, "last image");
    Buffers buffers;
    sharplight_output_allocator output = buffers.raw();
    GenerationSink sink;
    sharplight_video_generation_options raw = SHARPLIGHT_VIDEO_GENERATION_OPTIONS_INIT;
    raw.flags = seed_flag(options.seed) | tri_flag(options.dynamic_guidance, SHARPLIGHT_VIDEO_DYNAMIC_GUIDANCE, SHARPLIGHT_VIDEO_NO_DYNAMIC_GUIDANCE) |
                tri_flag(options.tiled_decode, SHARPLIGHT_VIDEO_TILED_DECODE, SHARPLIGHT_VIDEO_NO_TILED_DECODE);
    raw.negative_prompt = arg(options.negative_prompt, "negative prompt");
    raw.sampler = arg(options.sampler, "sampler");
    raw.image = opt_ptr(image);
    raw.last_image = opt_ptr(last);
    raw.cancellation = handle(options.cancellation);
    set_progress(raw, sink, on_progress);
    raw.seed = options.seed.value_or(0);
    raw.frames_per_second = options.frames_per_second;
    raw.width = options.width;
    raw.height = options.height;
    raw.frames = options.frames;
    raw.steps = options.steps;
    raw.preview_interval = options.preview_interval;
    raw.guidance_scale = options.guidance_scale;
    raw.guidance_scale_2 = options.guidance_scale_2;
    raw.output = &output;
    sharplight_video_result *result = nullptr;
    check_guarded(sink.guard, [&](char **e) { return sharplight_model_generate_video(model, text, &raw, &result, e); });
    Owned<sharplight_video_result> owned(result);
    return video_result(result, buffers);
}

inline VideoEnhancementInfo video_enhancement_info(sharplight_model *model) {
    sharplight_video_enhancement_info *raw = nullptr;
    check([&](char **e) { return sharplight_model_get_video_enhancement_info(model, &raw, e); });
    Owned<sharplight_video_enhancement_info> r(raw);
    using T = sharplight_video_enhancement_info;
    VideoEnhancementInfo out;
    out.color_correction = static_cast<ColorCorrection>(field(r.get(), &T::color_correction));
    out.scale = field(r.get(), &T::scale);
    out.frames_per_batch = field(r.get(), &T::frames_per_batch);
    out.size_multiple = field(r.get(), &T::size_multiple);
    out.frame_multiple = field(r.get(), &T::frame_multiple);
    return out;
}

inline Video enhance_video(sharplight_model *model, const std::vector<Image> &frames, const VideoEnhancementOptions &options,
                           const GenerationCallback &on_progress) {
    std::vector<sharplight_image> raws = image_args(frames, "frame");
    Buffers buffers;
    sharplight_output_allocator output = buffers.raw();
    GenerationSink sink;
    sharplight_video_enhancement_options raw = SHARPLIGHT_VIDEO_ENHANCEMENT_OPTIONS_INIT;
    raw.flags = seed_flag(options.seed);
    raw.cancellation = handle(options.cancellation);
    set_progress(raw, sink, on_progress);
    raw.seed = options.seed.value_or(0);
    raw.frames_per_second = options.frames_per_second;
    raw.width = options.width;
    raw.height = options.height;
    raw.scale = options.scale;
    raw.frames_per_batch = options.frames_per_batch;
    raw.color_correction = static_cast<int32_t>(options.color_correction);
    raw.output = &output;
    sharplight_video_result *result = nullptr;
    check_guarded(sink.guard,
                  [&](char **e) { return sharplight_model_enhance_video(model, data_or_null(raws), raws.size(), &raw, &result, e); });
    Owned<sharplight_video_result> owned(result);
    return video_result(result, buffers);
}

inline MeshGenerationInfo mesh_generation_info(sharplight_model *model) {
    sharplight_mesh_generation_info *raw = nullptr;
    check([&](char **e) { return sharplight_model_get_mesh_generation_info(model, &raw, e); });
    Owned<sharplight_mesh_generation_info> r(raw);
    using T = sharplight_mesh_generation_info;
    uint32_t flags = field(r.get(), &T::flags);
    MeshGenerationInfo out;
    out.max_images = field(r.get(), &T::max_images);
    out.steps = field(r.get(), &T::steps);
    out.guidance_scale = field(r.get(), &T::guidance_scale);
    out.resolution = field(r.get(), &T::resolution);
    out.point_cloud = (flags & SHARPLIGHT_MESH_GENERATION_POINT_CLOUD) != 0;
    out.takes_images = (flags & SHARPLIGHT_MESH_GENERATION_IMAGE) != 0;
    out.takes_prompt = (flags & SHARPLIGHT_MESH_GENERATION_PROMPT) != 0;
    out.colors = (flags & SHARPLIGHT_MESH_GENERATION_COLORS) != 0;
    out.diffusion = (flags & SHARPLIGHT_MESH_GENERATION_DIFFUSION) != 0;
    return out;
}

inline Mesh generate_mesh(sharplight_model *model, const std::vector<MeshView> &views, const MeshGenerationOptions &options,
                          const GenerationCallback &on_progress) {
    std::vector<sharplight_image> images;
    std::vector<std::optional<sharplight_image>> masks;
    images.reserve(views.size());
    masks.reserve(views.size());
    for (const MeshView &v : views) {
        images.push_back(image_arg(v.image, "view image"));
        masks.push_back(opt_image_arg(v.foreground, "foreground mask"));
    }
    std::vector<sharplight_mesh_view> raw_views;
    raw_views.reserve(views.size());
    for (size_t i = 0; i < views.size(); ++i) {
        sharplight_mesh_view v = SHARPLIGHT_MESH_VIEW_INIT;
        v.side = static_cast<int32_t>(views[i].side);
        v.image = &images[i];
        v.foreground = opt_ptr(masks[i]);
        raw_views.push_back(v);
    }
    Buffers buffers;
    sharplight_output_allocator output = buffers.raw();
    GenerationSink sink;
    sharplight_mesh_generation_options raw = SHARPLIGHT_MESH_GENERATION_OPTIONS_INIT;
    raw.flags = seed_flag(options.seed) |
                tri_flag(options.remove_background, SHARPLIGHT_MESH_REMOVE_BACKGROUND, SHARPLIGHT_MESH_KEEP_BACKGROUND) |
                detail::flag(options.glb, SHARPLIGHT_MESH_GLB);
    raw.prompt = arg(options.prompt, "prompt");
    raw.cancellation = handle(options.cancellation);
    set_progress(raw, sink, on_progress);
    raw.seed = options.seed.value_or(0);
    raw.resolution = options.resolution;
    raw.steps = options.steps;
    raw.guidance_scale = options.guidance_scale;
    raw.foreground_ratio = options.foreground_ratio;
    raw.output = &output;
    sharplight_mesh_result *result = nullptr;
    check_guarded(sink.guard, [&](char **e) {
        return sharplight_model_generate_mesh(model, data_or_null(raw_views), raw_views.size(), &raw, &result, e);
    });
    Owned<sharplight_mesh_result> owned(result);
    using T = sharplight_mesh_result;
    size_t vertices = field(result, &T::vertex_count);
    size_t triangles = field(result, &T::triangle_count);
    Mesh out;
    out.positions = buffers.take(field(result, &T::positions, static_cast<const float *>(nullptr)), vertices * 3);
    out.normals = buffers.take(field(result, &T::normals, static_cast<const float *>(nullptr)), vertices * 3);
    out.colors = buffers.take(field(result, &T::colors, static_cast<const uint8_t *>(nullptr)), vertices * 3);
    out.indices = buffers.take(field(result, &T::indices, static_cast<const int32_t *>(nullptr)), triangles * 3);
    out.glb = buffers.take(field(result, &T::glb, static_cast<const uint8_t *>(nullptr)), field(result, &T::glb_size));
    out.point_cloud = (field(result, &T::flags) & SHARPLIGHT_MESH_GENERATION_POINT_CLOUD) != 0;
    out.seed = field(result, &T::seed);
    out.total_ms = field(result, &T::total_ms);
    return out;
}

} // namespace detail

} // namespace sharplight
