// Sharplight C++ bindings: vision (docs/c-api.md, "Vision"): image classification (labels or zero-shot candidates), image and image-text
// embeddings, object detection, depth, promptable segmentation (also on an EncodedImage), semantic segmentation, OCR and upscaling.
#pragma once

#include "tasks.hpp"

#include <cstdint>
#include <memory>
#include <optional>
#include <string>
#include <utility>
#include <vector>

namespace sharplight {

/// Options of the vision calls (sharplight_vision_options). Each field says which call reads it; the others ignore it.
struct VisionOptions {
    /// OCR: one of the model's modes (e.g. "ocr", "table"); nullopt = its default.
    std::optional<std::string> mode;
    /// OCR: the mode's text input (a question, a region), for modes that take one.
    std::optional<std::string> input;
    /// Image classification: the best k labels; 0 = 5, -1 = every label.
    int32_t top_k = 0;
    /// Object detection: at most this many objects, best first; 0 = 100, -1 = no limit.
    int32_t max_detections = 0;
    /// Object detection: the lowest score kept (0..1); nullopt = 0.5.
    std::optional<float> score_threshold;
    /// Object detection: non-maximum suppression IoU threshold (0..1); 0 = the model's default.
    float nms_iou = 0;
    /// OCR: most tokens of generated text per image or region; 0 = 128.
    int32_t max_tokens = 0;
    /// Image upscaling: tile edge in input pixels (bounds memory); 0 = 192.
    int32_t tile_size = 0;
    /// Image upscaling: overlap around each tile; 0 = 16, -1 = none.
    int32_t tile_padding = 0;
    /// Image / text embeddings: the raw vectors instead of unit length (SHARPLIGHT_VISION_NO_NORMALIZE).
    bool no_normalize = false;
    /// Object detection: no instance masks (SHARPLIGHT_VISION_NO_MASKS).
    bool no_masks = false;
    /// Object detection: non-maximum suppression across classes (SHARPLIGHT_VISION_CLASS_AGNOSTIC_NMS).
    bool class_agnostic_nms = false;
    /// Depth, semantic segmentation: the map at the model's output size, not the image's (SHARPLIGHT_VISION_MODEL_SIZE).
    bool model_size = false;
    /// Semantic segmentation: also the class scores (SHARPLIGHT_VISION_LOGITS).
    bool logits = false;
    /// Promptable segmentation: one mask instead of several candidates (SHARPLIGHT_VISION_SINGLE_MASK).
    bool single_mask = false;
    std::optional<Cancellation> cancellation;
};

/// The classification of an image: its labels, best first (sharplight_image_classification_result).
struct ImageClassification {
    std::vector<LabelScore> labels;
    double total_ms = 0;

    /// The best label; nullptr when there is none. Borrowed from `labels`.
    const std::string *label() const noexcept { return labels.empty() ? nullptr : &labels.front().label; }
};

/// One object found in an image (sharplight_detected_object).
struct DetectedObject {
    /// The class's index in the model's label list.
    int32_t class_index = 0;
    /// Confidence, 0..1.
    float score = 0;
    /// The box in pixels of the input image: left edge.
    float x = 0;
    /// Top edge.
    float y = 0;
    float width = 0;
    float height = 0;
    /// Document layout models: the region's place in reading order; -1 = none.
    int32_t reading_order = -1;
    std::string label;
    /// The instance mask (PixelFormat::gray8, 255 inside, input image size) of models that predict one; empty otherwise.
    Image mask;
};

/// The objects found in an image, best first (sharplight_detection_result).
struct Detection {
    std::vector<DetectedObject> objects;
    double total_ms = 0;
};

/// The depth of every pixel of an image (sharplight_depth_result).
struct Depth {
    /// Of the map: the input image's, or the model's output with VisionOptions::model_size.
    int32_t width = 0;
    int32_t height = 0;
    /// The smallest and the largest value of the map.
    float min = 0;
    float max = 0;
    /// width * height values, row-major: relative depth / disparity (larger = nearer) or metric depth in meters, as the model predicts.
    std::vector<float> values;
    double total_ms = 0;

    /// The value at (x, y); throws Status::invalid_argument outside the map.
    float at(int32_t x, int32_t y) const {
        if (x < 0 || y < 0 || x >= width || y >= height || values.size() < static_cast<size_t>(width) * static_cast<size_t>(height)) {
            throw Error(Status::invalid_argument, "depth coordinates out of range");
        }
        return values[static_cast<size_t>(y) * static_cast<size_t>(width) + static_cast<size_t>(x)];
    }
};

/// One point of a SegmentPrompt, in pixels of the image (sharplight_segment_point).
struct SegmentPoint {
    float x = 0;
    float y = 0;
    /// true = on the object, false = background.
    bool positive = true;
};

/// A box around the object, in pixels of the image.
struct SegmentBox {
    float x1 = 0;
    float y1 = 0;
    float x2 = 0;
    float y2 = 0;
};

/// What to segment: points and / or a box, at least one (sharplight_segment_prompt).
struct SegmentPrompt {
    std::vector<SegmentPoint> points;
    std::optional<SegmentBox> box;

    /// A prompt of one positive point.
    static SegmentPrompt point(float x, float y) {
        SegmentPrompt p;
        p.points.push_back({x, y, true});
        return p;
    }

    /// A prompt of one box (left, top, right, bottom).
    static SegmentPrompt bbox(float x1, float y1, float x2, float y2) {
        SegmentPrompt p;
        p.box = SegmentBox{x1, y1, x2, y2};
        return p;
    }
};

/// One candidate mask of a promptable segmentation (sharplight_segment_mask).
struct SegmentMask {
    /// The model's predicted IoU of the mask, 0..1.
    float score = 0;
    /// Pixels inside the object.
    uint64_t area = 0;
    /// PixelFormat::gray8 at the input image's size: 255 inside the object, 0 outside.
    Image mask;
};

/// The masks of a promptable segmentation, the one with the highest score first (sharplight_segmentation_result).
struct Segmentation {
    std::vector<SegmentMask> masks;
    /// The model's logit that the prompt hits an object at all (above 0: likely).
    float object_score = 0;
    double total_ms = 0;
};

/// A class map of an image: every pixel's class (sharplight_semantic_result).
struct SemanticSegmentation {
    /// Of the map: the input image's, or the model's output with VisionOptions::model_size.
    int32_t width = 0;
    int32_t height = 0;
    /// Classes the model scores.
    int32_t class_count = 0;
    /// width * height class indices, row-major.
    std::vector<int32_t> classes;
    /// class_count names by index (nullopt for a class without one); empty when the model has none.
    std::vector<std::optional<std::string>> class_names;
    /// With VisionOptions::logits: class_count * logits_height * logits_width class scores at the model's output size, class-major.
    std::vector<float> logits;
    int32_t logits_width = 0;
    int32_t logits_height = 0;
    /// Matting models: the foreground probability of every pixel, width * height; empty otherwise.
    std::vector<float> alpha;
    double total_ms = 0;

    /// The class index of pixel (x, y); throws Status::invalid_argument outside the map.
    int32_t class_at(int32_t x, int32_t y) const {
        if (x < 0 || y < 0 || x >= width || y >= height || classes.size() < static_cast<size_t>(width) * static_cast<size_t>(height)) {
            throw Error(Status::invalid_argument, "class map coordinates out of range");
        }
        return classes[static_cast<size_t>(y) * static_cast<size_t>(width) + static_cast<size_t>(x)];
    }

    /// The name of a class; nullptr when it has none or `index` is out of range. Borrowed from `class_names`.
    const std::string *class_name(int32_t index) const noexcept {
        if (index < 0 || static_cast<size_t>(index) >= class_names.size() || !class_names[static_cast<size_t>(index)]) {
            return nullptr;
        }
        return &*class_names[static_cast<size_t>(index)];
    }
};

/// One piece of recognized text (sharplight_text_region).
struct TextRegion {
    std::string text;
    /// The box in pixels of the input image; nullopt when the model gives none.
    struct Box {
        float x = 0;
        float y = 0;
        float width = 0;
        float height = 0;
    };
    std::optional<Box> box;
    /// 0..1; nullopt when the model gives none.
    std::optional<float> confidence;
};

/// The text read in an image (sharplight_text_recognition_result).
struct TextRecognition {
    /// All text, in reading order.
    std::string text;
    /// The pieces (lines, words) in reading order.
    std::vector<TextRegion> regions;
    double total_ms = 0;
};

/// An upscaled image (sharplight_upscale_result).
struct Upscaled {
    /// The model's factor: the image is `scale` times the input's width and height.
    int32_t scale = 0;
    /// PixelFormat::rgb8.
    Image image;
    double total_ms = 0;
};

namespace detail {

/// The C options of one call and what they point to; `this` must stay put during the call.
class VisionCall {
public:
    explicit VisionCall(const VisionOptions &options) : allocator_(buffers.raw()) {
        raw_.cancellation = handle(options.cancellation);
        raw_.mode = arg(options.mode, "mode");
        raw_.input = arg(options.input, "input");
        raw_.top_k = options.top_k;
        raw_.max_detections = options.max_detections;
        raw_.score_threshold = options.score_threshold.value_or(0.0f);
        raw_.nms_iou = options.nms_iou;
        raw_.max_tokens = options.max_tokens;
        raw_.tile_size = options.tile_size;
        raw_.tile_padding = options.tile_padding;
        uint32_t flags = 0;
        flags |= detail::flag(options.score_threshold.has_value(), SHARPLIGHT_VISION_SCORE_THRESHOLD);
        flags |= detail::flag(options.no_normalize, SHARPLIGHT_VISION_NO_NORMALIZE);
        flags |= detail::flag(options.no_masks, SHARPLIGHT_VISION_NO_MASKS);
        flags |= detail::flag(options.class_agnostic_nms, SHARPLIGHT_VISION_CLASS_AGNOSTIC_NMS);
        flags |= detail::flag(options.model_size, SHARPLIGHT_VISION_MODEL_SIZE);
        flags |= detail::flag(options.logits, SHARPLIGHT_VISION_LOGITS);
        flags |= detail::flag(options.single_mask, SHARPLIGHT_VISION_SINGLE_MASK);
        raw_.flags = flags;
        raw_.output = &allocator_;
    }
    VisionCall(const VisionCall &) = delete;
    VisionCall &operator=(const VisionCall &) = delete;

    const sharplight_vision_options *raw() const noexcept { return &raw_; }

    Buffers buffers;

private:
    sharplight_output_allocator allocator_;
    sharplight_vision_options raw_ = SHARPLIGHT_VISION_OPTIONS_INIT;
};

/// The C form of a prompt; points into `prompt`.
inline sharplight_segment_prompt segment_prompt_arg(const SegmentPrompt &prompt, std::vector<sharplight_segment_point> &points) {
    points.clear();
    for (const SegmentPoint &p : prompt.points) {
        sharplight_segment_point raw{};
        raw.x = p.x;
        raw.y = p.y;
        raw.positive = p.positive ? 1 : 0;
        points.push_back(raw);
    }
    sharplight_segment_prompt raw = SHARPLIGHT_SEGMENT_PROMPT_INIT;
    raw.points = data_or_null(points);
    raw.point_count = points.size();
    if (prompt.box) {
        raw.flags |= SHARPLIGHT_SEGMENT_BOX;
        raw.box_x1 = prompt.box->x1;
        raw.box_y1 = prompt.box->y1;
        raw.box_x2 = prompt.box->x2;
        raw.box_y2 = prompt.box->y2;
    }
    return raw;
}

inline Embeddings embeddings_result(const sharplight_embedding_result *r, Buffers &buffers) {
    Embeddings out;
    out.count = r->count;
    out.dimensions = r->dimensions;
    out.values = buffers.take(r->embeddings, r->count * r->dimensions);
    out.token_counts = copy(r->token_counts, r->count);
    out.total_tokens = r->total_tokens;
    out.total_ms = r->total_ms;
    return out;
}

inline Segmentation segmentation_result(const sharplight_segmentation_result *r, Buffers &buffers) {
    Segmentation out;
    out.object_score = r->object_score;
    out.total_ms = r->total_ms;
    for (size_t i = 0; r->masks != nullptr && i < r->mask_count; ++i) {
        const sharplight_segment_mask *m = sharplight_segment_mask_at(r, i);
        SegmentMask mask;
        mask.score = m->score;
        mask.area = m->area;
        mask.mask = image_result(&m->mask, &buffers);
        out.masks.push_back(std::move(mask));
    }
    return out;
}

inline ImageClassification classify_image(sharplight_model *model, const Image &image, const std::vector<std::string> &candidates,
                                          const VisionOptions &options) {
    VisionCall call(options);
    sharplight_image raw_image = image_arg(image);
    std::vector<const char *> raw_candidates = args(candidates, "candidate");
    sharplight_image_classification_result *r = nullptr;
    check([&](char **e) {
        return sharplight_model_classify_image(model, &raw_image, data_or_null(raw_candidates), raw_candidates.size(), call.raw(), &r, e);
    });
    Owned<sharplight_image_classification_result> owned(r);
    ImageClassification out;
    out.total_ms = r->total_ms;
    for (size_t i = 0; r->labels != nullptr && i < r->label_count; ++i) {
        const sharplight_label_score *l = sharplight_image_label_at(r, i);
        LabelScore s;
        s.index = l->index;
        s.score = l->score;
        s.logit = l->logit;
        s.label = str(l->label);
        out.labels.push_back(std::move(s));
    }
    return out;
}

inline Embeddings embed_images(sharplight_model *model, const std::vector<Image> &images, const VisionOptions &options) {
    VisionCall call(options);
    std::vector<sharplight_image> raw_images = image_args(images);
    std::vector<const sharplight_image *> pointers;
    pointers.reserve(raw_images.size());
    for (const sharplight_image &i : raw_images) {
        pointers.push_back(&i);
    }
    sharplight_embedding_result *r = nullptr;
    check([&](char **e) { return sharplight_model_embed_images(model, data_or_null(pointers), pointers.size(), call.raw(), &r, e); });
    Owned<sharplight_embedding_result> owned(r);
    return embeddings_result(r, call.buffers);
}

inline Embeddings embed_image_texts(sharplight_model *model, const std::vector<std::string> &texts, const VisionOptions &options) {
    VisionCall call(options);
    std::vector<const char *> raw_texts = args(texts, "text");
    sharplight_embedding_result *r = nullptr;
    check([&](char **e) { return sharplight_model_embed_image_texts(model, data_or_null(raw_texts), raw_texts.size(), call.raw(), &r, e); });
    Owned<sharplight_embedding_result> owned(r);
    return embeddings_result(r, call.buffers);
}

inline Detection detect_objects(sharplight_model *model, const Image &image, const VisionOptions &options) {
    VisionCall call(options);
    sharplight_image raw_image = image_arg(image);
    sharplight_detection_result *r = nullptr;
    check([&](char **e) { return sharplight_model_detect_objects(model, &raw_image, call.raw(), &r, e); });
    Owned<sharplight_detection_result> owned(r);
    Detection out;
    out.total_ms = r->total_ms;
    for (size_t i = 0; r->objects != nullptr && i < r->object_count; ++i) {
        const sharplight_detected_object *o = sharplight_detected_object_at(r, i);
        DetectedObject d;
        d.class_index = o->class_index;
        d.score = o->score;
        d.x = o->x;
        d.y = o->y;
        d.width = o->width;
        d.height = o->height;
        d.reading_order = o->reading_order;
        d.label = str(o->label);
        d.mask = image_result(&o->mask, &call.buffers);
        out.objects.push_back(std::move(d));
    }
    return out;
}

inline Depth estimate_depth(sharplight_model *model, const Image &image, const VisionOptions &options) {
    VisionCall call(options);
    sharplight_image raw_image = image_arg(image);
    sharplight_depth_result *r = nullptr;
    check([&](char **e) { return sharplight_model_estimate_depth(model, &raw_image, call.raw(), &r, e); });
    Owned<sharplight_depth_result> owned(r);
    Depth out;
    out.width = r->width;
    out.height = r->height;
    out.min = r->min;
    out.max = r->max;
    out.total_ms = r->total_ms;
    if (r->width > 0 && r->height > 0) {
        out.values = call.buffers.take(r->values, static_cast<size_t>(r->width) * static_cast<size_t>(r->height));
    }
    return out;
}

inline Segmentation segment_image(sharplight_model *model, const Image &image, const SegmentPrompt &prompt, const VisionOptions &options) {
    VisionCall call(options);
    sharplight_image raw_image = image_arg(image);
    std::vector<sharplight_segment_point> points;
    sharplight_segment_prompt raw_prompt = segment_prompt_arg(prompt, points);
    sharplight_segmentation_result *r = nullptr;
    check([&](char **e) { return sharplight_model_segment_image(model, &raw_image, &raw_prompt, call.raw(), &r, e); });
    Owned<sharplight_segmentation_result> owned(r);
    return segmentation_result(r, call.buffers);
}

inline SemanticSegmentation segment_semantic(sharplight_model *model, const Image &image, const VisionOptions &options) {
    VisionCall call(options);
    sharplight_image raw_image = image_arg(image);
    sharplight_semantic_result *r = nullptr;
    check([&](char **e) { return sharplight_model_segment_semantic(model, &raw_image, call.raw(), &r, e); });
    Owned<sharplight_semantic_result> owned(r);
    SemanticSegmentation out;
    out.width = r->width;
    out.height = r->height;
    out.class_count = r->class_count;
    out.total_ms = r->total_ms;
    out.logits_width = r->logits_width;
    out.logits_height = r->logits_height;
    size_t pixels = r->width > 0 && r->height > 0 ? static_cast<size_t>(r->width) * static_cast<size_t>(r->height) : 0;
    out.classes = call.buffers.take(r->classes, pixels);
    for (int32_t i = 0; r->class_names != nullptr && i < r->class_count; ++i) {
        out.class_names.push_back(opt(r->class_names[i]));
    }
    if (r->logits != nullptr && r->class_count > 0 && r->logits_width > 0 && r->logits_height > 0) {
        out.logits = call.buffers.take(r->logits, static_cast<size_t>(r->class_count) * static_cast<size_t>(r->logits_width) *
                                                      static_cast<size_t>(r->logits_height));
    }
    out.alpha = call.buffers.take(r->alpha, pixels);
    return out;
}

inline TextRecognition recognize_text(sharplight_model *model, const Image &image, const VisionOptions &options) {
    VisionCall call(options);
    sharplight_image raw_image = image_arg(image);
    sharplight_text_recognition_result *r = nullptr;
    check([&](char **e) { return sharplight_model_recognize_text(model, &raw_image, call.raw(), &r, e); });
    Owned<sharplight_text_recognition_result> owned(r);
    TextRecognition out;
    out.text = str(r->text);
    out.total_ms = r->total_ms;
    for (size_t i = 0; r->regions != nullptr && i < r->region_count; ++i) {
        const sharplight_text_region *g = sharplight_text_region_at(r, i);
        TextRegion region;
        region.text = str(g->text);
        if ((g->flags & SHARPLIGHT_TEXT_REGION_BOX) != 0) {
            region.box = TextRegion::Box{g->x, g->y, g->width, g->height};
        }
        if ((g->flags & SHARPLIGHT_TEXT_REGION_CONFIDENCE) != 0) {
            region.confidence = g->confidence;
        }
        out.regions.push_back(std::move(region));
    }
    return out;
}

inline Upscaled upscale_image(sharplight_model *model, const Image &image, const VisionOptions &options) {
    VisionCall call(options);
    sharplight_image raw_image = image_arg(image);
    sharplight_upscale_result *r = nullptr;
    check([&](char **e) { return sharplight_model_upscale_image(model, &raw_image, call.raw(), &r, e); });
    Owned<sharplight_upscale_result> owned(r);
    Upscaled out;
    out.scale = r->scale;
    out.total_ms = r->total_ms;
    out.image = image_result(&r->image, &call.buffers);
    return out;
}

struct EncodedImageState {
    sharplight_segmentation_image *handle = nullptr;
    // Keeps the model (and so the engine) alive until the encoded image is released.
    std::shared_ptr<void> keep_alive;

    EncodedImageState() = default;
    EncodedImageState(const EncodedImageState &) = delete;
    EncodedImageState &operator=(const EncodedImageState &) = delete;

    ~EncodedImageState() {
        if (handle != nullptr && may_release()) {
            sharplight_segmentation_image_destroy(handle, nullptr);
        }
    }
};

struct EncodedImageAccess;

} // namespace detail

/// An image encoded by a promptable segmentation model (Model::encode_image), segmented by any number of prompts without encoding it
/// again (sharplight_segmentation_image). Copies share one encoding; it is released when the last copy is gone. Any thread may call
/// segment() and size(); calls on one model wait for each other. Unloading the model invalidates the encoding (Status::invalid_state
/// from segment() and size(); releasing it is still fine).
class EncodedImage {
public:
    /// Segments the object the prompt points at, in pixels of the encoded image. Of `options`, single_mask and cancellation are used.
    Segmentation segment(const SegmentPrompt &prompt, const VisionOptions &options = {}) const {
        detail::VisionCall call(options);
        std::vector<sharplight_segment_point> points;
        sharplight_segment_prompt raw_prompt = detail::segment_prompt_arg(prompt, points);
        sharplight_segmentation_result *r = nullptr;
        detail::check([&](char **e) { return sharplight_segmentation_image_segment(state_->handle, &raw_prompt, call.raw(), &r, e); });
        detail::Owned<sharplight_segmentation_result> owned(r);
        return detail::segmentation_result(r, call.buffers);
    }

    /// The size of the encoded image in pixels (the prompt's coordinate space), as {width, height}.
    std::pair<int32_t, int32_t> size() const {
        int32_t width = 0;
        int32_t height = 0;
        detail::check([&](char **e) { return sharplight_segmentation_image_size(state_->handle, &width, &height, e); });
        return {width, height};
    }

    /// The C handle, for calls of the C API. Valid while this object lives.
    sharplight_segmentation_image *handle() const noexcept { return state_->handle; }

private:
    friend struct detail::EncodedImageAccess;

    explicit EncodedImage(std::shared_ptr<detail::EncodedImageState> state) : state_(std::move(state)) {}

    std::shared_ptr<detail::EncodedImageState> state_;
};

namespace detail {

/// Internal: creates EncodedImage objects.
struct EncodedImageAccess {
    static EncodedImage make(std::shared_ptr<EncodedImageState> state) { return EncodedImage(std::move(state)); }
};

inline EncodedImage encode_image(sharplight_model *model, const Image &image, const VisionOptions &options, std::shared_ptr<void> keep_alive) {
    VisionCall call(options);
    sharplight_image raw_image = image_arg(image);
    auto state = std::make_shared<EncodedImageState>();
    check([&](char **e) { return sharplight_model_encode_image(model, &raw_image, call.raw(), &state->handle, e); });
    state->keep_alive = std::move(keep_alive);
    return EncodedImageAccess::make(std::move(state));
}

} // namespace detail

} // namespace sharplight
