//! Vision tasks (docs/c-api.md, "Vision"): image classification (labels or zero-shot candidates), image and image-text embeddings, object
//! detection, depth, promptable segmentation (also on an [`EncodedImage`]), semantic segmentation, OCR and upscaling.
use std::ptr;

use sharplight_sys as sys;

use crate::error::{check, Result};
use crate::image::{empty_image, read_image};
use crate::output::Buffers;
use crate::tasks::{cancel_ptr, read_embeddings};
use crate::util::{self, field, Arena, Owned};
use crate::{Cancellation, Embeddings, Image, LabelScore, Model};

/// Options of the vision calls; each reads the fields of its task and ignores the others (0 / `None` / `false` = the default).
#[derive(Debug, Clone, Default)]
pub struct VisionOptions {
    /// Image classification: the best k labels; 0 = 5, -1 = every label.
    pub top_k: i32,
    /// Object detection: at most this many objects, best first; 0 = 100, -1 = no limit.
    pub max_detections: i32,
    /// Object detection: the lowest score kept (0..1); `None` = 0.5.
    pub score_threshold: Option<f32>,
    /// Object detection: non-maximum suppression IoU threshold (0..1); 0 = the model's default.
    pub nms_iou: f32,
    /// Object detection: non-maximum suppression across classes.
    pub class_agnostic_nms: bool,
    /// Object detection: no instance masks (models that predict them).
    pub no_masks: bool,
    /// Image / text embeddings: the raw vectors instead of unit length.
    pub no_normalize: bool,
    /// Depth, semantic segmentation: the map at the model's output size, not the image's.
    pub model_size: bool,
    /// Semantic segmentation: also the class scores ([`SemanticSegmentation::logits`]).
    pub logits: bool,
    /// Promptable segmentation: one mask instead of several candidates.
    pub single_mask: bool,
    /// OCR: one of the model's modes (e.g. "ocr", "table"); `None` = its default.
    pub mode: Option<String>,
    /// OCR: the mode's text input (a question, a region), for modes that take one.
    pub input: Option<String>,
    /// OCR: most tokens of generated text per image or region; 0 = 128.
    pub max_tokens: i32,
    /// Image upscaling: tile edge in input pixels (bounds memory); 0 = 192.
    pub tile_size: i32,
    /// Image upscaling: overlap around each tile; 0 = 16, -1 = none.
    pub tile_padding: i32,
    pub cancellation: Option<Cancellation>,
}

impl VisionOptions {
    fn raw(&self, arena: &mut Arena, output: *const sys::sharplight_output_allocator) -> Result<sys::sharplight_vision_options> {
        let mut flags = 0;
        for (on, flag) in [
            (self.score_threshold.is_some(), sys::SHARPLIGHT_VISION_SCORE_THRESHOLD),
            (self.no_normalize, sys::SHARPLIGHT_VISION_NO_NORMALIZE),
            (self.no_masks, sys::SHARPLIGHT_VISION_NO_MASKS),
            (self.class_agnostic_nms, sys::SHARPLIGHT_VISION_CLASS_AGNOSTIC_NMS),
            (self.model_size, sys::SHARPLIGHT_VISION_MODEL_SIZE),
            (self.logits, sys::SHARPLIGHT_VISION_LOGITS),
            (self.single_mask, sys::SHARPLIGHT_VISION_SINGLE_MASK),
        ] {
            if on {
                flags |= flag;
            }
        }
        Ok(sys::sharplight_vision_options {
            struct_size: std::mem::size_of::<sys::sharplight_vision_options>() as u32,
            flags,
            cancellation: cancel_ptr(&self.cancellation),
            mode: arena.opt(self.mode.as_deref())?,
            input: arena.opt(self.input.as_deref())?,
            top_k: self.top_k,
            max_detections: self.max_detections,
            score_threshold: self.score_threshold.unwrap_or(0.0),
            nms_iou: self.nms_iou,
            max_tokens: self.max_tokens,
            tile_size: self.tile_size,
            tile_padding: self.tile_padding,
            reserved: 0,
            output,
        })
    }
}

/// The result of [`Model::classify_image`].
#[derive(Debug, Clone, PartialEq)]
pub struct ImageClassification {
    /// Best first. With candidates, `index` is the candidate's index and `label` the candidate.
    pub labels: Vec<LabelScore>,
    pub total_ms: f64,
}

impl ImageClassification {
    /// The best label.
    pub fn label(&self) -> Option<&str> {
        self.labels.first().map(|l| l.label.as_str())
    }
}

/// A box in pixels of the input image.
#[derive(Debug, Clone, Copy, Default, PartialEq)]
pub struct BoundingBox {
    /// Left edge.
    pub x: f32,
    /// Top edge.
    pub y: f32,
    pub width: f32,
    pub height: f32,
}

/// One object of [`Model::detect_objects`].
#[derive(Debug, Clone, PartialEq)]
pub struct DetectedObject {
    pub label: String,
    /// The class's index in the model's label list.
    pub class_index: i32,
    /// Confidence, 0..1.
    pub score: f32,
    pub bbox: BoundingBox,
    /// Document layout models: the region's place in reading order.
    pub reading_order: Option<i32>,
    /// The instance mask (GRAY8, 255 inside, the input image's size), models that predict one.
    pub mask: Option<Image>,
}

/// The result of [`Model::detect_objects`].
#[derive(Debug, Clone, PartialEq)]
pub struct Detections {
    /// Best first.
    pub objects: Vec<DetectedObject>,
    pub total_ms: f64,
}

/// The result of [`Model::estimate_depth`].
#[derive(Debug, Clone, PartialEq)]
pub struct DepthMap {
    /// Of the map: the input image's, or the model's output with [`VisionOptions::model_size`].
    pub width: u32,
    pub height: u32,
    /// `width * height` values, row-major: relative depth / disparity (larger = nearer) or metric depth in meters, as the model predicts.
    pub values: Vec<f32>,
    /// The smallest value of the map.
    pub min: f32,
    /// The largest value.
    pub max: f32,
    pub total_ms: f64,
}

impl DepthMap {
    /// The value at (`x`, `y`).
    pub fn get(&self, x: u32, y: u32) -> Option<f32> {
        if x >= self.width || y >= self.height {
            return None;
        }
        self.values.get(y as usize * self.width as usize + x as usize).copied()
    }
}

/// One point of a [`SegmentPrompt`], in pixels of the image.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct SegmentPoint {
    pub x: f32,
    pub y: f32,
    /// On the object (`true`) or background.
    pub positive: bool,
}

/// What to segment: points and / or a box (at least one).
#[derive(Debug, Clone, Default, PartialEq)]
pub struct SegmentPrompt {
    pub points: Vec<SegmentPoint>,
    /// Left, top, right, bottom in pixels of the image.
    pub bbox: Option<[f32; 4]>,
}

impl SegmentPrompt {
    /// One point on the object.
    pub fn point(x: f32, y: f32) -> SegmentPrompt {
        SegmentPrompt { points: vec![SegmentPoint { x, y, positive: true }], bbox: None }
    }

    /// A box around the object: left, top, right, bottom.
    pub fn bbox(x1: f32, y1: f32, x2: f32, y2: f32) -> SegmentPrompt {
        SegmentPrompt { points: Vec::new(), bbox: Some([x1, y1, x2, y2]) }
    }

    /// Adds a point on the object (`positive`) or on the background.
    pub fn with_point(mut self, x: f32, y: f32, positive: bool) -> SegmentPrompt {
        self.points.push(SegmentPoint { x, y, positive });
        self
    }

    /// Sets the box.
    pub fn with_bbox(mut self, x1: f32, y1: f32, x2: f32, y2: f32) -> SegmentPrompt {
        self.bbox = Some([x1, y1, x2, y2]);
        self
    }

    fn raw(&self, points: &[sys::sharplight_segment_point]) -> sys::sharplight_segment_prompt {
        let b = self.bbox.unwrap_or_default();
        sys::sharplight_segment_prompt {
            struct_size: std::mem::size_of::<sys::sharplight_segment_prompt>() as u32,
            flags: if self.bbox.is_some() { sys::SHARPLIGHT_SEGMENT_BOX } else { 0 },
            points: if points.is_empty() { ptr::null() } else { points.as_ptr() },
            point_count: points.len(),
            box_x1: b[0],
            box_y1: b[1],
            box_x2: b[2],
            box_y2: b[3],
        }
    }

    fn raw_points(&self) -> Vec<sys::sharplight_segment_point> {
        self.points.iter().map(|p| sys::sharplight_segment_point { x: p.x, y: p.y, positive: p.positive as i32, reserved: 0 }).collect()
    }
}

/// One candidate mask of a promptable segmentation.
#[derive(Debug, Clone, PartialEq)]
pub struct SegmentMask {
    /// The model's predicted IoU of the mask, 0..1.
    pub score: f32,
    /// Pixels inside the object.
    pub area: u64,
    /// GRAY8 at the input image's size: 255 inside the object, 0 outside.
    pub mask: Image,
}

/// The result of [`Model::segment_image`] and [`EncodedImage::segment`].
#[derive(Debug, Clone, PartialEq)]
pub struct Segmentation {
    /// Best (highest score) first.
    pub masks: Vec<SegmentMask>,
    /// The model's logit that the prompt hits an object at all (above 0: likely).
    pub object_score: f32,
    pub total_ms: f64,
}

/// The result of [`Model::segment_semantic`].
#[derive(Debug, Clone, PartialEq)]
pub struct SemanticSegmentation {
    /// Of the class map: the input image's, or the model's output with [`VisionOptions::model_size`].
    pub width: u32,
    pub height: u32,
    /// `width * height` class indices, row-major.
    pub classes: Vec<i32>,
    /// Classes the model scores.
    pub class_count: usize,
    /// The class names by index (`None` for classes without one); empty when the model has none.
    pub class_names: Vec<Option<String>>,
    /// With [`VisionOptions::logits`]: `class_count * logits_height * logits_width` class scores at the model's output size,
    /// class-major; else empty.
    pub logits: Vec<f32>,
    pub logits_width: u32,
    pub logits_height: u32,
    /// Matting models (BiRefNet, RMBG): the foreground probability of every pixel, `width * height`; else empty.
    pub alpha: Vec<f32>,
    pub total_ms: f64,
}

impl SemanticSegmentation {
    /// The class at (`x`, `y`).
    pub fn class_at(&self, x: u32, y: u32) -> Option<i32> {
        if x >= self.width || y >= self.height {
            return None;
        }
        self.classes.get(y as usize * self.width as usize + x as usize).copied()
    }

    /// The name of class `index`.
    pub fn class_name(&self, index: i32) -> Option<&str> {
        self.class_names.get(usize::try_from(index).ok()?)?.as_deref()
    }
}

/// One piece of recognized text (a line, a word).
#[derive(Debug, Clone, PartialEq)]
pub struct TextRegion {
    pub text: String,
    /// The region's box, when the model reports it.
    pub bbox: Option<BoundingBox>,
    /// 0..1, when the model reports it.
    pub confidence: Option<f32>,
}

/// The result of [`Model::recognize_text`].
#[derive(Debug, Clone, PartialEq)]
pub struct TextRecognition {
    /// All text, in reading order.
    pub text: String,
    /// The pieces in reading order.
    pub regions: Vec<TextRegion>,
    pub total_ms: f64,
}

/// The result of [`Model::upscale_image`].
#[derive(Debug, Clone, PartialEq)]
pub struct Upscaled {
    /// RGB8, `scale` times the input's width and height.
    pub image: Image,
    /// The model's factor.
    pub scale: i32,
    pub total_ms: f64,
}

/// An image encoded by a promptable segmentation model ([`Model::encode_image`]), segmented by any number of prompts without encoding it
/// again. Holds the encoding (a few MB for SAM 2) and its model; unloading the model invalidates it (calls fail with
/// [`crate::Status::InvalidState`]). Released on drop. `Send + Sync`: calls of several threads wait for each other.
pub struct EncodedImage {
    model: Model,
    ptr: *mut sys::sharplight_segmentation_image,
}

// SAFETY: the C API serializes calls on an encoded image; destroy waits for them.
unsafe impl Send for EncodedImage {}
unsafe impl Sync for EncodedImage {}

impl std::fmt::Debug for EncodedImage {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("EncodedImage").field("ptr", &self.ptr).finish()
    }
}

impl EncodedImage {
    /// Segments the object `prompt` points at, in pixels of the encoded image; as [`Model::segment_image`] for the same image.
    pub fn segment(&self, prompt: &SegmentPrompt, options: &VisionOptions) -> Result<Segmentation> {
        let lib = self.model.lib();
        let buffers = Buffers::default();
        let output = buffers.raw();
        let mut arena = Arena::default();
        let raw = options.raw(&mut arena, &output)?;
        let points = prompt.raw_points();
        let p = prompt.raw(&points);
        let mut result = ptr::null_mut();
        check(lib, |e| unsafe { lib.sharplight_segmentation_image_segment(self.ptr, &p, &raw, &mut result, e) })?;
        read_segmentation(Owned::new(lib, result)?, &buffers)
    }

    /// The size of the encoded image in pixels (the prompts' coordinate space).
    pub fn size(&self) -> Result<(u32, u32)> {
        let lib = self.model.lib();
        let (mut w, mut h) = (0i32, 0i32);
        check(lib, |e| unsafe { lib.sharplight_segmentation_image_size(self.ptr, &mut w, &mut h, e) })?;
        Ok((w.max(0) as u32, h.max(0) as u32))
    }

    /// The model that encoded the image.
    pub fn model(&self) -> &Model {
        &self.model
    }
}

impl Drop for EncodedImage {
    fn drop(&mut self) {
        let lib = self.model.lib();
        let _ = check(lib, |e| unsafe { lib.sharplight_segmentation_image_destroy(self.ptr, e) });
    }
}

fn read_segmentation(r: Owned<sys::sharplight_segmentation_result>, buffers: &Buffers) -> Result<Segmentation> {
    let p = r.ptr as *const sys::sharplight_segmentation_result;
    type T = sys::sharplight_segmentation_result;
    type M = sys::sharplight_segment_mask;
    let stride = field!(p, T, mask_size);
    let masks = field!(p, T, masks, ptr::null());
    let count = if masks.is_null() { 0 } else { field!(p, T, mask_count) };
    // SAFETY: the strided masks of the result and their pixels.
    unsafe {
        Ok(Segmentation {
            masks: (0..count)
                .filter_map(|i| {
                    let m = sys::at(masks, stride, i);
                    let image = field!(m, M, mask, empty_image());
                    Some(SegmentMask { score: field!(m, M, score), area: field!(m, M, area), mask: read_image(&image, Some(buffers))? })
                })
                .collect(),
            object_score: field!(p, T, object_score),
            total_ms: field!(p, T, total_ms),
        })
    }
}

pub(crate) fn read_labels(base: *const sys::sharplight_label_score, stride: u32, count: usize) -> Vec<LabelScore> {
    type L = sys::sharplight_label_score;
    if base.is_null() {
        return Vec::new();
    }
    // SAFETY: `count` strided labels.
    unsafe {
        (0..count)
            .map(|j| {
                let l = sys::at(base, stride, j);
                LabelScore {
                    label: util::string(field!(l, L, label, ptr::null())),
                    index: field!(l, L, index),
                    score: field!(l, L, score),
                    logit: field!(l, L, logit),
                }
            })
            .collect()
    }
}

impl Model {
    /// Classifies an image: without candidates on an image classification model (task "image-classification": ViT, ResNet, ...), over the
    /// model's labels; with candidate labels ("a photo of a cat") on an image embedding model with a text side (task "image-embedding":
    /// CLIP, SigLIP), zero-shot over the candidates.
    pub fn classify_image<S: AsRef<str>>(&self, image: &Image, candidates: &[S], options: &VisionOptions) -> Result<ImageClassification> {
        let lib = self.lib();
        let img = image.raw()?;
        let mut arena = Arena::default();
        let list = arena.strs(candidates)?;
        let raw = options.raw(&mut arena, ptr::null())?;
        let mut result = ptr::null_mut();
        check(lib, |e| unsafe { lib.sharplight_model_classify_image(self.ptr(), &img, list, candidates.len(), &raw, &mut result, e) })?;
        let r = Owned::new(lib, result)?;
        let p = r.ptr as *const sys::sharplight_image_classification_result;
        type T = sys::sharplight_image_classification_result;
        Ok(ImageClassification {
            labels: read_labels(field!(p, T, labels, ptr::null()), field!(p, T, label_size), field!(p, T, label_count)),
            total_ms: field!(p, T, total_ms),
        })
    }

    /// Embeds images on an image embedding model (task "image-embedding": CLIP, SigLIP, DINOv2, ...): embedding i belongs to
    /// `images[i]`; unit length unless [`VisionOptions::no_normalize`]. The token fields are 0.
    pub fn embed_images(&self, images: &[Image], options: &VisionOptions) -> Result<Embeddings> {
        let lib = self.lib();
        let raws = images.iter().map(Image::raw).collect::<Result<Vec<_>>>()?;
        let pointers: Vec<*const sys::sharplight_image> = raws.iter().map(|r| r as *const _).collect();
        let buffers = Buffers::default();
        let output = buffers.raw();
        let mut arena = Arena::default();
        let raw = options.raw(&mut arena, &output)?;
        let list = if pointers.is_empty() { ptr::null() } else { pointers.as_ptr() };
        let mut result = ptr::null_mut();
        check(lib, |e| unsafe { lib.sharplight_model_embed_images(self.ptr(), list, images.len(), &raw, &mut result, e) })?;
        Ok(read_embeddings(Owned::new(lib, result)?, Some(&buffers)))
    }

    /// Embeds texts with the text side of an image embedding model (CLIP, SigLIP; [`crate::Status::ModelUnsupported`] for image-only
    /// models), in the space of its image embeddings: compare them by dot product for text-to-image search.
    pub fn embed_image_texts<S: AsRef<str>>(&self, texts: &[S], options: &VisionOptions) -> Result<Embeddings> {
        let lib = self.lib();
        let buffers = Buffers::default();
        let output = buffers.raw();
        let mut arena = Arena::default();
        let list = arena.strs(texts)?;
        let raw = options.raw(&mut arena, &output)?;
        let mut result = ptr::null_mut();
        check(lib, |e| unsafe { lib.sharplight_model_embed_image_texts(self.ptr(), list, texts.len(), &raw, &mut result, e) })?;
        Ok(read_embeddings(Owned::new(lib, result)?, Some(&buffers)))
    }

    /// Finds the objects in an image on an object detection model (task "object-detection": DETR, RT-DETR, YOLOS, layout detectors).
    /// Defaults: scores of 0.5 and up, at most 100 objects, masks when the model predicts them.
    pub fn detect_objects(&self, image: &Image, options: &VisionOptions) -> Result<Detections> {
        let lib = self.lib();
        let img = image.raw()?;
        let buffers = Buffers::default();
        let output = buffers.raw();
        let mut arena = Arena::default();
        let raw = options.raw(&mut arena, &output)?;
        let mut result = ptr::null_mut();
        check(lib, |e| unsafe { lib.sharplight_model_detect_objects(self.ptr(), &img, &raw, &mut result, e) })?;
        let r = Owned::new(lib, result)?;
        let p = r.ptr as *const sys::sharplight_detection_result;
        type T = sys::sharplight_detection_result;
        type O = sys::sharplight_detected_object;
        let stride = field!(p, T, object_size);
        let objects = field!(p, T, objects, ptr::null());
        let count = if objects.is_null() { 0 } else { field!(p, T, object_count) };
        // SAFETY: the strided objects of the result, their strings and masks.
        unsafe {
            Ok(Detections {
                objects: (0..count)
                    .map(|i| {
                        let o = sys::at(objects, stride, i);
                        let order = field!(o, O, reading_order, -1);
                        let mask = field!(o, O, mask, empty_image());
                        DetectedObject {
                            label: util::string(field!(o, O, label, ptr::null())),
                            class_index: field!(o, O, class_index),
                            score: field!(o, O, score),
                            bbox: BoundingBox {
                                x: field!(o, O, x),
                                y: field!(o, O, y),
                                width: field!(o, O, width),
                                height: field!(o, O, height),
                            },
                            reading_order: if order < 0 { None } else { Some(order) },
                            mask: read_image(&mask, Some(&buffers)),
                        }
                    })
                    .collect(),
                total_ms: field!(p, T, total_ms),
            })
        }
    }

    /// Estimates the depth of every pixel on a depth estimation model (task "depth-estimation": Depth Anything, DPT).
    pub fn estimate_depth(&self, image: &Image, options: &VisionOptions) -> Result<DepthMap> {
        let lib = self.lib();
        let img = image.raw()?;
        let buffers = Buffers::default();
        let output = buffers.raw();
        let mut arena = Arena::default();
        let raw = options.raw(&mut arena, &output)?;
        let mut result = ptr::null_mut();
        check(lib, |e| unsafe { lib.sharplight_model_estimate_depth(self.ptr(), &img, &raw, &mut result, e) })?;
        let r = Owned::new(lib, result)?;
        let p = r.ptr as *const sys::sharplight_depth_result;
        type T = sys::sharplight_depth_result;
        let width = field!(p, T, width).max(0) as u32;
        let height = field!(p, T, height).max(0) as u32;
        // SAFETY: width * height values.
        let values = unsafe { buffers.take(field!(p, T, values, ptr::null()), width as usize * height as usize) };
        Ok(DepthMap { width, height, values, min: field!(p, T, min), max: field!(p, T, max), total_ms: field!(p, T, total_ms) })
    }

    /// Segments the object `prompt` points at on a promptable segmentation model (task "image-segmentation": SAM 2); several candidate
    /// masks unless [`VisionOptions::single_mask`]. Each call encodes the image again: for several prompts on one image use
    /// [`Model::encode_image`].
    pub fn segment_image(&self, image: &Image, prompt: &SegmentPrompt, options: &VisionOptions) -> Result<Segmentation> {
        let lib = self.lib();
        let img = image.raw()?;
        let buffers = Buffers::default();
        let output = buffers.raw();
        let mut arena = Arena::default();
        let raw = options.raw(&mut arena, &output)?;
        let points = prompt.raw_points();
        let pr = prompt.raw(&points);
        let mut result = ptr::null_mut();
        check(lib, |e| unsafe { lib.sharplight_model_segment_image(self.ptr(), &img, &pr, &raw, &mut result, e) })?;
        read_segmentation(Owned::new(lib, result)?, &buffers)
    }

    /// Runs the expensive image stage of a promptable segmentation model (SAM 2) once; prompts on the [`EncodedImage`] are then cheap. Of
    /// `options` only the cancellation is used.
    pub fn encode_image(&self, image: &Image, options: &VisionOptions) -> Result<EncodedImage> {
        let lib = self.lib();
        let img = image.raw()?;
        let mut arena = Arena::default();
        let raw = options.raw(&mut arena, ptr::null())?;
        let mut encoded = ptr::null_mut();
        check(lib, |e| unsafe { lib.sharplight_model_encode_image(self.ptr(), &img, &raw, &mut encoded, e) })?;
        Ok(EncodedImage { model: self.clone(), ptr: encoded })
    }

    /// Labels every pixel with a class on a semantic segmentation model (task "image-segmentation-semantic": SegFormer, Mask2Former /
    /// OneFormer semantic, matting models).
    pub fn segment_semantic(&self, image: &Image, options: &VisionOptions) -> Result<SemanticSegmentation> {
        let lib = self.lib();
        let img = image.raw()?;
        let buffers = Buffers::default();
        let output = buffers.raw();
        let mut arena = Arena::default();
        let raw = options.raw(&mut arena, &output)?;
        let mut result = ptr::null_mut();
        check(lib, |e| unsafe { lib.sharplight_model_segment_semantic(self.ptr(), &img, &raw, &mut result, e) })?;
        let r = Owned::new(lib, result)?;
        let p = r.ptr as *const sys::sharplight_semantic_result;
        type T = sys::sharplight_semantic_result;
        let width = field!(p, T, width).max(0) as u32;
        let height = field!(p, T, height).max(0) as u32;
        let class_count = field!(p, T, class_count).max(0) as usize;
        let lw = field!(p, T, logits_width).max(0) as u32;
        let lh = field!(p, T, logits_height).max(0) as u32;
        let pixels = width as usize * height as usize;
        let names = field!(p, T, class_names, ptr::null());
        // SAFETY: the arrays of the result with their sizes.
        unsafe {
            Ok(SemanticSegmentation {
                width,
                height,
                classes: buffers.take(field!(p, T, classes, ptr::null()), pixels),
                class_count,
                class_names: if names.is_null() {
                    Vec::new()
                } else {
                    std::slice::from_raw_parts(names, class_count).iter().map(|&n| util::opt_string(n)).collect()
                },
                logits: buffers.take(field!(p, T, logits, ptr::null()), class_count * lw as usize * lh as usize),
                logits_width: lw,
                logits_height: lh,
                alpha: buffers.take(field!(p, T, alpha, ptr::null()), pixels),
                total_ms: field!(p, T, total_ms),
            })
        }
    }

    /// Reads the text in an image on an OCR model (task "ocr": PaddleOCR, TrOCR, Florence-2, GOT-OCR, ...).
    pub fn recognize_text(&self, image: &Image, options: &VisionOptions) -> Result<TextRecognition> {
        let lib = self.lib();
        let img = image.raw()?;
        let mut arena = Arena::default();
        let raw = options.raw(&mut arena, ptr::null())?;
        let mut result = ptr::null_mut();
        check(lib, |e| unsafe { lib.sharplight_model_recognize_text(self.ptr(), &img, &raw, &mut result, e) })?;
        let r = Owned::new(lib, result)?;
        let p = r.ptr as *const sys::sharplight_text_recognition_result;
        type T = sys::sharplight_text_recognition_result;
        type R = sys::sharplight_text_region;
        let stride = field!(p, T, region_size);
        let regions = field!(p, T, regions, ptr::null());
        let count = if regions.is_null() { 0 } else { field!(p, T, region_count) };
        // SAFETY: the strided regions and strings of the result.
        unsafe {
            Ok(TextRecognition {
                text: util::string(field!(p, T, text, ptr::null())),
                regions: (0..count)
                    .map(|i| {
                        let g = sys::at(regions, stride, i);
                        let flags = field!(g, R, flags);
                        TextRegion {
                            text: util::string(field!(g, R, text, ptr::null())),
                            bbox: (flags & sys::SHARPLIGHT_TEXT_REGION_BOX != 0).then(|| BoundingBox {
                                x: field!(g, R, x),
                                y: field!(g, R, y),
                                width: field!(g, R, width),
                                height: field!(g, R, height),
                            }),
                            confidence: (flags & sys::SHARPLIGHT_TEXT_REGION_CONFIDENCE != 0).then(|| field!(g, R, confidence)),
                        }
                    })
                    .collect(),
                total_ms: field!(p, T, total_ms),
            })
        }
    }

    /// Upscales an image on an image upscaling model (task "image-upscaling": Real-ESRGAN, SwinIR, Swin2SR).
    pub fn upscale_image(&self, image: &Image, options: &VisionOptions) -> Result<Upscaled> {
        let lib = self.lib();
        let img = image.raw()?;
        let buffers = Buffers::default();
        let output = buffers.raw();
        let mut arena = Arena::default();
        let raw = options.raw(&mut arena, &output)?;
        let mut result = ptr::null_mut();
        check(lib, |e| unsafe { lib.sharplight_model_upscale_image(self.ptr(), &img, &raw, &mut result, e) })?;
        let r = Owned::new(lib, result)?;
        let p = r.ptr as *const sys::sharplight_upscale_result;
        type T = sys::sharplight_upscale_result;
        let image = field!(p, T, image, empty_image());
        Ok(Upscaled {
            // SAFETY: the result's image.
            image: unsafe { read_image(&image, Some(&buffers)) }.unwrap_or_default(),
            scale: field!(p, T, scale),
            total_ms: field!(p, T, total_ms),
        })
    }
}
