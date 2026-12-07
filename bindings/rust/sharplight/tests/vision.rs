//! Vision tasks (#2105) against the real library (skipped without it). Models, each test skipping without its file (the Python tests'
//! variables and defaults, bindings/python/tests/task_models.py: `SHARPLIGHT_TEST_<NAME>`, else `SHARPLIGHT_SMOKE_<NAME>`, else
//! ~/models/vision/slm/<file>):
//!
//!   IMAGE_CLASSIFY_MODEL  resnet-18.slm                 IMAGE_EMBED_MODEL  siglip-base-patch16-224.slm
//!   DETECT_MODEL          rtdetr-r18vd.slm              DEPTH_MODEL        depth-anything-v2-small.slm
//!   SEGMENT_MODEL         sam2.1-hiera-tiny.slm         SEMANTIC_MODEL     segformer-b0-ade-512.slm
//!   OCR_MODEL             pp-ocrv5-mobile.slm           UPSCALE_MODEL      real-esrgan-x4plus.slm
//!   SHARPLIGHT_TEST_DEVICE  the device of every model (default cpu)
use sharplight::{Image, Model, ModelOptions, PixelFormat, SegmentPrompt, Status, VisionOptions};

mod common;
use common::{device, engine, task_model};

/// 320x240: a red 120x120 square on a blue-green gradient (the Python tests' picture).
fn picture() -> Image {
    let (width, height) = (320u32, 240u32);
    let mut pixels = Vec::with_capacity((width * height * 3) as usize);
    for y in 0..height {
        for x in 0..width {
            if (100..220).contains(&x) && (60..180).contains(&y) {
                pixels.extend_from_slice(&[200, 40, (40 + x / 2) as u8]);
            } else {
                pixels.extend_from_slice(&[0, (y / 2) as u8, (x / 2) as u8]);
            }
        }
    }
    Image::rgb(width, height, pixels)
}

fn load(name: &str, file: &str, task: &str) -> Option<Model> {
    let engine = engine()?;
    let path = task_model(name, Some(common::home().join("models/vision/slm").join(file)))?;
    Some(engine.load_model(&ModelOptions::new(path).task(task).device(device())).unwrap_or_else(|e| panic!("load {name}: {e}")))
}

fn bgra(image: &Image) -> Image {
    let pixels = image.pixels.chunks(3).flat_map(|p| [p[2], p[1], p[0], 255]).collect::<Vec<u8>>();
    Image::new(image.width, image.height, PixelFormat::Bgra8, pixels)
}

#[test]
fn classify_image() {
    let model = need!(load("IMAGE_CLASSIFY_MODEL", "resnet-18.slm", "image-classification"));
    let result = model.classify_image::<&str>(&picture(), &[], &VisionOptions { top_k: 3, ..Default::default() }).unwrap();
    assert!(result.labels.len() == 3 && result.label().is_some_and(|l| !l.is_empty()));
    assert!(result.labels[0].score >= result.labels[1].score && result.labels[1].score >= result.labels[2].score);
    let all = model.classify_image::<&str>(&picture(), &[], &VisionOptions { top_k: -1, ..Default::default() }).unwrap();
    assert!(all.labels.len() > 100);
    let top = VisionOptions { top_k: 1, ..Default::default() };
    let same = model.classify_image::<&str>(&bgra(&picture()), &[], &top).unwrap();
    assert_eq!(same.labels[0].index, result.labels[0].index);
    assert_eq!(model.estimate_depth(&picture(), &Default::default()).unwrap_err().status(), Status::ModelUnsupported);
}

#[test]
fn image_embeddings_and_zero_shot() {
    let model = need!(load("IMAGE_EMBED_MODEL", "siglip-base-patch16-224.slm", "image-embedding"));
    let images = model.embed_images(&[picture(), bgra(&picture())], &Default::default()).unwrap();
    let texts = model.embed_image_texts(&["a red square", "a photo of a dog"], &Default::default()).unwrap();
    assert!(images.len() == 2 && texts.len() == 2 && images.dimensions == texts.dimensions && images.dimensions > 0);
    let norm = |v: &[f32]| v.iter().map(|x| x * x).sum::<f32>().sqrt();
    assert!((norm(images.get(0).unwrap()) - 1.0).abs() < 1e-3);
    assert!(images.get(0).unwrap().iter().zip(images.get(1).unwrap()).all(|(a, b)| (a - b).abs() < 1e-3));
    let raw = model.embed_images(&[picture()], &VisionOptions { no_normalize: true, ..Default::default() }).unwrap();
    assert!(raw.len() == 1 && (norm(raw.get(0).unwrap()) - 1.0).abs() > 1e-3);
    let result = model.classify_image(&picture(), &["a photo of a dog", "a red square"], &Default::default()).unwrap();
    assert_eq!((result.label(), result.labels[0].index), (Some("a red square"), 1));
}

#[test]
fn detect_objects() {
    let model = need!(load("DETECT_MODEL", "rtdetr-r18vd.slm", "object-detection"));
    let options = VisionOptions { score_threshold: Some(0.1), max_detections: 5, ..Default::default() };
    let result = model.detect_objects(&picture(), &options).unwrap();
    assert!(!result.objects.is_empty() && result.objects.len() <= 5);
    let best = &result.objects[0];
    assert!(!best.label.is_empty() && (0.1..=1.0).contains(&best.score) && best.bbox.width > 0.0);
    assert!(best.bbox.x + best.bbox.width <= 320.5);
    assert!(result.objects.iter().all(|o| o.score >= 0.1));
}

#[test]
fn estimate_depth() {
    let model = need!(load("DEPTH_MODEL", "depth-anything-v2-small.slm", "depth-estimation"));
    let depth = model.estimate_depth(&picture(), &Default::default()).unwrap();
    assert_eq!((depth.width, depth.height, depth.values.len()), (320, 240, 320 * 240));
    assert!(depth.min < depth.max && (depth.min..=depth.max).contains(&depth.get(0, 0).unwrap()));
    let small = model.estimate_depth(&picture(), &VisionOptions { model_size: true, ..Default::default() }).unwrap();
    assert_eq!(small.values.len(), (small.width * small.height) as usize);
}

#[test]
fn segment_image() {
    let model = need!(load("SEGMENT_MODEL", "sam2.1-hiera-tiny.slm", "image-segmentation"));
    let square = 120.0 * 120.0;
    let result = model.segment_image(&picture(), &SegmentPrompt::point(160.0, 120.0), &Default::default()).unwrap();
    assert!(result.masks.len() > 1 && result.masks[0].score >= result.masks.last().unwrap().score);
    let best = &result.masks[0];
    assert_eq!((best.mask.width, best.mask.height, best.mask.format), (320, 240, PixelFormat::Gray8));
    assert!((best.area as f64 - square).abs() < square * 0.1, "{}", best.area);
    assert_eq!(best.mask.pixels.iter().filter(|&&v| v != 0).count() as u64, best.area);
    let single = VisionOptions { single_mask: true, ..Default::default() };
    let encoded = model.encode_image(&picture(), &Default::default()).unwrap();
    assert_eq!(encoded.size().unwrap(), (320, 240));
    let one = encoded.segment(&SegmentPrompt::point(160.0, 120.0), &single).unwrap();
    assert!(one.masks.len() == 1 && (one.masks[0].area as f64 - square).abs() < square * 0.1);
    let boxed = encoded.segment(&SegmentPrompt::bbox(100.0, 60.0, 220.0, 180.0), &single).unwrap();
    assert!((boxed.masks[0].area as f64 - square).abs() < square * 0.1);
    let shared = std::sync::Arc::new(encoded);
    let other = shared.clone();
    let area = std::thread::spawn(move || other.segment(&SegmentPrompt::point(160.0, 120.0), &single).unwrap().masks[0].area);
    assert_eq!(area.join().unwrap(), one.masks[0].area);
    drop(shared);
    assert_eq!(
        model.segment_image(&picture(), &SegmentPrompt::default(), &Default::default()).unwrap_err().status(),
        Status::InvalidArgument
    );
    // Unloading the model invalidates the encoding; dropping it afterwards is still fine.
    let encoded = model.encode_image(&picture(), &Default::default()).unwrap();
    model.unload(0).unwrap();
    assert_eq!(encoded.size().unwrap_err().status(), Status::InvalidState);
    drop(encoded);
}

#[test]
fn segment_semantic() {
    let model = need!(load("SEMANTIC_MODEL", "segformer-b0-ade-512.slm", "image-segmentation-semantic"));
    let result = model.segment_semantic(&picture(), &VisionOptions { logits: true, ..Default::default() }).unwrap();
    assert_eq!((result.width, result.height, result.classes.len()), (320, 240, 320 * 240));
    assert!(result.class_count > 1 && result.class_names.len() == result.class_count);
    assert!(result.classes.iter().step_by(97).all(|&c| c >= 0 && (c as usize) < result.class_count));
    assert_eq!(result.logits.len(), result.class_count * (result.logits_width * result.logits_height) as usize);
    assert!(result.class_name(result.class_at(0, 0).unwrap()).is_some());
}

#[test]
fn recognize_text() {
    let model = need!(load("OCR_MODEL", "pp-ocrv5-mobile.slm", "ocr"));
    // A white canvas with black bars: no font rendering here, so only the result's shape is checked.
    let (w, h) = (480u32, 96u32);
    let mut pixels = vec![255u8; (w * h * 3) as usize];
    for y in 30..66 {
        for x in (40..440).filter(|x| x % 24 < 12) {
            let i = ((y * w + x) * 3) as usize;
            pixels[i..i + 3].copy_from_slice(&[0, 0, 0]);
        }
    }
    let result = model.recognize_text(&Image::rgb(w, h, pixels), &Default::default()).unwrap();
    assert!(result.total_ms > 0.0);
    assert!(result.regions.iter().all(|r| r.confidence.is_none_or(|c| (0.0..=1.0).contains(&c))));
}

#[test]
fn upscale_image() {
    let model = need!(load("UPSCALE_MODEL", "real-esrgan-x4plus.slm", "image-upscaling"));
    let small = Image::rgb(48, 32, picture().pixels[..48 * 32 * 3].to_vec());
    let result = model.upscale_image(&small, &Default::default()).unwrap();
    let s = result.scale as u32;
    assert!(s > 1 && (result.image.width, result.image.height) == (48 * s, 32 * s));
    assert_eq!(result.image.pixels.len(), (48 * 32 * 3 * s * s) as usize);
}

#[test]
fn invalid_images_fail_before_the_call() {
    let model = need!(load("IMAGE_CLASSIFY_MODEL", "resnet-18.slm", "image-classification"));
    let short = Image::rgb(4, 4, vec![0; 10]);
    assert_eq!(model.classify_image::<&str>(&short, &[], &Default::default()).unwrap_err().status(), Status::InvalidArgument);
}
