//! Image / video / 3D generation and video enhancement (#2105) against the real library (skipped without it), on the tiny models of the
//! Python tests (bindings/python/tests/task_models.py; artifact models/python-task-models-issue-2046.tar.gz, extract into ~/models):
//!
//!   IMAGE_MODEL      ~/models/python-tests/tiny-flux.slm         VIDEO_MODEL  ~/models/python-tests/cogvideo.slm
//!   VIDEO_I2V_MODEL  ~/models/python-tests/cogvideo-i2v.slm      ENHANCE_MODEL, MESH_MODEL: only through the variables
//!
//! Each from `SHARPLIGHT_TEST_<NAME>`, else `SHARPLIGHT_SMOKE_<NAME>`, else the default; SHARPLIGHT_TEST_DEVICE (default cpu).
use std::sync::OnceLock;

use sharplight::{
    Cancellation, GenerationPhase, Image, ImageGenerationOptions, MeshGenerationOptions, MeshView, Model, ModelOptions, PixelFormat,
    Status, VideoEnhancementOptions, VideoGenerationOptions,
};

mod common;
use common::{device, engine, python_tests, task_model};

fn load(name: &str, default: Option<std::path::PathBuf>, task: &str) -> Option<Model> {
    let engine = engine()?;
    let path = task_model(name, default)?;
    Some(engine.load_model(&ModelOptions::new(path).task(task).device(device())).unwrap_or_else(|e| panic!("load {name}: {e}")))
}

fn generator() -> Option<Model> {
    static MODEL: OnceLock<Option<Model>> = OnceLock::new();
    MODEL.get_or_init(|| load("IMAGE_MODEL", python_tests("tiny-flux.slm"), "image-generation")).clone()
}

fn small(seed: Option<u64>) -> ImageGenerationOptions {
    ImageGenerationOptions { width: 64, height: 64, steps: 2, seed, ..Default::default() }
}

#[test]
fn generate_image() {
    let model = need!(generator());
    let info = model.image_generation_info().unwrap();
    assert!(info.width > 0 && info.steps > 0 && info.sampler.is_some());
    assert!(info.size_multiple > 0 && 64 % info.size_multiple == 0); // the 64-pixel runs below are multiples of it
    let mut progress = Vec::new();
    let options = ImageGenerationOptions { count: 2, preview_interval: 1, ..small(Some(7)) };
    let result = model.generate_image_with("a cat", &options, |p| progress.push(p.clone())).unwrap();
    assert!(result.images.len() == 2 && result.seed == 7);
    assert!(result.images.iter().all(|i| (i.width, i.height, i.format, i.pixels.len()) == (64, 64, PixelFormat::Rgb8, 64 * 64 * 3)));
    assert!(progress.iter().any(|p| p.phase == GenerationPhase::Denoising && p.total_steps > 0));
    assert!(progress.iter().any(|p| !p.previews.is_empty()) && progress.last().unwrap().fraction > 0.0);
    let again = model.generate_image("a cat", &small(Some(7))).unwrap();
    assert_eq!(again.images[0].pixels, result.images[0].pixels);
}

#[test]
fn image_to_image() {
    let model = need!(generator());
    let source = Image::rgb(64, 64, (0..64 * 64 * 3).map(|i| i as u8).collect::<Vec<_>>());
    let options = ImageGenerationOptions { image: Some(source), strength: 0.5, steps: 2, seed: Some(1), ..Default::default() };
    let result = model.generate_image("a cat", &options).unwrap();
    assert_eq!((result.images[0].width, result.images[0].height), (64, 64));
}

#[test]
fn generation_callback_panics_and_cancellation() {
    let model = need!(generator());
    let panicked = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
        let _ = model.generate_image_with("a cat", &small(None), |_| panic!("stop here"));
    }));
    assert_eq!(*panicked.unwrap_err().downcast::<&str>().unwrap(), "stop here");
    let cancellation = Cancellation::new().unwrap();
    cancellation.cancel();
    let options = ImageGenerationOptions { cancellation: Some(cancellation), ..small(None) };
    assert_eq!(model.generate_image("a cat", &options).unwrap_err().status(), Status::Cancelled);
    let cancellation = Cancellation::new().unwrap();
    let options = ImageGenerationOptions { cancellation: Some(cancellation.clone()), ..small(None) };
    let error = model.generate_image_with("a cat", &options, |_| cancellation.cancel()).unwrap_err();
    assert!(error.is_cancelled(), "{error}");
}

#[test]
fn generate_video() {
    let model = need!(load("VIDEO_MODEL", python_tests("cogvideo.slm"), "video-generation"));
    let info = model.video_generation_info().unwrap();
    assert!(info.size_multiple > 0 && info.frame_step > 0);
    let size = 2 * info.size_multiple;
    let mut phases = Vec::new();
    let options =
        VideoGenerationOptions { width: size, height: size, frames: 1 + info.frame_step, steps: 2, seed: Some(3), ..Default::default() };
    let video = model.generate_video_with("a cat", &options, |p| phases.push(p.phase)).unwrap();
    assert!(!video.frames.is_empty() && video.seed == 3 && video.frames_per_second > 0.0);
    assert_eq!((video.frames[0].width, video.frames[0].height), (size as u32, size as u32));
    assert!(phases.contains(&GenerationPhase::Denoising) && phases.contains(&GenerationPhase::Decoding));
}

#[test]
fn image_to_video() {
    let model = need!(load("VIDEO_I2V_MODEL", python_tests("cogvideo-i2v.slm"), "video-generation"));
    let info = model.video_generation_info().unwrap();
    assert!(info.image);
    let first = Image::filled(64, 64, PixelFormat::Rgb8, &[128, 128, 128]);
    let options = VideoGenerationOptions { image: Some(first), frames: 1 + info.frame_step, steps: 2, seed: Some(1), ..Default::default() };
    assert!(!model.generate_video("a cat", &options).unwrap().frames.is_empty());
}

#[test]
fn enhance_video() {
    let model = need!(load("ENHANCE_MODEL", None, "video-enhancement"));
    let info = model.video_enhancement_info().unwrap();
    let frame = Image::rgb(32, 32, (0..32 * 32 * 3).map(|i| i as u8).collect::<Vec<_>>());
    let mut reports = 0;
    let options = VideoEnhancementOptions { scale: 2.0, seed: Some(1), ..Default::default() };
    let video = model.enhance_video_with(&[frame.clone(), frame], &options, |_| reports += 1).unwrap();
    assert!(!video.frames.is_empty() && (video.frames[0].width, video.frames[0].height) == (64, 64) && reports > 0);
    assert!(info.size_multiple > 0);
}

#[test]
fn generate_mesh() {
    let model = need!(load("MESH_MODEL", None, "3d-generation"));
    let info = model.mesh_generation_info().unwrap();
    let photo =
        Image::rgb(64, 64, (0..64 * 64 * 3).map(|i| if (16..48).contains(&((i / 3) % 64)) { 200 } else { 30 }).collect::<Vec<u8>>());
    let views: Vec<MeshView> = if info.takes_images { vec![photo.into()] } else { Vec::new() };
    let options = MeshGenerationOptions {
        prompt: (!info.takes_images).then(|| "a cube".into()),
        seed: Some(1),
        resolution: 64,
        glb: true,
        ..Default::default()
    };
    let mut fractions = Vec::new();
    let mesh = model.generate_mesh_with(&views, &options, |p| fractions.push(p.fraction)).unwrap();
    assert!(mesh.vertex_count() > 0 && mesh.positions.len() == 3 * mesh.vertex_count());
    if !mesh.point_cloud {
        assert!(mesh.triangle_count() > 0 && mesh.glb.starts_with(b"glTF"));
    }
    assert!(!fractions.is_empty() && fractions.iter().all(|f| (0.0..=1.0).contains(f)));
}
