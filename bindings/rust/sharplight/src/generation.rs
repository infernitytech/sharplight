//! Image, video and 3D generation and video enhancement (docs/c-api.md, "Image generation", "Video generation", "Video enhancement",
//! "3D generation"), with [`GenerationProgress`] callbacks (preview images) and cancellation. The pixels, frames, sound tracks and mesh
//! arrays of the results are written straight into the result's `Vec`s (an internal output allocator, no copy).
use std::ffi::c_void;
use std::ptr;

use sharplight_sys as sys;

use crate::error::{check, Result};
use crate::image::{images_ptr, raw_images, read_image};
use crate::output::Buffers;
use crate::tasks::cancel_ptr;
use crate::util::{self, field, Arena, Owned, Panics};
use crate::{Audio, Cancellation, Image, Model};

/// What a generation is doing.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
#[non_exhaustive]
pub enum GenerationPhase {
    /// Diffusion steps.
    Denoising,
    /// Encoding the prompt and the input images.
    Conditioning,
    /// Decoding latents to pixels (video: frames or tiles).
    Decoding,
    /// Video enhancement: encoding the input frames.
    Encoding,
    /// Video enhancement: restoring the frames' latents.
    Restoring,
    /// 3D generation: no steps, only a fraction.
    Working,
    /// A phase this crate does not know (a newer library).
    Other(i32),
}

impl GenerationPhase {
    fn from_raw(phase: i32) -> GenerationPhase {
        match phase as u32 {
            sys::SHARPLIGHT_GENERATION_DENOISING => GenerationPhase::Denoising,
            sys::SHARPLIGHT_GENERATION_CONDITIONING => GenerationPhase::Conditioning,
            sys::SHARPLIGHT_GENERATION_DECODING => GenerationPhase::Decoding,
            sys::SHARPLIGHT_GENERATION_ENCODING => GenerationPhase::Encoding,
            sys::SHARPLIGHT_GENERATION_RESTORING => GenerationPhase::Restoring,
            sys::SHARPLIGHT_GENERATION_WORKING => GenerationPhase::Working,
            _ => GenerationPhase::Other(phase),
        }
    }
}

/// One progress report of an image, video or 3D generation.
#[derive(Debug, Clone, PartialEq)]
pub struct GenerationProgress {
    pub phase: GenerationPhase,
    /// Steps of the phase done.
    pub step: i32,
    /// Steps of the phase; 0 = unknown.
    pub total_steps: i32,
    /// 0..1, the phase's progress.
    pub fraction: f64,
    /// RGB8 previews (`preview_interval` of the options; a video preview has several frames); empty in most reports.
    pub previews: Vec<Image>,
}

struct ProgressSink<'a> {
    on_progress: Option<&'a mut dyn FnMut(&GenerationProgress)>,
    panics: Panics,
}

unsafe extern "C" fn progress_trampoline(user_data: *mut c_void, progress: *const sys::sharplight_generation_progress) {
    let sink = &mut *(user_data as *mut ProgressSink);
    let ProgressSink { on_progress, panics } = sink;
    let Some(f) = on_progress.as_mut() else { return };
    panics.guard(|| {
        type T = sys::sharplight_generation_progress;
        let p = progress;
        let previews = field!(p, T, previews, ptr::null());
        let count = if previews.is_null() { 0 } else { field!(p, T, preview_count) };
        let stride = field!(p, T, preview_size);
        let report = GenerationProgress {
            phase: GenerationPhase::from_raw(field!(p, T, phase)),
            step: field!(p, T, step),
            total_steps: field!(p, T, total_steps),
            fraction: field!(p, T, fraction),
            // SAFETY: the strided previews of the report, valid during the callback (copied).
            previews: (0..count).filter_map(|i| read_image(&*sys::at(previews, stride, i), None)).collect(),
        };
        f(&report);
    });
}

impl<'a> ProgressSink<'a> {
    fn new(on_progress: Option<&'a mut dyn FnMut(&GenerationProgress)>) -> ProgressSink<'a> {
        ProgressSink { on_progress, panics: Panics::default() }
    }

    /// The callback and its user data.
    fn raw(&mut self) -> (sys::sharplight_generation_callback, *mut c_void) {
        if self.on_progress.is_some() {
            (Some(progress_trampoline), self as *mut ProgressSink as *mut c_void)
        } else {
            (None, ptr::null_mut())
        }
    }
}

fn opt_image(image: &Option<Image>) -> Result<Option<sys::sharplight_image>> {
    image.as_ref().map(Image::raw).transpose()
}

fn opt_ptr<T>(v: &Option<T>) -> *const T {
    v.as_ref().map_or(ptr::null(), |v| v as *const T)
}

fn flag(on: bool, flag: u32) -> u32 {
    if on {
        flag
    } else {
        0
    }
}

/// Both values of a forced on / off flag pair (`None` = the model's default).
fn tri(value: Option<bool>, on: u32, off: u32) -> u32 {
    match value {
        Some(true) => on,
        Some(false) => off,
        None => 0,
    }
}

/// The images of a strided result array.
///
/// # Safety
/// `base` points to `count` images `stride` bytes apart (or is NULL).
unsafe fn read_images(base: *const sys::sharplight_image, stride: u32, count: usize, buffers: &Buffers) -> Vec<Image> {
    if base.is_null() {
        return Vec::new();
    }
    (0..count).filter_map(|i| read_image(&*sys::at(base, stride, i), Some(buffers))).collect()
}

// ---- Image generation ----------------------------------------------------------------------------------------------------------------

/// What an image generation model does by default and supports ([`Model::image_generation_info`]).
#[derive(Debug, Clone, PartialEq)]
pub struct ImageGenerationInfo {
    pub width: i32,
    pub height: i32,
    pub steps: i32,
    pub guidance_scale: f32,
    pub image_guidance_scale: f32,
    pub aesthetic_score: f32,
    /// The default sampler.
    pub sampler: Option<String>,
    /// 0 = no reference images.
    pub max_reference_images: i32,
    /// ControlNets the model was loaded with.
    pub control_nets: i32,
    /// The modes of a union ControlNet ([`ImageControl::mode`]).
    pub control_modes: Vec<i32>,
    /// What a requested width / height must be a multiple of (64 SD 1.5 / 2.x, 32 SDXL, 16 FLUX / SD3 / ...); 0 = not known.
    pub size_multiple: i32,
    /// Classifier-free guidance (negative prompt and guidance scale have an effect).
    pub guidance: bool,
    /// [`ImageGenerationOptions::image_guidance_scale`] (instruction editing).
    pub image_guidance: bool,
    /// [`ImageGenerationOptions::aesthetic_score`].
    pub aesthetic: bool,
    /// [`ImageGenerationOptions::tiny_autoencoder`].
    pub tiny_autoencoder: bool,
    /// [`ImageGenerationOptions::controls`].
    pub control: bool,
    /// An inpainting ControlNet: controls take the request's image and mask.
    pub inpainting_control: bool,
    /// A latent ControlNet: [`ImageControl::half_byte_range`] applies.
    pub control_encoding: bool,
}

/// One control condition (ControlNet) of an image generation.
#[derive(Debug, Clone, Default, PartialEq)]
pub struct ImageControl {
    /// The condition image; `None` = the request's image (inpainting ControlNets).
    pub image: Option<Image>,
    /// Union ControlNets: one of [`ImageGenerationInfo::control_modes`].
    pub mode: Option<i32>,
    /// Conditioning scale; 0 = 1.
    pub scale: f32,
    /// The fraction of the steps where the control starts, 0..1.
    pub start: f32,
    /// ... and where it ends; 0 = 1.
    pub end: f32,
    /// Latent ControlNets: encode the image as `x * 255 * 0.5 + 0.5` instead of `2x - 1` (SD 3.5 Large canny).
    pub half_byte_range: bool,
}

impl ImageControl {
    /// A control from `image` at `scale`.
    pub fn new(image: Image, scale: f32) -> ImageControl {
        ImageControl { image: Some(image), scale, ..Default::default() }
    }
}

/// Options of [`Model::generate_image`] (0 / `None` = the model's default).
#[derive(Debug, Clone, Default)]
pub struct ImageGenerationOptions {
    /// What not to generate (models with classifier-free guidance).
    pub negative_prompt: Option<String>,
    /// A sampler name, e.g. "euler", "dpm++".
    pub sampler: Option<String>,
    /// An input image: image-to-image (with `strength`), inpainting (with `mask`) or the image to edit (instruction editing models).
    pub image: Option<Image>,
    /// Inpainting: white (255) = regenerate, black = keep; the size of `image` (GRAY8 or the first channel).
    pub mask: Option<Image>,
    /// Reference images of editing models ([`ImageGenerationInfo::max_reference_images`]).
    pub reference_images: Vec<Image>,
    /// ControlNet conditions ([`ImageGenerationInfo::control`]).
    pub controls: Vec<ImageControl>,
    /// Reproducible noise (image i uses seed + i).
    pub seed: Option<u64>,
    /// Pixels; 0 = the model's default (or the input image's size).
    pub width: i32,
    pub height: i32,
    /// Denoising steps.
    pub steps: i32,
    /// Images to generate; 0 = 1.
    pub count: i32,
    /// With a progress callback: a low-resolution preview every n steps; 0 = none.
    pub preview_interval: i32,
    /// Classifier-free guidance (or the distilled guidance of FLUX dev); 0 = the default, 1 = off.
    pub guidance_scale: f32,
    /// Instruction editing models: how closely to keep the input image.
    pub image_guidance_scale: f32,
    /// Image-to-image: how much to change the input image, 0..1; 0 = 0.75.
    pub strength: f32,
    /// SDXL refiner micro-conditioning.
    pub aesthetic_score: f32,
    pub negative_aesthetic_score: f32,
    /// Models with a refiner: the fraction of the steps where it takes over, 0..1; 0 = 0.8.
    pub refiner_start: f32,
    /// Decode with the model's tiny autoencoder: faster, visibly lower fidelity.
    pub tiny_autoencoder: bool,
    pub cancellation: Option<Cancellation>,
}

/// The result of [`Model::generate_image`].
#[derive(Debug, Clone, PartialEq)]
pub struct GeneratedImages {
    /// RGB8, tightly packed.
    pub images: Vec<Image>,
    /// The seed of the first image (image i used seed + i): pass it back to reproduce the run.
    pub seed: u64,
    pub total_ms: f64,
}

// ---- Video generation and enhancement ------------------------------------------------------------------------------------------------

/// What a video generation model does by default and supports ([`Model::video_generation_info`]).
#[derive(Debug, Clone, PartialEq)]
pub struct VideoGenerationInfo {
    pub width: i32,
    pub height: i32,
    pub frames: i32,
    pub steps: i32,
    pub frames_per_second: f64,
    pub guidance_scale: f32,
    /// Width and height must be multiples of it.
    pub size_multiple: i32,
    /// Frame counts the model takes are 1 + a multiple of it.
    pub frame_step: i32,
    pub sampler: Option<String>,
    /// The default negative prompt.
    pub negative_prompt: Option<String>,
    /// Takes a first frame (image-to-video).
    pub image: bool,
    /// Needs one (an image-to-video model).
    pub requires_image: bool,
    /// Takes a last frame.
    pub last_image: bool,
    /// Dynamic guidance is on by default.
    pub dynamic_guidance: bool,
}

/// Options of [`Model::generate_video`] (0 / `None` = the model's default).
#[derive(Debug, Clone, Default)]
pub struct VideoGenerationOptions {
    /// `None` = the model's default negative prompt.
    pub negative_prompt: Option<String>,
    pub sampler: Option<String>,
    /// Image-to-video: the first frame ([`VideoGenerationInfo::image`]).
    pub image: Option<Image>,
    /// The last frame ([`VideoGenerationInfo::last_image`]).
    pub last_image: Option<Image>,
    pub seed: Option<u64>,
    pub frames_per_second: f64,
    /// A multiple of [`VideoGenerationInfo::size_multiple`]; 0 = the default (or the image's size).
    pub width: i32,
    pub height: i32,
    /// Frames to generate (the model may round to its frame step).
    pub frames: i32,
    pub steps: i32,
    /// With a progress callback: a preview clip every n denoising steps; 0 = none.
    pub preview_interval: i32,
    pub guidance_scale: f32,
    /// The low-noise expert's guidance (Wan 2.2 A14B); 0 = `guidance_scale`.
    pub guidance_scale_2: f32,
    /// Force CogVideoX's dynamic guidance on or off.
    pub dynamic_guidance: Option<bool>,
    /// Force the tiled VAE decode on or off (`None` = by the video's size).
    pub tiled_decode: Option<bool>,
    pub cancellation: Option<Cancellation>,
}

/// A video: the result of [`Model::generate_video`] and [`Model::enhance_video`].
#[derive(Debug, Clone, PartialEq)]
pub struct Video {
    /// RGB8, tightly packed, all of one size.
    pub frames: Vec<Image>,
    pub frames_per_second: f64,
    /// Pass it back to reproduce the run.
    pub seed: u64,
    /// The sound track, if the model makes one (LTX-2).
    pub audio: Option<Audio>,
    pub total_ms: f64,
}

/// Colour correction of a video enhancement.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Hash)]
pub enum ColorCorrection {
    /// The model's default.
    #[default]
    Default,
    None,
    Wavelet,
    AdaIn,
}

impl ColorCorrection {
    fn raw(self) -> i32 {
        (match self {
            ColorCorrection::Default => sys::SHARPLIGHT_COLOR_CORRECTION_DEFAULT,
            ColorCorrection::None => sys::SHARPLIGHT_COLOR_CORRECTION_NONE,
            ColorCorrection::Wavelet => sys::SHARPLIGHT_COLOR_CORRECTION_WAVELET,
            ColorCorrection::AdaIn => sys::SHARPLIGHT_COLOR_CORRECTION_ADAIN,
        }) as i32
    }

    fn from_raw(v: i32) -> ColorCorrection {
        match v as u32 {
            sys::SHARPLIGHT_COLOR_CORRECTION_NONE => ColorCorrection::None,
            sys::SHARPLIGHT_COLOR_CORRECTION_WAVELET => ColorCorrection::Wavelet,
            sys::SHARPLIGHT_COLOR_CORRECTION_ADAIN => ColorCorrection::AdaIn,
            _ => ColorCorrection::Default,
        }
    }
}

/// What a video enhancement model does by default ([`Model::video_enhancement_info`]).
#[derive(Debug, Clone, PartialEq)]
pub struct VideoEnhancementInfo {
    pub color_correction: ColorCorrection,
    /// Default upscaling factor.
    pub scale: f32,
    pub frames_per_batch: i32,
    /// The network works on multiples of it (other sizes are padded and cropped back).
    pub size_multiple: i32,
    /// Frame counts are padded to 1 + a multiple of it.
    pub frame_multiple: i32,
}

/// Options of [`Model::enhance_video`] (0 / `None` = the model's default).
#[derive(Debug, Clone, Default)]
pub struct VideoEnhancementOptions {
    pub seed: Option<u64>,
    /// Of the input; 0 = 24.
    pub frames_per_second: f64,
    /// Output size; only one of width / height keeps the input's aspect ratio; neither = input size * scale.
    pub width: i32,
    pub height: i32,
    /// Upscaling factor when width / height are 0.
    pub scale: f32,
    /// Frames restored at once (memory vs. temporal consistency).
    pub frames_per_batch: i32,
    pub color_correction: ColorCorrection,
    pub cancellation: Option<Cancellation>,
}

// ---- 3D generation -------------------------------------------------------------------------------------------------------------------

/// Which side of the object a [`MeshView`] shows (multi-view models).
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Hash)]
pub enum Side {
    #[default]
    Unknown,
    Front,
    Left,
    Back,
    Right,
}

impl Side {
    fn raw(self) -> i32 {
        (match self {
            Side::Unknown => sys::SHARPLIGHT_SIDE_UNKNOWN,
            Side::Front => sys::SHARPLIGHT_SIDE_FRONT,
            Side::Left => sys::SHARPLIGHT_SIDE_LEFT,
            Side::Back => sys::SHARPLIGHT_SIDE_BACK,
            Side::Right => sys::SHARPLIGHT_SIDE_RIGHT,
        }) as i32
    }
}

/// One input view of a 3D generation.
#[derive(Debug, Clone, Default, PartialEq)]
pub struct MeshView {
    /// The photo of the object.
    pub image: Image,
    /// The object's mask (255 = object), the size of `image`: GRAY8, or the alpha of RGBA8 / BGRA8; `None` = the model removes the
    /// background itself (or the image's own alpha).
    pub foreground: Option<Image>,
    pub side: Side,
}

impl From<Image> for MeshView {
    fn from(image: Image) -> MeshView {
        MeshView { image, ..Default::default() }
    }
}

/// Options of [`Model::generate_mesh`] (0 / `None` = the model's default).
#[derive(Debug, Clone, Default)]
pub struct MeshGenerationOptions {
    /// Text-to-3D models.
    pub prompt: Option<String>,
    /// Diffusion models: reproducible noise.
    pub seed: Option<u64>,
    /// Marching-cubes grid resolution.
    pub resolution: i32,
    /// Diffusion steps.
    pub steps: i32,
    pub guidance_scale: f32,
    /// How much of the image the object fills after cropping, 0..1.
    pub foreground_ratio: f32,
    /// Force the background removal on or off.
    pub remove_background: Option<bool>,
    /// Also write the mesh as binary glTF ([`Mesh::glb`]).
    pub glb: bool,
    pub cancellation: Option<Cancellation>,
}

/// The result of [`Model::generate_mesh`].
#[derive(Debug, Clone, PartialEq)]
pub struct Mesh {
    /// `vertices * 3`: x, y, z.
    pub positions: Vec<f32>,
    /// `vertices * 3`, or empty.
    pub normals: Vec<f32>,
    /// `vertices * 3`: r, g, b, or empty.
    pub colors: Vec<u8>,
    /// `triangles * 3` vertex indices (counter-clockwise); empty for a point cloud.
    pub indices: Vec<i32>,
    /// With [`MeshGenerationOptions::glb`]: the mesh as a .glb file.
    pub glb: Vec<u8>,
    /// A coloured point cloud, not a triangle mesh.
    pub point_cloud: bool,
    pub seed: u64,
    pub total_ms: f64,
}

impl Mesh {
    pub fn vertex_count(&self) -> usize {
        self.positions.len() / 3
    }

    pub fn triangle_count(&self) -> usize {
        self.indices.len() / 3
    }
}

/// What a 3D generation model does by default and supports ([`Model::mesh_generation_info`]).
#[derive(Debug, Clone, PartialEq)]
pub struct MeshGenerationInfo {
    /// Views per call.
    pub max_images: i32,
    /// Defaults; 0 = not applicable.
    pub steps: i32,
    pub guidance_scale: f32,
    pub resolution: i32,
    /// Its output is a point cloud.
    pub point_cloud: bool,
    /// Takes images.
    pub takes_images: bool,
    /// Takes a prompt.
    pub takes_prompt: bool,
    /// Vertices have colours.
    pub colors: bool,
    /// A diffusion model (steps, guidance scale, seed).
    pub diffusion: bool,
}

// ---- The calls -----------------------------------------------------------------------------------------------------------------------

impl Model {
    /// The defaults and capabilities of an image generation model (task "image-generation").
    pub fn image_generation_info(&self) -> Result<ImageGenerationInfo> {
        let lib = self.lib();
        let mut info = ptr::null_mut();
        check(lib, |e| unsafe { lib.sharplight_model_get_image_generation_info(self.ptr(), &mut info, e) })?;
        let r = Owned::new(lib, info)?;
        let p = r.ptr as *const sys::sharplight_image_generation_info;
        type T = sys::sharplight_image_generation_info;
        let flags = field!(p, T, flags);
        let has = |f: u32| flags & f != 0;
        // SAFETY: the strings and arrays of the result.
        unsafe {
            Ok(ImageGenerationInfo {
                width: field!(p, T, width),
                height: field!(p, T, height),
                steps: field!(p, T, steps),
                guidance_scale: field!(p, T, guidance_scale),
                image_guidance_scale: field!(p, T, image_guidance_scale),
                aesthetic_score: field!(p, T, aesthetic_score),
                sampler: util::opt_string(field!(p, T, sampler, ptr::null())),
                max_reference_images: field!(p, T, max_reference_images),
                control_nets: field!(p, T, control_nets),
                control_modes: util::slice(field!(p, T, control_modes, ptr::null()), field!(p, T, control_mode_count)),
                size_multiple: field!(p, T, size_multiple),
                guidance: has(sys::SHARPLIGHT_IMAGE_GENERATION_GUIDANCE),
                image_guidance: has(sys::SHARPLIGHT_IMAGE_GENERATION_IMAGE_GUIDANCE),
                aesthetic: has(sys::SHARPLIGHT_IMAGE_GENERATION_AESTHETIC_SCORE),
                tiny_autoencoder: has(sys::SHARPLIGHT_IMAGE_GENERATION_TINY_AUTOENCODER),
                control: has(sys::SHARPLIGHT_IMAGE_GENERATION_CONTROL),
                inpainting_control: has(sys::SHARPLIGHT_IMAGE_GENERATION_INPAINTING_CONTROL),
                control_encoding: has(sys::SHARPLIGHT_IMAGE_GENERATION_CONTROL_ENCODING),
            })
        }
    }

    /// Generates images from `prompt` on an image generation model (task "image-generation": Stable Diffusion, SDXL, SD3, FLUX, Z-Image,
    /// Qwen-Image, ...): text-to-image, image-to-image, inpainting, editing with reference images, ControlNets.
    pub fn generate_image(&self, prompt: &str, options: &ImageGenerationOptions) -> Result<GeneratedImages> {
        self.generate_image_raw(prompt, options, None)
    }

    /// [`Model::generate_image`] with progress reports (and previews) on this thread; the callback may cancel the options'
    /// cancellation.
    pub fn generate_image_with(
        &self,
        prompt: &str,
        options: &ImageGenerationOptions,
        mut on_progress: impl FnMut(&GenerationProgress),
    ) -> Result<GeneratedImages> {
        self.generate_image_raw(prompt, options, Some(&mut on_progress))
    }

    fn generate_image_raw(
        &self,
        prompt: &str,
        options: &ImageGenerationOptions,
        on_progress: Option<&mut dyn FnMut(&GenerationProgress)>,
    ) -> Result<GeneratedImages> {
        let lib = self.lib();
        let mut arena = Arena::default();
        let text = arena.str(prompt)?;
        let image = opt_image(&options.image)?;
        let mask = opt_image(&options.mask)?;
        let references = raw_images(&options.reference_images)?;
        let control_images = options.controls.iter().map(|c| opt_image(&c.image)).collect::<Result<Vec<_>>>()?;
        let controls: Vec<sys::sharplight_image_control> = options
            .controls
            .iter()
            .zip(&control_images)
            .map(|(c, image)| sys::sharplight_image_control {
                struct_size: std::mem::size_of::<sys::sharplight_image_control>() as u32,
                mode: c.mode.map_or(0, |m| m + 1),
                scale: c.scale,
                start: c.start,
                end: c.end,
                encoding: if c.half_byte_range {
                    sys::SHARPLIGHT_CONTROL_ENCODING_HALF_BYTE_RANGE
                } else {
                    sys::SHARPLIGHT_CONTROL_ENCODING_SIGNED
                },
                image: opt_ptr(image),
            })
            .collect();
        let buffers = Buffers::default();
        let output = buffers.raw();
        let mut sink = ProgressSink::new(on_progress);
        let (callback, user_data) = sink.raw();
        let raw = sys::sharplight_image_generation_options {
            struct_size: std::mem::size_of::<sys::sharplight_image_generation_options>() as u32,
            flags: flag(options.seed.is_some(), sys::SHARPLIGHT_GENERATE_SEED)
                | flag(options.tiny_autoencoder, sys::SHARPLIGHT_GENERATE_TINY_AUTOENCODER),
            negative_prompt: arena.opt(options.negative_prompt.as_deref())?,
            sampler: arena.opt(options.sampler.as_deref())?,
            image: opt_ptr(&image),
            mask: opt_ptr(&mask),
            reference_images: images_ptr(&references),
            reference_image_count: references.len(),
            controls: if controls.is_empty() { ptr::null() } else { controls.as_ptr() },
            control_count: controls.len(),
            cancellation: cancel_ptr(&options.cancellation),
            on_progress: callback,
            user_data,
            seed: options.seed.unwrap_or(0),
            width: options.width,
            height: options.height,
            steps: options.steps,
            count: options.count,
            preview_interval: options.preview_interval,
            guidance_scale: options.guidance_scale,
            image_guidance_scale: options.image_guidance_scale,
            strength: options.strength,
            aesthetic_score: options.aesthetic_score,
            negative_aesthetic_score: options.negative_aesthetic_score,
            refiner_start: options.refiner_start,
            reserved: 0,
            output: &output,
        };
        let mut result = ptr::null_mut();
        let status = check(lib, |e| unsafe { lib.sharplight_model_generate_image(self.ptr(), text, &raw, &mut result, e) });
        sink.panics.resume();
        status?;
        let r = Owned::new(lib, result)?;
        let p = r.ptr as *const sys::sharplight_image_generation_result;
        type T = sys::sharplight_image_generation_result;
        // SAFETY: the strided images of the result.
        unsafe {
            Ok(GeneratedImages {
                images: read_images(field!(p, T, images, ptr::null()), field!(p, T, image_size), field!(p, T, image_count), &buffers),
                seed: field!(p, T, seed),
                total_ms: field!(p, T, total_ms),
            })
        }
    }

    /// The defaults and capabilities of a video generation model (task "video-generation").
    pub fn video_generation_info(&self) -> Result<VideoGenerationInfo> {
        let lib = self.lib();
        let mut info = ptr::null_mut();
        check(lib, |e| unsafe { lib.sharplight_model_get_video_generation_info(self.ptr(), &mut info, e) })?;
        let r = Owned::new(lib, info)?;
        let p = r.ptr as *const sys::sharplight_video_generation_info;
        type T = sys::sharplight_video_generation_info;
        let flags = field!(p, T, flags);
        // SAFETY: the strings of the result.
        unsafe {
            Ok(VideoGenerationInfo {
                width: field!(p, T, width),
                height: field!(p, T, height),
                frames: field!(p, T, frames),
                steps: field!(p, T, steps),
                frames_per_second: field!(p, T, frames_per_second),
                guidance_scale: field!(p, T, guidance_scale),
                size_multiple: field!(p, T, size_multiple),
                frame_step: field!(p, T, frame_step),
                sampler: util::opt_string(field!(p, T, sampler, ptr::null())),
                negative_prompt: util::opt_string(field!(p, T, negative_prompt, ptr::null())),
                image: flags & sys::SHARPLIGHT_VIDEO_GENERATION_IMAGE != 0,
                requires_image: flags & sys::SHARPLIGHT_VIDEO_GENERATION_REQUIRES_IMAGE != 0,
                last_image: flags & sys::SHARPLIGHT_VIDEO_GENERATION_LAST_IMAGE != 0,
                dynamic_guidance: flags & sys::SHARPLIGHT_VIDEO_GENERATION_DYNAMIC_GUIDANCE != 0,
            })
        }
    }

    /// Generates a video from `prompt` on a video generation model (task "video-generation": CogVideoX, Wan, LTX-Video, Mochi,
    /// HunyuanVideo, ...).
    pub fn generate_video(&self, prompt: &str, options: &VideoGenerationOptions) -> Result<Video> {
        self.generate_video_raw(prompt, options, None)
    }

    /// [`Model::generate_video`] with progress reports (conditioning, denoising, decoding; preview clips) on this thread.
    pub fn generate_video_with(
        &self,
        prompt: &str,
        options: &VideoGenerationOptions,
        mut on_progress: impl FnMut(&GenerationProgress),
    ) -> Result<Video> {
        self.generate_video_raw(prompt, options, Some(&mut on_progress))
    }

    fn generate_video_raw(
        &self,
        prompt: &str,
        options: &VideoGenerationOptions,
        on_progress: Option<&mut dyn FnMut(&GenerationProgress)>,
    ) -> Result<Video> {
        let lib = self.lib();
        let mut arena = Arena::default();
        let text = arena.str(prompt)?;
        let image = opt_image(&options.image)?;
        let last = opt_image(&options.last_image)?;
        let buffers = Buffers::default();
        let output = buffers.raw();
        let mut sink = ProgressSink::new(on_progress);
        let (callback, user_data) = sink.raw();
        let raw = sys::sharplight_video_generation_options {
            struct_size: std::mem::size_of::<sys::sharplight_video_generation_options>() as u32,
            flags: flag(options.seed.is_some(), sys::SHARPLIGHT_GENERATE_SEED)
                | tri(options.dynamic_guidance, sys::SHARPLIGHT_VIDEO_DYNAMIC_GUIDANCE, sys::SHARPLIGHT_VIDEO_NO_DYNAMIC_GUIDANCE)
                | tri(options.tiled_decode, sys::SHARPLIGHT_VIDEO_TILED_DECODE, sys::SHARPLIGHT_VIDEO_NO_TILED_DECODE),
            negative_prompt: arena.opt(options.negative_prompt.as_deref())?,
            sampler: arena.opt(options.sampler.as_deref())?,
            image: opt_ptr(&image),
            last_image: opt_ptr(&last),
            cancellation: cancel_ptr(&options.cancellation),
            on_progress: callback,
            user_data,
            seed: options.seed.unwrap_or(0),
            frames_per_second: options.frames_per_second,
            width: options.width,
            height: options.height,
            frames: options.frames,
            steps: options.steps,
            preview_interval: options.preview_interval,
            guidance_scale: options.guidance_scale,
            guidance_scale_2: options.guidance_scale_2,
            reserved: 0,
            output: &output,
        };
        let mut result = ptr::null_mut();
        let status = check(lib, |e| unsafe { lib.sharplight_model_generate_video(self.ptr(), text, &raw, &mut result, e) });
        sink.panics.resume();
        status?;
        read_video(Owned::new(lib, result)?, &buffers)
    }

    /// The defaults of a video enhancement model (task "video-enhancement").
    pub fn video_enhancement_info(&self) -> Result<VideoEnhancementInfo> {
        let lib = self.lib();
        let mut info = ptr::null_mut();
        check(lib, |e| unsafe { lib.sharplight_model_get_video_enhancement_info(self.ptr(), &mut info, e) })?;
        let r = Owned::new(lib, info)?;
        let p = r.ptr as *const sys::sharplight_video_enhancement_info;
        type T = sys::sharplight_video_enhancement_info;
        Ok(VideoEnhancementInfo {
            color_correction: ColorCorrection::from_raw(field!(p, T, color_correction)),
            scale: field!(p, T, scale),
            frames_per_batch: field!(p, T, frames_per_batch),
            size_multiple: field!(p, T, size_multiple),
            frame_multiple: field!(p, T, frame_multiple),
        })
    }

    /// Restores and upscales frames (a video, or one image; all of one size) on a video enhancement model (task "video-enhancement":
    /// SeedVR2, ...).
    pub fn enhance_video(&self, frames: &[Image], options: &VideoEnhancementOptions) -> Result<Video> {
        self.enhance_video_raw(frames, options, None)
    }

    /// [`Model::enhance_video`] with progress reports (encoding, restoring, decoding) on this thread.
    pub fn enhance_video_with(
        &self,
        frames: &[Image],
        options: &VideoEnhancementOptions,
        mut on_progress: impl FnMut(&GenerationProgress),
    ) -> Result<Video> {
        self.enhance_video_raw(frames, options, Some(&mut on_progress))
    }

    fn enhance_video_raw(
        &self,
        frames: &[Image],
        options: &VideoEnhancementOptions,
        on_progress: Option<&mut dyn FnMut(&GenerationProgress)>,
    ) -> Result<Video> {
        let lib = self.lib();
        let raws = raw_images(frames)?;
        let buffers = Buffers::default();
        let output = buffers.raw();
        let mut sink = ProgressSink::new(on_progress);
        let (callback, user_data) = sink.raw();
        let raw = sys::sharplight_video_enhancement_options {
            struct_size: std::mem::size_of::<sys::sharplight_video_enhancement_options>() as u32,
            flags: flag(options.seed.is_some(), sys::SHARPLIGHT_GENERATE_SEED),
            cancellation: cancel_ptr(&options.cancellation),
            on_progress: callback,
            user_data,
            seed: options.seed.unwrap_or(0),
            frames_per_second: options.frames_per_second,
            width: options.width,
            height: options.height,
            scale: options.scale,
            frames_per_batch: options.frames_per_batch,
            color_correction: options.color_correction.raw(),
            reserved: 0,
            output: &output,
        };
        let mut result = ptr::null_mut();
        let status =
            check(lib, |e| unsafe { lib.sharplight_model_enhance_video(self.ptr(), images_ptr(&raws), raws.len(), &raw, &mut result, e) });
        sink.panics.resume();
        status?;
        read_video(Owned::new(lib, result)?, &buffers)
    }

    /// The defaults and capabilities of a 3D generation model (task "3d-generation").
    pub fn mesh_generation_info(&self) -> Result<MeshGenerationInfo> {
        let lib = self.lib();
        let mut info = ptr::null_mut();
        check(lib, |e| unsafe { lib.sharplight_model_get_mesh_generation_info(self.ptr(), &mut info, e) })?;
        let r = Owned::new(lib, info)?;
        let p = r.ptr as *const sys::sharplight_mesh_generation_info;
        type T = sys::sharplight_mesh_generation_info;
        let flags = field!(p, T, flags);
        Ok(MeshGenerationInfo {
            max_images: field!(p, T, max_images),
            steps: field!(p, T, steps),
            guidance_scale: field!(p, T, guidance_scale),
            resolution: field!(p, T, resolution),
            point_cloud: flags & sys::SHARPLIGHT_MESH_GENERATION_POINT_CLOUD != 0,
            takes_images: flags & sys::SHARPLIGHT_MESH_GENERATION_IMAGE != 0,
            takes_prompt: flags & sys::SHARPLIGHT_MESH_GENERATION_PROMPT != 0,
            colors: flags & sys::SHARPLIGHT_MESH_GENERATION_COLORS != 0,
            diffusion: flags & sys::SHARPLIGHT_MESH_GENERATION_DIFFUSION != 0,
        })
    }

    /// Generates a 3D object from views (photos; none for text-to-3D models) on a 3D generation model (task "3d-generation": TripoSR,
    /// Hunyuan3D, ...).
    pub fn generate_mesh(&self, views: &[MeshView], options: &MeshGenerationOptions) -> Result<Mesh> {
        self.generate_mesh_raw(views, options, None)
    }

    /// [`Model::generate_mesh`] with progress reports ([`GenerationPhase::Working`], fraction only) on this thread.
    pub fn generate_mesh_with(
        &self,
        views: &[MeshView],
        options: &MeshGenerationOptions,
        mut on_progress: impl FnMut(&GenerationProgress),
    ) -> Result<Mesh> {
        self.generate_mesh_raw(views, options, Some(&mut on_progress))
    }

    fn generate_mesh_raw(
        &self,
        views: &[MeshView],
        options: &MeshGenerationOptions,
        on_progress: Option<&mut dyn FnMut(&GenerationProgress)>,
    ) -> Result<Mesh> {
        let lib = self.lib();
        let mut arena = Arena::default();
        let images = views.iter().map(|v| v.image.raw()).collect::<Result<Vec<_>>>()?;
        let masks = views.iter().map(|v| opt_image(&v.foreground)).collect::<Result<Vec<_>>>()?;
        let raw_views: Vec<sys::sharplight_mesh_view> = views
            .iter()
            .zip(images.iter().zip(&masks))
            .map(|(v, (image, mask))| sys::sharplight_mesh_view {
                struct_size: std::mem::size_of::<sys::sharplight_mesh_view>() as u32,
                side: v.side.raw(),
                image,
                foreground: opt_ptr(mask),
            })
            .collect();
        let buffers = Buffers::default();
        let output = buffers.raw();
        let mut sink = ProgressSink::new(on_progress);
        let (callback, user_data) = sink.raw();
        let raw = sys::sharplight_mesh_generation_options {
            struct_size: std::mem::size_of::<sys::sharplight_mesh_generation_options>() as u32,
            flags: flag(options.seed.is_some(), sys::SHARPLIGHT_GENERATE_SEED)
                | tri(options.remove_background, sys::SHARPLIGHT_MESH_REMOVE_BACKGROUND, sys::SHARPLIGHT_MESH_KEEP_BACKGROUND)
                | flag(options.glb, sys::SHARPLIGHT_MESH_GLB),
            prompt: arena.opt(options.prompt.as_deref())?,
            cancellation: cancel_ptr(&options.cancellation),
            on_progress: callback,
            user_data,
            seed: options.seed.unwrap_or(0),
            resolution: options.resolution,
            steps: options.steps,
            guidance_scale: options.guidance_scale,
            foreground_ratio: options.foreground_ratio,
            output: &output,
        };
        let list = if raw_views.is_empty() { ptr::null() } else { raw_views.as_ptr() };
        let mut result = ptr::null_mut();
        let status = check(lib, |e| unsafe { lib.sharplight_model_generate_mesh(self.ptr(), list, raw_views.len(), &raw, &mut result, e) });
        sink.panics.resume();
        status?;
        let r = Owned::new(lib, result)?;
        let p = r.ptr as *const sys::sharplight_mesh_result;
        type T = sys::sharplight_mesh_result;
        let vertices = field!(p, T, vertex_count);
        let triangles = field!(p, T, triangle_count);
        // SAFETY: the arrays of the result with their sizes.
        unsafe {
            Ok(Mesh {
                positions: buffers.take(field!(p, T, positions, ptr::null()), vertices * 3),
                normals: buffers.take(field!(p, T, normals, ptr::null()), vertices * 3),
                colors: buffers.take(field!(p, T, colors, ptr::null()), vertices * 3),
                indices: buffers.take(field!(p, T, indices, ptr::null()), triangles * 3),
                glb: buffers.take(field!(p, T, glb, ptr::null()), field!(p, T, glb_size)),
                point_cloud: field!(p, T, flags) & sys::SHARPLIGHT_MESH_GENERATION_POINT_CLOUD != 0,
                seed: field!(p, T, seed),
                total_ms: field!(p, T, total_ms),
            })
        }
    }
}

fn read_video(r: Owned<sys::sharplight_video_result>, buffers: &Buffers) -> Result<Video> {
    let p = r.ptr as *const sys::sharplight_video_result;
    type T = sys::sharplight_video_result;
    let samples = field!(p, T, audio_samples, ptr::null());
    let channels = field!(p, T, audio_channels);
    // SAFETY: the strided frames and the sound track of the result.
    unsafe {
        Ok(Video {
            frames: read_images(field!(p, T, frames, ptr::null()), field!(p, T, frame_size), field!(p, T, frame_count), buffers),
            frames_per_second: field!(p, T, frames_per_second),
            seed: field!(p, T, seed),
            audio: if samples.is_null() {
                None
            } else {
                Some(Audio {
                    samples: buffers.take(samples, field!(p, T, audio_frames) * channels as usize),
                    sample_rate: field!(p, T, audio_sample_rate),
                    channels,
                })
            },
            total_ms: field!(p, T, total_ms),
        })
    }
}
