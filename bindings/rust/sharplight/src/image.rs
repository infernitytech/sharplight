//! Images (`sharplight_image`, docs/c-api.md "Images"): video chat parts, span scoring and decisions take them.
use std::ptr;

use sharplight_sys as sys;

use crate::error::{Error, Result, Status};

/// The layout of an [`Image`]'s pixels: 8 bits per channel, interleaved.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Hash)]
pub enum PixelFormat {
    /// R, G, B.
    #[default]
    Rgb8,
    /// R, G, B, A (alpha is ignored on input).
    Rgba8,
    /// B, G, R, A (Windows / Core Graphics bitmaps; alpha is ignored on input).
    Bgra8,
    /// One gray byte (an input becomes R = G = B).
    Gray8,
}

impl PixelFormat {
    /// Bytes per pixel.
    pub fn bytes_per_pixel(self) -> usize {
        match self {
            PixelFormat::Rgb8 => 3,
            PixelFormat::Rgba8 | PixelFormat::Bgra8 => 4,
            PixelFormat::Gray8 => 1,
        }
    }

    pub(crate) fn raw(self) -> i32 {
        (match self {
            PixelFormat::Rgb8 => sys::SHARPLIGHT_PIXEL_RGB8,
            PixelFormat::Rgba8 => sys::SHARPLIGHT_PIXEL_RGBA8,
            PixelFormat::Bgra8 => sys::SHARPLIGHT_PIXEL_BGRA8,
            PixelFormat::Gray8 => sys::SHARPLIGHT_PIXEL_GRAY8,
        }) as i32
    }
}

/// A decoded image, top row first: `height` rows of `stride` bytes. The library copies the pixels during a call; it decodes no image
/// files here (an encoded picture in a chat message is [`crate::Part::Image`]).
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct Image {
    pub width: u32,
    pub height: u32,
    pub format: PixelFormat,
    /// Bytes from one row to the next; 0 = `width * bytes per pixel` (tightly packed).
    pub stride: usize,
    pub pixels: Vec<u8>,
}

impl Image {
    /// A tightly packed image.
    pub fn new(width: u32, height: u32, format: PixelFormat, pixels: impl Into<Vec<u8>>) -> Image {
        Image { width, height, format, stride: 0, pixels: pixels.into() }
    }

    /// A tightly packed RGB image (3 bytes per pixel).
    pub fn rgb(width: u32, height: u32, pixels: impl Into<Vec<u8>>) -> Image {
        Image::new(width, height, PixelFormat::Rgb8, pixels)
    }

    /// An image of one color.
    pub fn filled(width: u32, height: u32, format: PixelFormat, pixel: &[u8]) -> Image {
        assert_eq!(pixel.len(), format.bytes_per_pixel(), "one pixel of the format");
        Image::new(width, height, format, pixel.repeat(width as usize * height as usize))
    }

    /// Bytes from one row to the next.
    pub fn row_bytes(&self) -> usize {
        if self.stride == 0 {
            self.width as usize * self.format.bytes_per_pixel()
        } else {
            self.stride
        }
    }

    /// The C form, pointing into `self.pixels` (checked: a size and enough bytes).
    pub(crate) fn raw(&self) -> Result<sys::sharplight_image> {
        let row = self.width as usize * self.format.bytes_per_pixel();
        let stride = self.row_bytes();
        if self.width == 0 || self.height == 0 || self.width > i32::MAX as u32 || self.height > i32::MAX as u32 {
            return Err(Error::new(Status::InvalidArgument, format!("an image of {}x{} pixels", self.width, self.height)));
        }
        if stride < row || stride > i32::MAX as usize {
            return Err(Error::new(Status::InvalidArgument, format!("an image row of {row} bytes with a stride of {stride}")));
        }
        let needed = stride * (self.height as usize - 1) + row;
        if self.pixels.len() < needed {
            return Err(Error::new(
                Status::InvalidArgument,
                format!("a {}x{} {:?} image needs {needed} bytes, got {}", self.width, self.height, self.format, self.pixels.len()),
            ));
        }
        Ok(sys::sharplight_image {
            struct_size: std::mem::size_of::<sys::sharplight_image>() as u32,
            width: self.width as i32,
            height: self.height as i32,
            stride: stride as i32,
            format: self.format.raw(),
            reserved: 0,
            pixels: self.pixels.as_ptr(),
        })
    }
}

/// The C forms of `images` (an empty list: NULL pointer).
pub(crate) fn raw_images(images: &[Image]) -> Result<Vec<sys::sharplight_image>> {
    images.iter().map(Image::raw).collect()
}

/// A pointer to the first of `images`, NULL when there are none.
pub(crate) fn images_ptr(images: &[sys::sharplight_image]) -> *const sys::sharplight_image {
    if images.is_empty() {
        ptr::null()
    } else {
        images.as_ptr()
    }
}
