// Sharplight C++ bindings: images (sharplight_image; docs/c-api.md, "Images").
#pragma once

#include "output.hpp"

#include <cstdint>
#include <string>
#include <vector>

namespace sharplight {

/// Pixel formats: 8 bits per channel, interleaved (SHARPLIGHT_PIXEL_*).
enum class PixelFormat : int32_t {
    /// R, G, B.
    rgb8 = SHARPLIGHT_PIXEL_RGB8,
    /// R, G, B, A (alpha is ignored on input).
    rgba8 = SHARPLIGHT_PIXEL_RGBA8,
    /// B, G, R, A (Windows / Core Graphics bitmaps; alpha is ignored on input).
    bgra8 = SHARPLIGHT_PIXEL_BGRA8,
    /// One byte per pixel (masks, class maps; a gray input becomes R = G = B).
    gray8 = SHARPLIGHT_PIXEL_GRAY8,
};

/// Bytes per pixel of a format.
inline uint32_t bytes_per_pixel(PixelFormat format) noexcept {
    switch (format) {
    case PixelFormat::rgba8:
    case PixelFormat::bgra8:
        return 4;
    case PixelFormat::gray8:
        return 1;
    case PixelFormat::rgb8:
        break;
    }
    return 3;
}

/// An image, top row first, rows packed (width * bytes_per_pixel bytes each). Arguments are copied by the library during the call; results
/// are copies.
struct Image {
    uint32_t width = 0;
    uint32_t height = 0;
    PixelFormat format = PixelFormat::rgb8;
    /// height * row_bytes() bytes.
    std::vector<uint8_t> pixels;

    Image() = default;
    Image(uint32_t width_, uint32_t height_, PixelFormat format_, std::vector<uint8_t> pixels_)
        : width(width_), height(height_), format(format_), pixels(std::move(pixels_)) {}

    /// An RGB image.
    static Image rgb(uint32_t width, uint32_t height, std::vector<uint8_t> pixels) {
        return Image(width, height, PixelFormat::rgb8, std::move(pixels));
    }

    /// An image of one colour; `pixel` has bytes_per_pixel(format) bytes.
    static Image filled(uint32_t width, uint32_t height, PixelFormat format, const std::vector<uint8_t> &pixel) {
        if (pixel.size() != bytes_per_pixel(format)) {
            throw Error(Status::invalid_argument, "the pixel does not match the format");
        }
        std::vector<uint8_t> pixels;
        pixels.reserve(static_cast<size_t>(width) * height * pixel.size());
        for (size_t i = 0; i < static_cast<size_t>(width) * height; ++i) {
            pixels.insert(pixels.end(), pixel.begin(), pixel.end());
        }
        return Image(width, height, format, std::move(pixels));
    }

    /// Copies an image of `stride` bytes per row (0 = packed) from foreign memory, e.g. a decoder's or a bitmap's.
    static Image copy_of(const uint8_t *pixels, uint32_t width, uint32_t height, PixelFormat format, size_t stride = 0) {
        size_t row = static_cast<size_t>(width) * bytes_per_pixel(format);
        if (stride == 0) {
            stride = row;
        }
        if (stride < row) {
            throw Error(Status::invalid_argument, "the image stride is less than a row");
        }
        Image out(width, height, format, {});
        out.pixels.resize(row * height);
        for (uint32_t y = 0; y < height; ++y) {
            std::memcpy(out.pixels.data() + y * row, pixels + y * stride, row);
        }
        return out;
    }

    /// Bytes per row.
    size_t row_bytes() const noexcept { return static_cast<size_t>(width) * bytes_per_pixel(format); }

    bool empty() const noexcept { return width == 0 || height == 0; }

    /// The bytes of pixel (x, y), borrowed; nullptr outside the image.
    const uint8_t *pixel(uint32_t x, uint32_t y) const noexcept {
        if (x >= width || y >= height || pixels.size() < (static_cast<size_t>(y) + 1) * row_bytes()) {
            return nullptr;
        }
        return pixels.data() + y * row_bytes() + static_cast<size_t>(x) * bytes_per_pixel(format);
    }
};

namespace detail {

/// The C form of an image argument; points into `image`. Too few pixels is an invalid argument (the library would read past them).
inline sharplight_image image_arg(const Image &image, const char *what = "image") {
    if (image.pixels.size() < image.row_bytes() * image.height) {
        throw Error(Status::invalid_argument, std::string("the ") + what + " has fewer pixels than width x height");
    }
    sharplight_image raw = SHARPLIGHT_IMAGE_INIT;
    raw.width = static_cast<int32_t>(image.width);
    raw.height = static_cast<int32_t>(image.height);
    raw.stride = static_cast<int32_t>(image.row_bytes());
    raw.format = static_cast<int32_t>(image.format);
    raw.pixels = data_or_null(image.pixels);
    return raw;
}

/// The C forms of image arguments; they point into `images`.
inline std::vector<sharplight_image> image_args(const std::vector<Image> &images, const char *what = "image") {
    std::vector<sharplight_image> out;
    out.reserve(images.size());
    for (const Image &image : images) {
        out.push_back(image_arg(image, what));
    }
    return out;
}

/// A result image as a copy with packed rows; its pixels are taken from `buffers` when the library placed them there.
inline Image image_result(const sharplight_image *raw, Buffers *buffers = nullptr) {
    Image out;
    if (raw == nullptr || raw->width <= 0 || raw->height <= 0) {
        return out;
    }
    out.width = static_cast<uint32_t>(raw->width);
    out.height = static_cast<uint32_t>(raw->height);
    out.format = static_cast<PixelFormat>(raw->format);
    size_t row = out.row_bytes();
    size_t stride = raw->stride > 0 ? static_cast<size_t>(raw->stride) : row;
    if (raw->pixels == nullptr) {
        return out;
    }
    if (stride == row) {
        out.pixels = buffers != nullptr ? buffers->take(raw->pixels, row * out.height) : copy(raw->pixels, row * out.height);
        return out;
    }
    out.pixels.resize(row * out.height);
    for (uint32_t y = 0; y < out.height; ++y) {
        std::memcpy(out.pixels.data() + y * row, raw->pixels + y * stride, row);
    }
    return out;
}

} // namespace detail

} // namespace sharplight
