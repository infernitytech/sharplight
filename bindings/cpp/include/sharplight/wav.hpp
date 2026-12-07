// Sharplight C++ bindings: WAV files. PCM 8 / 16 / 24 / 32-bit and 32 / 64-bit float in, 16-bit PCM or 32-bit float out. C++ only (no
// C API call).
#pragma once

#include "chat.hpp"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <fstream>
#include <string>
#include <vector>

namespace sharplight {

namespace detail {

inline uint16_t u16le(const uint8_t *p) {
    return static_cast<uint16_t>(p[0] | (p[1] << 8));
}

inline uint32_t u32le(const uint8_t *p) {
    return static_cast<uint32_t>(p[0]) | (static_cast<uint32_t>(p[1]) << 8) | (static_cast<uint32_t>(p[2]) << 16) |
           (static_cast<uint32_t>(p[3]) << 24);
}

inline void put16(std::vector<uint8_t> &out, uint16_t v) {
    out.push_back(static_cast<uint8_t>(v));
    out.push_back(static_cast<uint8_t>(v >> 8));
}

inline void put32(std::vector<uint8_t> &out, uint32_t v) {
    for (int i = 0; i < 4; ++i) {
        out.push_back(static_cast<uint8_t>(v >> (8 * i)));
    }
}

inline Error wav_error(const std::string &message) {
    return Error(Status::invalid_argument, "WAV: " + message);
}

} // namespace detail

/// Parses the bytes of a WAV file into interleaved float samples (-1..1). Throws Error (Status::invalid_argument) for other files.
inline Audio parse_wav(const uint8_t *bytes, size_t size) {
    if (size < 12 || std::memcmp(bytes, "RIFF", 4) != 0 || std::memcmp(bytes + 8, "WAVE", 4) != 0) {
        throw detail::wav_error("not a RIFF / WAVE file");
    }
    bool have_format = false;
    uint16_t tag = 0;
    uint16_t bits = 0;
    Audio audio;
    size_t pos = 12;
    while (pos + 8 <= size) {
        const uint8_t *id = bytes + pos;
        size_t chunk = detail::u32le(bytes + pos + 4);
        size_t body = pos + 8;
        size_t end = std::min(size, body + chunk);
        if (std::memcmp(id, "fmt ", 4) == 0) {
            if (chunk < 16 || body + 16 > size) {
                throw detail::wav_error("short fmt chunk");
            }
            tag = detail::u16le(bytes + body);
            if (tag == 0xFFFE && chunk >= 40 && body + 26 <= size) {
                tag = detail::u16le(bytes + body + 24); // WAVE_FORMAT_EXTENSIBLE: the sub-format GUID starts with the tag
            }
            audio.channels = detail::u16le(bytes + body + 2);
            audio.sample_rate = detail::u32le(bytes + body + 4);
            bits = detail::u16le(bytes + body + 14);
            have_format = true;
        } else if (std::memcmp(id, "data", 4) == 0) {
            if (!have_format) {
                throw detail::wav_error("data before fmt");
            }
            if (audio.channels == 0) {
                throw detail::wav_error("no channels");
            }
            const uint8_t *d = bytes + body;
            size_t n = end - body;
            std::vector<float> &s = audio.samples;
            if (tag == 1 && bits == 8) {
                for (size_t i = 0; i < n; ++i) {
                    s.push_back((static_cast<float>(d[i]) - 128.0f) / 128.0f);
                }
            } else if (tag == 1 && bits == 16) {
                for (size_t i = 0; i + 2 <= n; i += 2) {
                    s.push_back(static_cast<float>(static_cast<int16_t>(detail::u16le(d + i))) / 32768.0f);
                }
            } else if (tag == 1 && bits == 24) {
                for (size_t i = 0; i + 3 <= n; i += 3) {
                    int32_t v = static_cast<int32_t>(static_cast<uint32_t>(d[i]) << 8 | static_cast<uint32_t>(d[i + 1]) << 16 |
                                                     static_cast<uint32_t>(d[i + 2]) << 24) >>
                                8;
                    s.push_back(static_cast<float>(v) / 8388608.0f);
                }
            } else if (tag == 1 && bits == 32) {
                for (size_t i = 0; i + 4 <= n; i += 4) {
                    s.push_back(static_cast<float>(static_cast<int32_t>(detail::u32le(d + i))) / 2147483648.0f);
                }
            } else if (tag == 3 && bits == 32) {
                for (size_t i = 0; i + 4 <= n; i += 4) {
                    uint32_t raw = detail::u32le(d + i);
                    float v;
                    std::memcpy(&v, &raw, 4);
                    s.push_back(v);
                }
            } else if (tag == 3 && bits == 64) {
                for (size_t i = 0; i + 8 <= n; i += 8) {
                    uint64_t raw = static_cast<uint64_t>(detail::u32le(d + i)) | static_cast<uint64_t>(detail::u32le(d + i + 4)) << 32;
                    double v;
                    std::memcpy(&v, &raw, 8);
                    s.push_back(static_cast<float>(v));
                }
            } else {
                throw detail::wav_error("unsupported format " + std::to_string(tag) + " with " + std::to_string(bits) + " bits");
            }
            return audio;
        }
        pos = body + chunk + (chunk & 1);
    }
    throw detail::wav_error("no data chunk");
}

/// Parses the bytes of a WAV file.
inline Audio parse_wav(const std::vector<uint8_t> &bytes) {
    return parse_wav(bytes.data(), bytes.size());
}

/// Reads a WAV file.
inline Audio read_wav(const std::string &path) {
    return parse_wav(read_file(path));
}

/// The bytes of a WAV file of `audio`: 16-bit PCM, or 32-bit float with `float_samples`.
inline std::vector<uint8_t> encode_wav(const Audio &audio, bool float_samples = false) {
    uint16_t channels = static_cast<uint16_t>(std::max<uint32_t>(audio.channels, 1));
    uint16_t bytes_per_sample = float_samples ? 4 : 2;
    uint32_t data_size = static_cast<uint32_t>(audio.samples.size() * bytes_per_sample);
    std::vector<uint8_t> out;
    out.reserve(44 + data_size);
    out.insert(out.end(), {'R', 'I', 'F', 'F'});
    detail::put32(out, 36 + data_size);
    out.insert(out.end(), {'W', 'A', 'V', 'E', 'f', 'm', 't', ' '});
    detail::put32(out, 16);
    detail::put16(out, float_samples ? 3 : 1);
    detail::put16(out, channels);
    detail::put32(out, audio.sample_rate);
    detail::put32(out, audio.sample_rate * channels * bytes_per_sample);
    detail::put16(out, static_cast<uint16_t>(channels * bytes_per_sample));
    detail::put16(out, static_cast<uint16_t>(bytes_per_sample * 8));
    out.insert(out.end(), {'d', 'a', 't', 'a'});
    detail::put32(out, data_size);
    for (float sample : audio.samples) {
        if (float_samples) {
            uint32_t raw;
            std::memcpy(&raw, &sample, 4);
            detail::put32(out, raw);
        } else {
            float clamped = std::min(1.0f, std::max(-1.0f, sample));
            detail::put16(out, static_cast<uint16_t>(static_cast<int16_t>(std::lround(clamped * 32767.0f))));
        }
    }
    return out;
}

/// Writes `audio` as a WAV file: 16-bit PCM, or 32-bit float with `float_samples`.
inline void write_wav(const std::string &path, const Audio &audio, bool float_samples = false) {
    std::vector<uint8_t> bytes = encode_wav(audio, float_samples);
    std::ofstream out(path, std::ios::binary);
    out.write(reinterpret_cast<const char *>(bytes.data()), static_cast<std::streamsize>(bytes.size()));
    if (!out) {
        throw Error(Status::file, "cannot write " + path);
    }
}

} // namespace sharplight
