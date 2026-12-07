// Sharplight C++ bindings (docs/cpp.md): a header-only C++17 API over the C API of the Sharplight.Native library (sharplight.h).
//
//   sharplight::Engine engine;
//   sharplight::Model model = engine.load_model(sharplight::ModelOptions("model.gguf"));
//   std::cout << model.chat(sharplight::ChatRequest::user("Hello")).text;
//
// Link against Sharplight.Native (CMake: target sharplight::cpp from bindings/cpp). Every failure throws sharplight::Error.
#pragma once

#include "error.hpp"
#include "engine.hpp"
#include "output.hpp"
#include "image.hpp"
#include "chat.hpp"
#include "tasks.hpp"
#include "model.hpp"
#include "stream.hpp"
#include "wav.hpp"
