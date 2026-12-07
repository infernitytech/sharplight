// A chat on the command line: chat <model.gguf> [device] — streams the answer to each line typed.
#include <sharplight/sharplight.hpp>

#include <iostream>
#include <string>

int main(int argc, char **argv) {
    if (argc < 2) {
        std::cerr << "usage: chat <model.gguf> [device]\n";
        return 2;
    }
    try {
        sharplight::Engine engine;
        sharplight::ModelOptions options(argv[1]);
        if (argc > 2) {
            options.device = argv[2];
        }
        sharplight::LoadOptions load;
        load.on_progress = [](const sharplight::Progress &p) {
            if (p.phase == sharplight::Phase::ready) {
                std::cerr << "loaded\n";
            }
        };
        sharplight::Model model = engine.load_model(options, load);
        std::cerr << "Sharplight " << sharplight::version() << " on " << model.info().device_id.value_or("?") << "\n";

        sharplight::ChatRequest request({sharplight::ChatMessage::system("You are a helpful assistant.")});
        request.max_tokens = 512;
        request.temperature = 0.7f;
        std::string line;
        while (std::cout << "> " << std::flush, std::getline(std::cin, line)) {
            if (line.empty()) {
                continue;
            }
            request.messages.push_back(sharplight::ChatMessage::user(line));
            sharplight::ChatResult result = model.chat(request, [](std::string_view piece) { std::cout << piece << std::flush; });
            std::cout << "\n(" << result.generated_tokens << " tokens, " << static_cast<int>(result.total_ms) << " ms)\n";
            request.messages.push_back(sharplight::ChatMessage::assistant(result.text));
        }
        return 0;
    } catch (const sharplight::Error &e) {
        std::cerr << "error (" << sharplight::status_name(e.status()) << "): " << e.what() << "\n";
        return 1;
    }
}
