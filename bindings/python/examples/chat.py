"""A streamed chat in the terminal: python chat.py model.gguf [device]"""

from __future__ import annotations

import sys

import sharplight


def main() -> None:
    if len(sys.argv) < 2:
        sys.exit("usage: python chat.py model.gguf [auto|cpu|gpu|vulkan|cuda|metal]")
    device = sys.argv[2] if len(sys.argv) > 2 else "auto"
    with sharplight.Engine() as engine:
        model = engine.load_model(
            sys.argv[1],
            device=device,
            progress=lambda p: print(f"\r{p.phase.name.lower():>12} {p.completed}/{p.total}", end="", file=sys.stderr),
        )
        print(f"\rloaded on {model.info.device_id}" + " " * 20, file=sys.stderr)
        messages: list[dict[str, str]] = [{"role": "system", "content": "You are a helpful assistant."}]
        while True:
            try:
                question = input("> ")
            except EOFError:
                break
            messages.append({"role": "user", "content": question})
            stream = model.stream(messages, max_tokens=512, temperature=0.7)
            try:
                for piece in stream:
                    print(piece, end="", flush=True)
            except KeyboardInterrupt:
                stream.close()
            print()
            if stream.result is not None:
                messages.append({"role": "assistant", "content": stream.result.text})
                print(f"[{stream.result.generated_tokens} tokens, {stream.result.decode_ms:.0f} ms]", file=sys.stderr)


if __name__ == "__main__":
    main()
