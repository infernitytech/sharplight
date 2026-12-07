//! cargo run --example chat -- model.gguf [device] [question]
//!
//! Loads a chat model with progress, answers one question streamed and prints the timings. The library comes from SHARPLIGHT_LIBRARY
//! (a C API package's lib/ folder) or the system's search path.
use std::io::Write;

use sharplight::{ChatRequest, Engine, LoadOptions, Message, ModelOptions, Progress};

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let mut args = std::env::args().skip(1);
    let path = args.next().ok_or("usage: chat model.gguf [device] [question]")?;
    let device = args.next().unwrap_or_else(|| "auto".into());
    let question = args.next().unwrap_or_else(|| "What is the capital of France?".into());

    println!("Sharplight {}", sharplight::version()?);
    let engine = Engine::new()?;
    let model = engine.create_model(&ModelOptions::new(path).device(device).context_length(4096))?;
    let mut progress = |p: &Progress| eprint!("\r{:?} {}/{}            ", p.phase, p.completed, p.total);
    model.load_with(LoadOptions { progress: Some(&mut progress), cancellation: None })?;
    eprintln!("\rloaded on {}", model.info()?.device_id.unwrap_or_default());

    let request =
        ChatRequest::new([Message::system("You are a helpful assistant."), Message::user(question)]).max_tokens(256).temperature(0.7);
    let mut stream = model.stream(request)?;
    for piece in stream.by_ref() {
        print!("{}", piece?);
        std::io::stdout().flush()?;
    }
    let result = stream.result().expect("finished");
    println!(
        "\n[{} prompt + {} generated tokens, {:.0} ms prefill, {:.0} ms decode]",
        result.prompt_tokens, result.generated_tokens, result.prefill_ms, result.decode_ms
    );
    Ok(())
}
