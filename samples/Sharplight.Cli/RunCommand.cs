using System.CommandLine;
using Sharplight.Samples.Hub;
using Sharplight.Samples;

namespace Sharplight.Cli;

/// <summary><c>run &lt;model&gt;</c>: an interactive chat with one model, pulling it first when it is not stored.</summary>
internal sealed class RunCommand(StoreOptionSet store, SampleRuntime sampleRuntime)
{
    private const float DefaultTemperature = 0.7f;
    private const int DefaultMaxTokens = 2048;

    private readonly Argument<string> _model = new("model")
    {
        Description = "A stored model (owner/name[:tag] or its short name), a Hugging Face repository to pull, or a .slm/.gguf file or checkpoint directory.",
    };

    private readonly RuntimeOptionSet _runtime = new();
    private readonly PullOptionSet _pull = new(explicitPull: false);

    private readonly Option<float> _temperature = OptionFactory.Single("--temp", "Sampling temperature (0 = greedy).", DefaultTemperature, helpName: "t");

    private readonly Option<int> _maxTokens = OptionFactory.Integer("--max-tokens", "Maximum tokens per answer.", DefaultMaxTokens, helpName: "tokens");

    private readonly Option<string?> _system = new("--system") { HelpName = "text", Description = "System message that starts the conversation." };

    private readonly Option<string?> _prompt = new("--prompt", "-p") { HelpName = "text", Description = "Answer this prompt and exit instead of chatting." };

    private readonly Option<bool> _noThink = new("--no-think") { Description = "Ask reasoning models to answer without thinking first (where the chat template supports it)." };

    private readonly Option<string[]> _audio = new("--audio")
    {
        HelpName = "file",
        Description = "Recording (WAV) to attach to the first message; repeatable (models with chat audio input, such as MiniCPM-o 4.5). "
            + "In the chat, /audio FILE attaches one to the next message.",
        AllowMultipleArgumentsPerToken = false,
        DefaultValueFactory = _ => [],
    };

    private readonly Option<string[]> _video = new("--video")
    {
        HelpName = "file",
        Description = "Video file (MP4, WebM, ...) to attach to the first message; repeatable (models with video input, such as Qwen2.5-Omni, which "
            + "also hears its audio track). Frames are sampled at 2 per second. In the chat, /video FILE attaches one to the next message.",
        AllowMultipleArgumentsPerToken = false,
        DefaultValueFactory = _ => [],
    };

    private readonly Option<string?> _audioTower = new("--audio-tower")
    {
        HelpName = "file",
        Description = "Chat audio tower file (the 'audio' auxiliary: MiniCPM-o's audio GGUF) when it is not found beside the model.",
    };

    public Command Build()
    {
        var command = new Command("run", "Chats with a model in the terminal (/clear resets the conversation, /audio FILE and /video FILE attach a recording or a video to the next message, /bye or Ctrl+D quits). "
            + "Models that are not stored are pulled first. Lines piped to stdin are sent as successive messages.");
        command.Arguments.Add(_model);
        _runtime.AddTo(command);
        _pull.AddTo(command);
        command.Options.Add(_temperature);
        command.Options.Add(_maxTokens);
        command.Options.Add(_system);
        command.Options.Add(_prompt);
        command.Options.Add(_noThink);
        command.Options.Add(_audio);
        command.Options.Add(_video);
        command.Options.Add(_audioTower);
        command.SetAction(HubGuard.Guard(async (parseResult, cancellationToken) =>
        {
            var settings = Read(parseResult);
            using var hub = new HubContext(sampleRuntime, store.ReadRoot(parseResult));
            var path = await new ModelResolver(hub, settings.Pull).ResolveAsync(settings.Model, cancellationToken);
            await new ChatRepl(sampleRuntime, settings).RunAsync(path, cancellationToken);
            return ExitCodes.Success;
        }));
        return command;
    }

    private RunSettings Read(ParseResult parseResult)
    {
        var runtime = _runtime.Read(parseResult);
        var pull = _pull.Read(parseResult, log => PrecompileTargets.Create(sampleRuntime, true, runtime.UseCpu, runtime.ContextLength,
            runtime.BatchTokens, runtime.DisabledFeatures, log));
        return new RunSettings(
            parseResult.GetValue(_model)!,
            runtime,
            pull,
            parseResult.GetValue(_temperature),
            parseResult.GetValue(_maxTokens),
            parseResult.GetValue(_system),
            parseResult.GetValue(_prompt),
            !parseResult.GetValue(_noThink),
            parseResult.GetValue(_audio) ?? [],
            parseResult.GetValue(_video) ?? [],
            parseResult.GetValue(_audioTower));
    }
}
