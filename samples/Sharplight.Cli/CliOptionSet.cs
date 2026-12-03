using System.CommandLine;
using System.CommandLine.Parsing;
using System.Globalization;
using Sharplight.Samples;
using Sharplight.Samples.Hub;
using Sharplight.Vision;

namespace Sharplight.Cli;

/// <summary>Declares the command line of the <c>sharplight</c> tool and binds parsed values to <see cref="CliSettings"/>.</summary>
internal sealed class CliOptionSet(SampleRuntime sampleRuntime)
{
    private const int DefaultMaxNewTokens = 64;
    private const string DefaultPrompt = "The capital of France is";
    private const double BytesPerGiB = 1L << 30;

    private readonly RuntimeOptionSet _runtime = new();
    private readonly StoreOptionSet _store = new();
    private readonly PullOptionSet _pull = new(explicitPull: false);

    private readonly Argument<string?> _model = new("model")
    {
        Description = "Model to load: a .gguf file, a .slm package, a Hugging Face checkpoint directory, a stored model (see 'list') or a "
            + "Hugging Face repository owner/name[:tag], pulled when not stored. Omit it to only list devices.",
        Arity = ArgumentArity.ZeroOrOne,
    };

    private readonly Option<bool> _devices = new("--devices")
    {
        Description = "List the available devices and their features before doing anything else.",
    };

    private readonly Option<string[]> _split = OptionFactory.CommaSeparatedList(
        "--split",
        "Comma-separated layer shares, one per device slot, e.g. 0.5,0.5. The same GPU is opened once per entry, which exercises the multi-device pipeline path.",
        "weights");

    private readonly Option<int> _gpus = OptionFactory.Integer("--gpus",
        "Place the model over this many GPUs, starting at --device (equal layer shares; with --split, one share per GPU).", 1, minimum: 1, helpName: "count");

    private readonly Option<double?> _gpuMemory = new("--gpu-mem")
    {
        HelpName = "GiB",
        Description = "Memory cap per device slot in GiB: weights, state, activations and segment buffers (default: what the device reports as available; a GPU driver's context and kernel code come on top).",
    };

    private readonly Option<string?> _mmproj = new("--mmproj")
    {
        HelpName = "file",
        Description = "Vision projector file for GGUF models (Hugging Face checkpoints contain their vision tower).",
    };

    private readonly Option<string?> _draft = new("--draft")
    {
        HelpName = "file",
        Description = "Draft file for speculative decoding: an MTP draft file (mtp-*.gguf with only the NextN layers), an EAGLE-3 or DFlash drafter; use with --speculate-mtp.",
    };

    private readonly Option<string[]> _images = new("--image")
    {
        HelpName = "file",
        Description = "Image to describe; repeatable. The prompt is formatted with the model's chat template.",
        AllowMultipleArgumentsPerToken = false,
        DefaultValueFactory = _ => [],
    };

    private readonly Option<string[]> _audio = new("--audio")
    {
        HelpName = "file",
        Description = "Recording (WAV) to put in the user message after the prompt; repeatable. For models with chat audio input (MiniCPM-o 4.5, "
            + "whose audio GGUF is found in audio/ beside the text GGUF or given with --audio-tower); runs through the serving engine with the chat template.",
        AllowMultipleArgumentsPerToken = false,
        DefaultValueFactory = _ => [],
    };

    private readonly Option<string[]> _video = new("--video")
    {
        HelpName = "file",
        Description = "Video file (MP4, WebM, ...) to put in the user message before the prompt; repeatable. For models with video input (Qwen2.5-Omni, "
            + "which also hears the audio track, Qwen2.5-VL); frames are sampled at 2 per second; runs through the serving engine with the chat template.",
        AllowMultipleArgumentsPerToken = false,
        DefaultValueFactory = _ => [],
    };

    private readonly Option<string?> _audioTower = new("--audio-tower")
    {
        HelpName = "file",
        Description = "Chat audio tower file (the 'audio' auxiliary: MiniCPM-o's audio GGUF) when it is not found beside the model.",
    };

    private readonly Option<int?> _imageMinTokens = OptionFactory.OptionalInteger("--image-min-tokens", "Minimum tokens per image; smaller images are upsized.", helpName: "tokens");

    private readonly Option<int?> _imageMaxTokens = OptionFactory.OptionalInteger("--image-max-tokens", "Maximum tokens per image; larger images are resized to fit.", helpName: "tokens");

    private readonly Option<string?> _save = new("--save")
    {
        HelpName = "file",
        Description = "Store the built model and this device's compiled artifacts (kernel code and driver pipeline cache) in one .slm package. When the model already is that package, the artifact sets are appended to it. See sharplight-convert for conversion and precompilation without generating.",
    };

    private readonly Option<int?> _bench = OptionFactory.OptionalInteger(
        "--bench",
        "Benchmark instead of generating: prefill N synthetic tokens, then 64 decode steps. Profile with SHARPLIGHT_VK_PROFILE=1 (Vulkan), SHARPLIGHT_MTL_PROFILE=1 (Metal) or SHARPLIGHT_CUDA_PROFILE=1 (CUDA).",
        helpName: "tokens");

    private readonly Option<string?> _logits = new("--logits")
    {
        HelpName = "file",
        Description = "Process the prompt, print the token ids and the top-5 logits, and store the last-token logits as raw float32 in this file.",
    };

    private readonly Option<string?> _trace = new("--trace")
    {
        HelpName = "file",
        Description = "Decode greedily token by token (--chat renders the template) and write the prompt ids, the generated ids and each step's runner-up and logit gap to this JSON file, as tests/Sharplight.Families.Tests/tools/llamacpp_greedy.c prints them.",
    };

    private readonly Option<string> _prompt = new("-p", "--prompt")
    {
        HelpName = "text",
        Description = "Prompt text; the two characters \\n are turned into a newline.",
        DefaultValueFactory = _ => DefaultPrompt,
    };

    private readonly Option<int> _maxNewTokens = OptionFactory.Integer("-n", "Maximum number of tokens to generate.", DefaultMaxNewTokens, minimum: 1, helpName: "count", "--max-new-tokens");

    private readonly Option<float> _temperature = OptionFactory.Single("--temp", "Sampling temperature; 0 selects greedy decoding.", 0f, minimum: 0f, helpName: "t");

    private readonly Option<bool> _chat = new("--chat")
    {
        Description = "Wrap the prompt as a user message and render it with the model's chat template.",
    };

    private readonly Option<bool> _think = new("--think")
    {
        Description = "Enable the model's thinking mode (only for image prompts, where the chat template is always used).",
    };

    private readonly Option<string?> _reasoningEffort = new("--reasoning-effort")
    {
        HelpName = "effort",
        Description = "Reasoning effort of models that steer their layers by it (Raon-1: none, low, medium, high, xhigh, max; none = thinking off); default: the model's.",
    };

    private readonly Option<int> _speculateMtp = OptionFactory.Integer("--speculate-mtp",
        "Speculative decoding with the model's multi-token-prediction head: draft this many tokens per step (0 = off).", 0, minimum: 0, helpName: "tokens");

    private readonly Option<int> _speculateNgram = OptionFactory.Integer("--speculate-ngram",
        "Prompt-lookup speculative decoding: draft up to this many tokens from earlier text (0 = off).", 0, minimum: 0, helpName: "tokens");

    private readonly Option<string[]> _workers = OptionFactory.CommaSeparatedList(
        "--workers",
        "Segment workers (sharplight segment-worker) on other machines that run the later pipeline stages, in order: host:port,host:port. "
            + "The model is split over the local device and the workers by their free memory (or --split, one share per stage).",
        "host:port,...");

    private readonly Option<bool> _remoteOnly = new("--remote-only")
    {
        Description = "With --workers: place no layers on this machine; every stage runs on the workers.",
    };

    /// <summary>Creates the root command; <paramref name="action"/> receives the validated settings.</summary>
    public RootCommand BuildCommand(Func<CliSettings, CancellationToken, Task<int>> action)
    {
        var command = new RootCommand("Loads a model and generates text, describes images or benchmarks it on a CPU or Vulkan device; "
            + "serves models over the OpenAI and Anthropic HTTP APIs (serve), chats in the terminal (run), and searches, pulls and lists "
            + "Hugging Face models (pull, search, list, show, rm).");
        command.Arguments.Add(_model);
        command.Options.Add(_devices);
        _runtime.AddTo(command);
        _pull.AddTo(command);
        HubCommands.AddTo(command, _store, sampleRuntime);
        var serve = new Command("serve", "Serves one or several models over the OpenAI and/or Anthropic HTTP API; models that are not in the store are pulled first.");
        new ServeOptionSet(_store, sampleRuntime).Configure(serve, (settings, cancellationToken) => ServeApplication.RunAsync(sampleRuntime, settings, cancellationToken));
        command.Subcommands.Add(serve);
        command.Subcommands.Add(new RunCommand(_store, sampleRuntime).Build());
        command.Subcommands.Add(new SegmentWorkerCommand(_store, sampleRuntime).Build());
        command.Options.Add(_workers);
        command.Options.Add(_remoteOnly);
        command.Options.Add(_split);
        command.Options.Add(_gpus);
        command.Options.Add(_gpuMemory);
        command.Options.Add(_mmproj);
        command.Options.Add(_draft);
        command.Options.Add(_images);
        command.Options.Add(_audio);
        command.Options.Add(_video);
        command.Options.Add(_audioTower);
        command.Options.Add(_imageMinTokens);
        command.Options.Add(_imageMaxTokens);
        command.Options.Add(_save);
        command.Options.Add(_bench);
        command.Options.Add(_logits);
        command.Options.Add(_trace);
        command.Options.Add(_prompt);
        command.Options.Add(_maxNewTokens);
        command.Options.Add(_temperature);
        command.Options.Add(_chat);
        command.Options.Add(_think);
        command.Options.Add(_reasoningEffort);
        command.Options.Add(_speculateMtp);
        command.Options.Add(_speculateNgram);
        command.Validators.Add(ValidateCombination);
        command.SetAction(HubGuard.Guard((parseResult, cancellationToken) => action(Read(parseResult), cancellationToken)));
        return command;
    }

    private static bool HasAny(CommandResult result, params Option[] options)
    {
        return options.Any(option => result.GetResult(option) is not null);
    }

    private void ValidateCombination(CommandResult result)
    {
        if ((HasAny(result, _bench) ? 1 : 0) + (HasAny(result, _logits) ? 1 : 0) + (HasAny(result, _trace) ? 1 : 0) > 1)
        {
            result.AddError("--bench, --logits and --trace are mutually exclusive.");
        }

        if (HasAny(result, _remoteOnly) && result.GetValue(_remoteOnly) && (result.GetValue(_workers) ?? []).Length == 0)
        {
            result.AddError("--remote-only needs --workers.");
        }

        if ((result.GetValue(_audio) ?? []).Length > 0 && HasAny(result, _bench, _logits, _trace))
        {
            result.AddError("--audio cannot be combined with --bench, --logits or --trace.");
        }

        if ((result.GetValue(_video) ?? []).Length > 0 && HasAny(result, _bench, _logits, _trace))
        {
            result.AddError("--video cannot be combined with --bench, --logits or --trace.");
        }

        if (HasAny(result, _bench, _logits, _trace, _save, _mmproj, _draft, _images, _audio, _video, _audioTower) && result.GetValue(_model) is null)
        {
            result.AddError("A model is required for this command.");
        }
    }

    private CliSettings Read(ParseResult parseResult)
    {
        var modelPath = parseResult.GetValue(_model);
        bool listDevices = parseResult.GetValue(_devices) || modelPath is null;
        var splitWeights = ParseSplit(parseResult.GetValue(_split) ?? []);
        var imageTokens = ReadImageTokenLimits(parseResult);

        double? gpuMemoryGiB = parseResult.GetValue(_gpuMemory);
        long? gpuMemoryBytes = gpuMemoryGiB is { } gib ? (long)(gib * BytesPerGiB) : null;

        var generation = new GenerationSettings(
            parseResult.GetValue(_prompt)!.Replace("\\n", "\n"),
            parseResult.GetValue(_maxNewTokens),
            parseResult.GetValue(_temperature),
            parseResult.GetValue(_chat),
            parseResult.GetValue(_think),
            parseResult.GetValue(_speculateMtp),
            parseResult.GetValue(_speculateNgram),
            parseResult.GetValue(_reasoningEffort));

        var runtime = _runtime.Read(parseResult);
        var pull = _pull.Read(parseResult, log => PrecompileTargets.Create(sampleRuntime, true, runtime.UseCpu, runtime.ContextLength,
            runtime.BatchTokens, runtime.DisabledFeatures, log));
        return new CliSettings(
            modelPath,
            listDevices,
            runtime,
            splitWeights,
            parseResult.GetValue(_gpus),
            gpuMemoryBytes,
            parseResult.GetValue(_mmproj),
            parseResult.GetValue(_draft),
            parseResult.GetValue(_images) ?? [],
            imageTokens,
            parseResult.GetValue(_audio) ?? [],
            parseResult.GetValue(_video) ?? [],
            parseResult.GetValue(_audioTower),
            parseResult.GetValue(_save),
            parseResult.GetValue(_bench),
            parseResult.GetValue(_logits),
            parseResult.GetValue(_trace),
            generation,
            _store.ReadRoot(parseResult),
            pull,
            parseResult.GetValue(_workers) ?? [],
            parseResult.GetValue(_remoteOnly));
    }

    private ImageTokenLimits? ReadImageTokenLimits(ParseResult parseResult)
    {
        int? min = parseResult.GetValue(_imageMinTokens);
        int? max = parseResult.GetValue(_imageMaxTokens);
        return min is null && max is null ? null : new ImageTokenLimits(min, max);
    }

    private static IReadOnlyList<double> ParseSplit(string[] entries)
    {
        if (entries.Length == 0)
        {
            return [1.0];
        }

        var weights = new List<double>(entries.Length);
        foreach (var entry in entries)
        {
            if (!double.TryParse(entry, NumberStyles.Float, CultureInfo.InvariantCulture, out double weight) || weight <= 0)
            {
                throw new SampleException($"--split expects positive numbers, got '{entry}'.");
            }

            weights.Add(weight);
        }

        return weights;
    }
}
