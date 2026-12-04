using System.Diagnostics;
using System.Text;
using Microsoft.Extensions.DependencyInjection;
using Sharplight.Hosting;
using Sharplight.Llm;
using Sharplight.Llm.Serving;
using Sharplight.Llm.Serving.Chat;
using Sharplight.Llm.Serving.Hosting;
using Sharplight.Samples;

namespace Sharplight.Cli;

/// <summary>
/// The terminal chat of <c>run</c>: hosts the model with Sharplight.Hosting and chats through the serving stack (chat template, reasoning and
/// tool-call parsing, prefix caching between turns) and streams each answer. Reasoning is shown dimmed on a terminal and
/// left out when stdout is redirected.
/// </summary>
internal sealed class ChatRepl(SampleRuntime sampleRuntime, RunSettings settings)
{
    private const string UserPrompt = ">>> ";
    private const string ExitCommand = "/bye";
    private const string ClearCommand = "/clear";
    private const string AudioCommand = "/audio ";
    private const string VideoCommand = "/video ";
    private const string Dim = "\e[2m";
    private const string Normal = "\e[0m";
    private const int ChatSlots = 2;

    private readonly bool _interactiveOutput = !Console.IsOutputRedirected;
    private readonly List<ChatTurn> _history = [];
    private readonly List<Audio.AudioBuffer> _pendingAudio = [];
    private readonly List<Video.VideoClip> _pendingVideos = [];

    public async Task RunAsync(string modelPath, CancellationToken cancellationToken)
    {
        // Recordings are read before the (slow) model load so a bad path fails fast.
        _pendingAudio.AddRange(MediaChat.LoadRecordings(settings.AudioPaths));
        _pendingVideos.AddRange(VideoFiles.Load(settings.VideoPaths, cancellationToken));
        var runtime = settings.Runtime;
        var services = new ServiceCollection();
        sampleRuntime.AddSharedServices(services);
        services.AddSharplightHosting(options =>
        {
            // One model the user asked for: no memory kept back, the host only refuses what does not fit at all.
            options.ReserveBytes = 0;
            options.DisabledFeatures.AddRange(runtime.DisabledFeatures);
            options.Models.Add(new HostedModelOptions
            {
                Name = settings.Model,
                Path = modelPath,
                Device = HostingOptionsBuilder.DeviceSpecification(runtime),
                ContextLength = runtime.ContextLength,
                BatchTokens = runtime.BatchTokens,
                KvCacheType = runtime.KvCacheType?.Name,
                CpuOffload = runtime.CpuOffload,
                // A multi-sequence decoder can roll its context back to the part the next turn's prompt shares (the template rewrites
                // the end of earlier answers, e.g. drops their reasoning), which the single-slot decoder cannot; a paged pool of one
                // context keeps the memory at one slot's.
                Slots = ChatSlots,
                KvCacheTokens = runtime.ContextLength,
                Lazy = true,
                Auxiliary = settings.AudioTowerPath is { } tower ? new Dictionary<string, string> { [Vision.AuxiliaryRoles.Audio] = tower } : null,
            });
            options.Defaults.MatrixPrecision = runtime.MatrixPrecision ?? options.Defaults.MatrixPrecision;
            options.Defaults.BatchInvariant = runtime.BatchInvariant ?? options.Defaults.BatchInvariant;
            options.Defaults.PackageGraphs = runtime.PackageGraphs ?? options.Defaults.PackageGraphs;
            options.Defaults.AudioFeatureExtraction = runtime.AudioFeatureExtraction ?? options.Defaults.AudioFeatureExtraction;
            HostingOptionsBuilder.ApplyExperts(options.Defaults.Experts ??= new(), runtime);
            options.CpuThreads = runtime.Threads;
            options.ConfigureLoad = (_, load) =>
            {
                var progress = new ConsoleLoadProgress();
                load.Log = progress.Log;
                load.Progress = progress;
            };
            options.ConfigureChat = (_, chat) => chat.Service.DefaultMaxTokens = settings.MaxTokens;
        });

        await using var provider = services.BuildServiceProvider();
        var manager = provider.GetRequiredService<IModelHostManager>();
        using var lease = await manager.Host.AcquireAsync(settings.Model, HostedModelKind.Chat, cancellationToken);
        var service = lease.As<IChatModel>().Service;
        if (!service.HasChatTemplate)
        {
            throw new SampleException("The model has no chat template; it cannot be used for chat.");
        }

        if (_pendingAudio.Count > 0 && !service.SupportsAudio)
        {
            throw new SampleException(NoAudioMessage);
        }

        if (_pendingVideos.Count > 0 && !service.SupportsVideo)
        {
            throw new SampleException(NoVideoMessage);
        }

        StartConversation();
        if (settings.Prompt is { } prompt)
        {
            await AnswerAsync(service, prompt, cancellationToken);
            return;
        }

        await ChatAsync(service, cancellationToken);
    }

    private async Task ChatAsync(ModelService service, CancellationToken cancellationToken)
    {
        bool interactiveInput = !Console.IsInputRedirected;
        if (interactiveInput)
        {
            Console.Error.WriteLine($"Chatting with {settings.Model}. Ctrl+C stops an answer, {ClearCommand} resets the conversation, "
                + $"{ExitCommand} or Ctrl+D quits.");
        }

        while (!cancellationToken.IsCancellationRequested)
        {
            if (interactiveInput)
            {
                Console.Write(UserPrompt);
            }

            var line = Console.ReadLine();
            if (line is null || line.Trim() == ExitCommand)
            {
                return;
            }

            if (line.Trim() == ClearCommand)
            {
                StartConversation();
                continue;
            }

            if (line.StartsWith(AudioCommand, StringComparison.Ordinal))
            {
                AttachAudio(service, line[AudioCommand.Length..].Trim());
                continue;
            }

            if (line.StartsWith(VideoCommand, StringComparison.Ordinal))
            {
                AttachVideo(service, line[VideoCommand.Length..].Trim(), cancellationToken);
                continue;
            }

            if (line.Trim().Length > 0)
            {
                await AnswerAsync(service, line, cancellationToken);
            }
        }
    }

    private const string NoAudioMessage = "The model takes no audio input (for MiniCPM-o GGUFs put the audio GGUF in audio/ beside the text GGUF or pass --audio-tower).";

    /// <summary>Reads a recording for the next message (<c>/audio FILE</c>); errors are reported and the chat goes on.</summary>
    private void AttachAudio(ModelService service, string path)
    {
        if (!service.SupportsAudio)
        {
            Console.Error.WriteLine($"error: {NoAudioMessage}");
            return;
        }

        try
        {
            var recording = MediaChat.LoadRecordings([path.Trim('"')])[0];
            _pendingAudio.Add(recording);
            Console.Error.WriteLine($"[{_pendingAudio.Count} recording(s) attached to the next message, this one {recording.Duration.TotalSeconds:F1} s]");
        }
        catch (SampleException error)
        {
            Console.Error.WriteLine($"error: {error.Message}");
        }
    }

    private const string NoVideoMessage = "The model takes no video input.";

    /// <summary>Decodes a video for the next message (<c>/video FILE</c>); errors are reported and the chat goes on.</summary>
    private void AttachVideo(ModelService service, string path, CancellationToken cancellationToken)
    {
        if (!service.SupportsVideo)
        {
            Console.Error.WriteLine($"error: {NoVideoMessage}");
            return;
        }

        try
        {
            var video = VideoFiles.Load([path.Trim('"')], cancellationToken)[0];
            _pendingVideos.Add(video);
            Console.Error.WriteLine($"[{_pendingVideos.Count} video(s) attached to the next message, this one {VideoFiles.Describe(video)}]");
        }
        catch (SampleException error)
        {
            Console.Error.WriteLine($"error: {error.Message}");
        }
    }

    private void StartConversation()
    {
        _history.Clear();
        if (settings.SystemPrompt is { } system)
        {
            _history.Add(new ChatTurn("system", system));
        }
    }

    private async Task AnswerAsync(ModelService service, string message, CancellationToken cancellationToken)
    {
        _history.Add(_pendingAudio.Count > 0 || _pendingVideos.Count > 0
            ? MediaChat.UserTurn(message, [], _pendingAudio, _pendingVideos)
            : new ChatTurn("user", message));
        _pendingAudio.Clear();
        _pendingVideos.Clear();
        var request = new ChatRequest
        {
            Messages = [.. _history],
            MaxTokens = settings.MaxTokens,
            Sampling = new SamplingOptions { Temperature = settings.Temperature },
            Reasoning = settings.Think ? null : ChatReasoning.Off,
        };

        var content = new StringBuilder();
        var reasoning = new StringBuilder();
        var stopwatch = Stopwatch.StartNew();
        GenerationUsage? usage = null;
        string? error = null;
        // Ctrl+C stops this answer only; the conversation goes on with what was generated so far.
        using var interrupt = ConsoleInterrupt.Begin(cancellationToken);
        try
        {
            await foreach (var chunk in service.Submit(request, interrupt.Token).ReadAllAsync(interrupt.Token))
            {
                if (chunk.Reasoning is { } thought)
                {
                    reasoning.Append(thought);
                    if (_interactiveOutput)
                    {
                        Console.Write(Dim + thought + Normal);
                    }
                }

                if (chunk.Text is { } text)
                {
                    content.Append(text);
                    Console.Write(text);
                }

                usage = chunk.Usage ?? usage;
                error = chunk.Failure?.Message ?? error;
            }
        }
        catch (OperationCanceledException) when (interrupt.Interrupted && !cancellationToken.IsCancellationRequested)
        {
            usage = null;
        }

        Console.WriteLine();
        _history.Add(new ChatTurn("assistant", content.ToString(), Reasoning: reasoning.Length > 0 ? reasoning.ToString() : null));
        if (interrupt.Interrupted)
        {
            Console.Error.WriteLine("[interrupted]");
        }
        else if (error is not null)
        {
            Console.Error.WriteLine($"error: {error}");
        }
        else if (usage is { } counts)
        {
            Console.Error.WriteLine($"[{counts.PromptTokens} prompt tokens ({counts.CachedTokens} cached), {counts.CompletionTokens} generated, "
                + $"{counts.CompletionTokens / Math.Max(stopwatch.Elapsed.TotalSeconds, 1e-3):F1} tok/s overall]");
        }
    }
}
