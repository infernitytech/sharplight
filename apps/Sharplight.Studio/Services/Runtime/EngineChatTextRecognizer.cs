using System.Text;
using Sharplight.Llm.Serving;
using Sharplight.Llm.Serving.Chat;
using Sharplight.Tasks;
using Sharplight.Vision;

namespace Sharplight.Studio.Services.Runtime;

/// <summary>
/// The <see cref="ITextRecognizer"/> of a decoder-only OCR model (GLM-OCR, GOT-OCR 2.0) hosted as a chat model: each request is a greedy chat request
/// through the model's batching engine, the image followed by the task's prompt in the user turn (the layout of the engine's
/// <c>LanguageModelTextRecognizerClient</c>). Unlike that client it needs no session or vision encoder of its own beside the engine's, so
/// recognition costs no memory beyond the chat model's and runs concurrently with chats.
/// </summary>
internal sealed class EngineChatTextRecognizer : ITextRecognizer
{
    // The engine recognizers' default when the request leaves TextRecognitionOptions.MaxTokens unset.
    private const int DefaultMaxTokens = 128;

    private readonly ModelService _service;
    private readonly IReadOnlyList<KeyValuePair<string, string>> _tasks;

    /// <param name="service">The chat service of the loaded model.</param>
    /// <param name="tasks">The model's recognition tasks with their prompts, the default first (<see cref="RecognitionTasks.Read"/>).</param>
    /// <param name="metadata">What the client runs.</param>
    public EngineChatTextRecognizer(ModelService service, IReadOnlyList<KeyValuePair<string, string>> tasks, TaskClientMetadata metadata)
    {
        if (tasks.Count == 0)
        {
            throw new ArgumentException("The model lists no recognition tasks.", nameof(tasks));
        }

        _service = service;
        _tasks = tasks;
        Metadata = metadata;
    }

    /// <inheritdoc/>
    public TaskClientMetadata Metadata { get; }

    /// <inheritdoc/>
    public IReadOnlyList<string> Modes => [.. _tasks.Select(task => task.Key)];

    /// <inheritdoc/>
    public object? GetService(Type serviceType, object? serviceKey = null)
        => serviceKey is null && serviceType.IsInstanceOfType(_service) ? _service : null;

    /// <summary>The chat request for one image: the image and the task's prompt in the user turn, greedy, at most <see cref="TextRecognitionOptions.MaxTokens"/>.</summary>
    internal ChatRequest ToChatRequest(ImageInput image, TextRecognitionOptions options)
    {
        string task = options.Mode ?? _tasks[0].Key;
        var prompt = _tasks.FirstOrDefault(entry => entry.Key == task);
        if (prompt.Key is null)
        {
            throw new ArgumentException($"Unknown task '{task}'; the model's tasks are {string.Join(", ", _tasks.Select(entry => entry.Key))}.", nameof(options));
        }

        var png = Sharplight.Imaging.PngCodec.Encode(image, System.IO.Compression.CompressionLevel.Fastest);
        ChatPart[] parts = [ChatPart.FromImage(new ImageData(png, "image/png", null)), ChatPart.FromText(prompt.Value)];
        return new ChatRequest
        {
            Messages = [new ChatTurn("user", Parts: parts)],
            Sampling = new SamplingParams { Temperature = 0, Greedy = true },
            MaxTokens = Math.Max(1, options.MaxTokens ?? DefaultMaxTokens),
            Tenant = ChatRequestMapper.StudioTenant,
        };
    }

    /// <inheritdoc/>
    public async Task<TextRecognitionResult> RecognizeAsync(ImageInput image, TextRecognitionOptions? options = null, CancellationToken cancellationToken = default)
    {
        ArgumentNullException.ThrowIfNull(image);
        var request = ToChatRequest(image, options ?? new TextRecognitionOptions());
        // Building the prompt (template, image decoding and preprocessing) can take a while: not on the caller's thread.
        var run = await Task.Run(() => _service.StartChat(request, cancellationToken), cancellationToken).ConfigureAwait(false);
        var text = new StringBuilder();
        await foreach (var chatEvent in run.ReadAllAsync(cancellationToken).ConfigureAwait(false))
        {
            if (chatEvent.Content is { Length: > 0 } content)
            {
                text.Append(content);
            }
            else if (chatEvent.Finish is not null && chatEvent.Error is { } error)
            {
                cancellationToken.ThrowIfCancellationRequested();
                throw chatEvent.Failure ?? new InvalidOperationException(error);
            }
        }

        cancellationToken.ThrowIfCancellationRequested();
        string result = text.ToString().Trim();
        return new TextRecognitionResult(result, [new TextRegion(result, null)]);
    }

    /// <inheritdoc/>
    public void Dispose()
    {
        // The service belongs to the hosted model.
    }
}
