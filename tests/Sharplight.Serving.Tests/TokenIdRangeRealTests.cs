using Sharplight.Llm;
using Sharplight.Llm.Serving;
using Sharplight.Llm.Serving.Hosting;
using Sharplight.Runtime;
using Sharplight.Tasks;

namespace Sharplight.Serving.Tests;

/// <summary>
/// A real small model (SmolLM2-135M, vocabulary 49152; skipped when the file or the provider is missing) rejects token ids outside its
/// embedding table on every entry point (#611): <see cref="InferenceSession.Process(ReadOnlySpan{int})"/>, the open single-sequence decoder's
/// <see cref="IBatchDecoder.Step"/> and the sequential engine. The id equal to the vocabulary used to make the GPU embedding gather read past
/// the table (intermittent CUDA error 700). Nothing runs for a rejected input, so the session / slot stays usable and its output unchanged.
/// The multi-sequence decoder (several slots in one step) is Sharplight Server's since #1947; its range checks are tested there.
/// </summary>
[Collection("RealModel")]
public class TokenIdRangeRealTests
{
    private static readonly string ModelPath = Path.Combine(Environment.GetFolderPath(Environment.SpecialFolder.UserProfile),
        "models/gguf/SmolLM2-135M/SmolLM2-135M.Q8_0.gguf");
    private static readonly int[] s_prompt = [504, 3575, 282, 4649, 314];

    public static TheoryData<string> Providers => ["cpu", "cuda", "vulkan"];

    private static IComputeDevice Open(string name)
    {
        Assert.SkipUnless(File.Exists(ModelPath), "model not found: " + ModelPath);
        // CUDA is not among the default providers (services.AddCudaProvider() opts in): the test opens it itself.
        IExecutionProvider? provider = name == Cuda.CudaProvider.ProviderName
            ? new Cuda.CudaProvider()
            : TestHost.Providers.Discover().FirstOrDefault(x => x.Provider.Name == name && x.Availability.IsAvailable)?.Provider;
        Assert.SkipUnless(provider is not null && provider.CheckAvailability().IsAvailable, $"no {name} provider");
        Assert.SkipUnless(provider!.GetDevices().Count > 0, $"no {name} device");
        return provider.OpenDevice(TestHost.DefaultDevice(provider)!);
    }

    private static LlmModel Load(IComputeDevice device)
        => new LlmModel(TaskModel.Load(TestHost.Loader, new LlmLoadOptions { ModelPath = ModelPath, Devices = [new DeviceSlot { Device = device }], ContextLength = 256, MaxBatchTokens = 32 }));

    [Theory]
    [MemberData(nameof(Providers))]
    public void Session_RejectsIdsOutsideTheEmbeddingTable(string provider)
    {
        using var device = Open(provider);
        using var model = Load(device);
        using var session = model.CreateSession();
        int vocabulary = session.EmbeddingRows;
        Assert.Equal(49152, vocabulary);
        Assert.Equal(session.VocabSize, vocabulary);

        float[] expected = [.. session.Process(s_prompt)];
        session.Reset();

        foreach (int bad in new[] { vocabulary, vocabulary + 1000, -1, int.MinValue })
        {
            var ex = Assert.Throws<ArgumentOutOfRangeException>(() => session.Process([.. s_prompt[..2], bad, .. s_prompt[2..]]));
            Assert.Contains(bad.ToString(), ex.Message);
            Assert.Contains(vocabulary.ToString(), ex.Message);
            Assert.Equal(0, session.Position);
        }

        // The last row is accepted, and a rejected call left nothing behind.
        session.Process([vocabulary - 1]);
        session.Reset();
        Assert.Equal(expected, session.Process(s_prompt));
    }

    [Theory]
    [MemberData(nameof(Providers))]
    public async Task Decoder_And_Engine_RejectIdsOutsideTheEmbeddingTable(string provider)
    {
        using var device = Open(provider);
        using var model = Load(device);
        // The open engine decodes one sequence per decoder (#1947): multi-slot decoders are Sharplight Server's.
        using var decoder = model.CreateBatchDecoder(1, 256);
        int vocabulary = decoder.EmbeddingRows;
        Assert.Equal(49152, vocabulary);

        float[] expected = [.. decoder.Step([new SequenceInput(0, s_prompt)])[0].Span];
        decoder.Reset(0);
        foreach (int bad in new[] { vocabulary, -1 })
        {
            // The valid ids before the bad one do not run either.
            Assert.Throws<ArgumentOutOfRangeException>(() => decoder.Step([new SequenceInput(0, (int[])[.. s_prompt[..2], bad, .. s_prompt[2..]])]));
            Assert.Equal(0, decoder.Length(0));
        }

        Assert.Equal(expected, decoder.Step([new SequenceInput(0, s_prompt)])[0].ToArray());
        decoder.Reset(0);

        using var engine = new SequentialEngine([decoder], model.Tokenizer, new ChatModelOptions());
        var ex = Assert.Throws<EngineException>(() => engine.Submit(new GenerationRequest { PromptTokens = (int[])[.. s_prompt, vocabulary], MaxTokens = 2 }, TestContext.Current.CancellationToken));
        Assert.Equal("invalid_request", ex.Code);
        var ok = await engine.Submit(new GenerationRequest { PromptTokens = s_prompt, MaxTokens = 2, Sampling = SamplingOptions.Greedy }, TestContext.Current.CancellationToken).CompleteAsync(TestContext.Current.CancellationToken);
        Assert.Null(ok.Failure);
        Assert.Equal(FinishReason.Length, ok.Finish);
    }
}
