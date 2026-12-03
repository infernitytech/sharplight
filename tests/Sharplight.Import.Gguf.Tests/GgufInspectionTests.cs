using Sharplight.Models;
using Sharplight.Tensors;
using Sharplight.Vision;
using Xunit;

namespace Sharplight.Import.Gguf.Tests;

/// <summary><see cref="GgufImporter.Inspect"/> judges a GGUF file from its header and tensor table, on disk or from the first bytes of a download.</summary>
public class GgufInspectionTests
{
    private static byte[] Write(string architecture = "llama", int tokens = 5000, params (string Key, object Value)[] extra)
    {
        using var stream = new MemoryStream();
        var writer = new GgufWriter()
            .AddMetadata("general.architecture", architecture)
            .AddMetadata($"{architecture}.block_count", 32u)
            .AddMetadata($"{architecture}.attention.head_count", 32u)
            .AddMetadata($"{architecture}.attention.head_count_kv", 8u)
            .AddMetadata($"{architecture}.embedding_length", 4096u)
            .AddMetadata($"{architecture}.context_length", 131072u)
            .AddMetadata("tokenizer.ggml.tokens", Enumerable.Range(0, tokens).Select(i => $"token-{i}").ToArray());
        foreach (var (key, value) in extra)
        {
            writer.AddMetadata(key, value);
        }

        writer.AddTensor("token_embd.weight", DataType.F32, new byte[16], 4).Write(stream);
        return stream.ToArray();
    }

    private static ModelInspection? Inspect(byte[] bytes, string name = "model.gguf")
        => new GgufImporter().Inspect(ModelInspectionSource.FromFiles(new Dictionary<string, ReadOnlyMemory<byte>> { [name] = bytes }));

    [Fact]
    public void WholeHeader_HasArchitectureDimensionsKindAndWeightTypes()
    {
        var inspection = Inspect(Write())!;
        Assert.Equal(ModelFormats.Gguf, inspection.Format);
        Assert.Equal("llama", inspection.Architecture);
        Assert.Equal(SupportLevel.Supported, inspection.Support);
        Assert.Equal(ModelKinds.TextGeneration, inspection.Kind);
        Assert.Equal(32, inspection.Dimensions!.Layers);
        Assert.Equal(8, inspection.Dimensions.KeyValueHeads);
        Assert.Equal(5000, inspection.Dimensions.VocabularySize);
        var type = Assert.Single(inspection.WeightTypes!);
        Assert.Equal(new WeightTypeCount("F32", DataType.F32, 1), type);
        Assert.Null(inspection.CompanionRole);
    }

    [Fact]
    public void PrefixEndingInTheTokenList_HasDimensionsButNoWeightTypes()
    {
        var inspection = Inspect(Write()[..1024])!;
        Assert.Equal("llama", inspection.Architecture);
        Assert.Equal(32, inspection.Dimensions!.Layers);
        Assert.Null(inspection.WeightTypes);
        Assert.False(inspection.IsComplete);
        Assert.Empty(inspection.Problems);
    }

    [Fact]
    public void UnmappedArchitecture_IsUnsupportedWithAProblem()
    {
        var inspection = Inspect(Write("toy_unmapped"))!;
        Assert.Equal(SupportLevel.Unsupported, inspection.Support);
        Assert.NotEmpty(inspection.Problems);
    }

    [Fact]
    public void ChatAudioTowerAndEncoders_AreToldApart()
    {
        Assert.Equal(AuxiliaryRoles.Audio, Inspect(Write("whisper", extra: ("audio_pool_step", 5u)))!.CompanionRole);
        Assert.Equal(ModelKinds.SpeechRecognition, Inspect(Write("whisper"))!.Kind);
        Assert.Equal(ModelKinds.TextEmbedding, Inspect(Write("bert"))!.Kind);
        Assert.Equal(ModelKinds.TextReranking, Inspect(Write("bert", extra: ("bert.pooling_type", 4u)))!.Kind);
        Assert.Equal(ModelKinds.TextReranking, Inspect(Write("qwen3"), "Qwen3-Reranker-0.6B-Q8_0.gguf")!.Kind);
    }

    [Fact]
    public void ArchitectureAlone_IsJudgedByTheImporterOfItsFormat()
    {
        var importer = new GgufImporter();
        Assert.Equal(SupportLevel.Supported, importer.Inspect(ModelInspectionSource.FromArchitecture(ModelFormats.Gguf, "qwen3"))!.Support);
        Assert.Equal(SupportLevel.Unsupported, importer.Inspect(ModelInspectionSource.FromArchitecture(ModelFormats.Gguf, "toy_unmapped"))!.Support);
        Assert.Null(importer.Inspect(ModelInspectionSource.FromArchitecture(ModelFormats.Safetensors, "qwen3")));
        Assert.Equal(SupportLevel.Supported, new ModelImporterCatalog([importer]).Inspect(ModelInspectionSource.FromArchitecture(ModelFormats.Gguf, "qwen3"))!.Support);
    }

    [Fact]
    public void BigEndianFile_IsUnreadable()
    {
        var bytes = Write();
        bytes[4] = 0;
        bytes[7] = 3;
        var inspection = Inspect(bytes)!;
        Assert.NotNull(inspection.Unreadable);
        Assert.Null(inspection.Architecture);
    }

    [Fact]
    public void FileOnDisk_IsInspectedThroughTheCatalog_AndOtherFilesAreNot()
    {
        string path = Path.Combine(Path.GetTempPath(), $"inspect-{Guid.NewGuid():N}.gguf");
        File.WriteAllBytes(path, Write());
        try
        {
            var catalog = new ModelImporterCatalog([new GgufImporter()]);
            Assert.Equal("llama", catalog.Inspect(path)!.Architecture);
            Assert.Null(Inspect(new byte[64], "notes.txt"));
            File.WriteAllBytes(path, new byte[64]);
            Assert.Null(catalog.Inspect(path));
        }
        finally
        {
            File.Delete(path);
        }
    }
}
