using System.Buffers.Binary;
using System.Text.Json;

namespace Sharplight.Architectures;

/// <summary>
/// Reads a kyutai/tts-voices voice embedding (a <c>.safetensors</c> file holding <c>speaker_wavs</c> [1, width, frames] in f32, bf16 or f16) for Kyutai TTS requests that name
/// a voice file by path instead of one imported with the model.
/// </summary>
internal static class MoshiVoiceFile
{
    // Voices are a few hundred KB; anything far larger is not one.
    private const long MaxBytes = 64L << 20;

    /// <summary>The voice's values f32 [width, frames] (the tensor's own order).</summary>
    /// <param name="path">The file.</param>
    /// <param name="width">The model's voice width (<c>speaker_wavs</c>' second axis).</param>
    /// <exception cref="InvalidDataException">The file is not a voice of this width.</exception>
    public static float[] Read(string path, int width)
    {
        var info = new FileInfo(path);
        if (info.Length > MaxBytes || info.Length < 8)
        {
            throw new InvalidDataException($"{path}: not a Kyutai TTS voice file.");
        }

        byte[] bytes = File.ReadAllBytes(path);
        ulong headerLength = BinaryPrimitives.ReadUInt64LittleEndian(bytes);
        if (headerLength > (ulong)(bytes.Length - 8))
        {
            throw new InvalidDataException($"{path}: not a safetensors file.");
        }

        using var header = JsonDocument.Parse(bytes.AsMemory(8, (int)headerLength));
        if (!header.RootElement.TryGetProperty("speaker_wavs", out var tensor))
        {
            throw new InvalidDataException($"{path}: a Kyutai TTS voice holds speaker_wavs [1, {width}, frames].");
        }

        string type = tensor.GetProperty("dtype").GetString() ?? "";
        long[] shape = [.. tensor.GetProperty("shape").EnumerateArray().Select(d => d.GetInt64())];
        long[] offsets = [.. tensor.GetProperty("data_offsets").EnumerateArray().Select(d => d.GetInt64())];
        int size = type switch { "F32" => 4, "BF16" or "F16" => 2, _ => 0 };
        if (shape.Length != 3 || shape[0] != 1 || shape[1] != width || shape[2] < 1 || size == 0 || offsets.Length != 2)
        {
            throw new InvalidDataException($"{path}: a Kyutai TTS voice holds speaker_wavs [1, {width}, frames] in F32, BF16 or F16, not {type} [{string.Join(", ", shape)}].");
        }

        long count = shape[1] * shape[2];
        long start = 8 + (long)headerLength + offsets[0];
        if (offsets[1] - offsets[0] != count * size || start + (count * size) > bytes.Length)
        {
            throw new InvalidDataException($"{path}: the speaker_wavs data is truncated.");
        }

        var values = new float[count];
        var data = bytes.AsSpan((int)start, (int)(count * size));
        for (int i = 0; i < count; i++)
        {
            values[i] = type switch
            {
                "F32" => BinaryPrimitives.ReadSingleLittleEndian(data[(4 * i)..]),
                "BF16" => BitConverter.Int32BitsToSingle(BinaryPrimitives.ReadUInt16LittleEndian(data[(2 * i)..]) << 16),
                _ => (float)BinaryPrimitives.ReadHalfLittleEndian(data[(2 * i)..]),
            };
        }

        return values;
    }
}
