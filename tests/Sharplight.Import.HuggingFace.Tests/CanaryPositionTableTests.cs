using Xunit;

namespace Sharplight.Import.HuggingFace.Tests;

/// <summary>
/// The Canary decoder's position table (#974). NeMo's <c>FixedPositionalEncoding</c> buffer interleaves sin and cos
/// (<c>pe[:, 0::2] = sin</c>, <c>pe[:, 1::2] = cos</c>, divided by √C); transformers' conversion of nvidia/canary-1b-v2 stores every decoder
/// weight with the hidden channels permuted to [even | odd] (checked on the release: the token embedding and all norms equal NeMo's under
/// that permutation), so in the Hugging Face checkpoint's channel order the same buffer is [sin | cos]. The import must give that
/// concatenated layout: with the interleaved table transformers' decoder misses NeMo's log-probabilities by up to 85 on canary-1b-v2.
/// </summary>
public sealed class CanaryPositionTableTests
{
    private const int Length = 1024;
    private const int Channels = 1024;

    // (position, NeMo channel, value) of nemo.collections.asr.modules.transformer.transformer_modules.FixedPositionalEncoding(1024, 1024).pos_enc
    // (NeMo 3.0), canary-1b-v2's shape.
    private static readonly (int Position, int Channel, float Value)[] s_nemo =
    [
        (0, 0, 0f), (0, 1, 0.03125f), (1, 0, 0.0262959674f), (1, 1, 0.016884448f), (1, 2, 0.0259907879f), (7, 100, 0.00905666593f),
        (7, 101, -0.0299088508f), (255, 512, 0.0174276177f), (511, 1022, 0.00162512774f), (511, 1023, 0.0312077142f),
        (1023, 0, -0.0286401678f), (1023, 1, 0.0125021311f), (1023, 1022, 0.00324902218f), (1023, 1023, 0.0310806427f),
        (1000, 301, -0.00703915209f),
    ];

    [Fact]
    public void Equals_NemoBuffer_InTheCheckpointChannelOrder()
    {
        var table = CanaryHfMapping.PositionTable(Length, Channels);
        Assert.Equal(Length * Channels, table.Length);
        foreach (var (position, channel, value) in s_nemo)
        {
            // NeMo channel 2j is the checkpoint's channel j, NeMo channel 2j + 1 is C/2 + j.
            int hf = (channel % 2 == 0 ? 0 : Channels / 2) + (channel / 2);
            float actual = table[(position * Channels) + hf];
            Assert.True(Math.Abs(actual - value) < 5e-6f, $"pe[{position}, {hf}] = {actual:G9}, NeMo pe[{position}, {channel}] = {value:G9}");
        }
    }
}
