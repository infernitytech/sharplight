namespace Sharplight.Architectures;

/// <summary>The stage tables of an HGNetV2 backbone (PP-HGNetV2 L by default).</summary>
/// <param name="StemChannels">Stem channels (input, first, last).</param>
/// <param name="InChannels">Input channels per stage.</param>
/// <param name="MidChannels">Channels of the layers inside a block, per stage.</param>
/// <param name="OutChannels">Output channels per stage.</param>
/// <param name="Blocks">Blocks per stage.</param>
/// <param name="Layers">Layers per block, per stage.</param>
/// <param name="Downsample">Whether a stage starts with a depthwise stride-2 convolution.</param>
/// <param name="Light">Whether a stage uses light layers (1x1 then depthwise).</param>
/// <param name="Kernels">Layer kernel size per stage.</param>
internal sealed record HgNetV2Options(int[] StemChannels, int[] InChannels, int[] MidChannels, int[] OutChannels, int[] Blocks, int[] Layers, bool[] Downsample, bool[] Light, int[] Kernels)
{
    /// <summary>
    /// The strides (height, width) of the stem convolutions stem1, stem2a, stem2b, stem3, stem4; <see langword="null"/> for the classification layout
    /// (2, 1, 1, 2, 1). Text recognizers (PP-OCRv5 server rec) keep the width: (2, 1, 1, 1, 1).
    /// </summary>
    public (int H, int W)[]? StemStrides { get; init; }

    /// <summary>The strides (height, width) of each stage's downsampling convolution; <see langword="null"/> for 2 x 2 everywhere.</summary>
    public (int H, int W)[]? DownsampleStrides { get; init; }
}
