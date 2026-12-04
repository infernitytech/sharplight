namespace Sharplight.Import.Gguf;

/// <summary>The shape of a FastConformer encoder and its NeMo log-mel front end, as GGUF files of several writers store it (<see cref="ParakeetGgufMapping.EncoderHyperParameters(string, FastConformerShape)"/>).</summary>
/// <param name="Hidden">The encoder width.</param>
/// <param name="Layers">The conformer blocks.</param>
/// <param name="Heads">The attention heads.</param>
/// <param name="Channels">The channels of the subsampling convolutions.</param>
/// <param name="InputScaling">Whether the subsampled rows are scaled by √hidden (NeMo's <c>xscaling</c>).</param>
/// <param name="SampleRate">The audio sample rate.</param>
/// <param name="FftSize">The FFT size.</param>
/// <param name="WindowSize">The analysis window, in samples.</param>
/// <param name="Hop">The hop, in samples.</param>
/// <param name="MelBins">The mel bins.</param>
/// <param name="Preemphasis">The pre-emphasis coefficient.</param>
/// <param name="NormalizePerChannel">Whether the log-mel features are normalized per channel (NeMo's <c>per_feature</c>; streaming models use none).</param>
internal readonly record struct FastConformerShape(
    int Hidden, int Layers, int Heads, long Channels, bool InputScaling, int SampleRate, int FftSize, int WindowSize, int Hop, int MelBins, double Preemphasis,
    bool NormalizePerChannel);
