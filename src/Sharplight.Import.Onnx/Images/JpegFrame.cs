namespace Sharplight.Import.Onnx.Images;

/// <summary>Frame-level JPEG parameters from the SOF marker.</summary>
/// <param name="Width">Image width in pixels.</param>
/// <param name="Height">Image height in pixels.</param>
/// <param name="Progressive">Progressive (SOF2) rather than sequential coding.</param>
/// <param name="Components">Components in SOF order.</param>
/// <param name="MaxHorizontalSampling">Largest horizontal sampling factor (hmax).</param>
/// <param name="MaxVerticalSampling">Largest vertical sampling factor (vmax).</param>
/// <param name="McusPerLine">MCUs per row of an interleaved scan.</param>
/// <param name="McuRows">MCU rows of an interleaved scan.</param>
internal sealed record JpegFrame(
    int Width,
    int Height,
    bool Progressive,
    JpegComponent[] Components,
    int MaxHorizontalSampling,
    int MaxVerticalSampling,
    int McusPerLine,
    int McuRows);
