namespace Sharplight.Hip;

/// <summary>A HIP runtime or hiprtc call failed.</summary>
/// <param name="result">The <c>hipError_t</c> / <c>hiprtcResult</c> code.</param>
/// <param name="message">What failed, with the library's description of the code.</param>
internal sealed class HipException(int result, string message) : Exception(message)
{
    /// <summary>The code of the failed call.</summary>
    public int Result { get; } = result;
}
