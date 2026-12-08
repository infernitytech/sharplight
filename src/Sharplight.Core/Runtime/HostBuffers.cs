using Sharplight.Graph;

namespace Sharplight.Runtime;

/// <summary>Host byte buffers the host segments keep per value.</summary>
internal static class HostBuffers
{
    /// <summary>Copies <paramref name="data"/> into the value's buffer, reallocating it only when the size changed.</summary>
    /// <param name="buffers">The buffers by value.</param>
    /// <param name="value">The value to store.</param>
    /// <param name="data">The bytes to copy.</param>
    public static void Store(Dictionary<Value, byte[]> buffers, Value value, ReadOnlySpan<byte> data)
    {
        if (!buffers.TryGetValue(value, out var buffer) || buffer.Length != data.Length)
        {
            buffers[value] = buffer = new byte[data.Length];
        }

        data.CopyTo(buffer);
    }
}
