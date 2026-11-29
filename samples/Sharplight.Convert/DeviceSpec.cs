using System.Globalization;

namespace Sharplight.Convert;

/// <summary>A device named as <c>provider:index</c> (e.g. <c>vulkan:0</c>); without an index the provider's preferred device (discrete GPUs first).</summary>
internal readonly record struct DeviceSpec(string Provider, int? Index)
{
    private const char Separator = ':';

    public static bool TryParse(string text, out DeviceSpec spec)
    {
        spec = default;
        var parts = text.Split(Separator);
        if (parts.Length > 2 || parts[0].Length == 0)
        {
            return false;
        }

        if (parts.Length == 1)
        {
            spec = new DeviceSpec(parts[0], null);
            return true;
        }

        if (!int.TryParse(parts[1], NumberStyles.None, CultureInfo.InvariantCulture, out int index))
        {
            return false;
        }

        spec = new DeviceSpec(parts[0], index);
        return true;
    }

    public override string ToString() => Index is { } index ? $"{Provider}{Separator}{index}" : Provider;
}
