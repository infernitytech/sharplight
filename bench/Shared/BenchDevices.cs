using Sharplight.Runtime;

namespace Sharplight.Bench;

/// <summary>
/// The devices a bench tool opens (linked as a source file by the bench projects): discrete GPUs before integrated ones before the rest,
/// because a Vulkan loader may list an integrated GPU first. <c>SHARPLIGHT_VK_DEVICES</c> and <c>CUDA_VISIBLE_DEVICES</c> restrict what
/// the providers list. The chosen device is printed on stderr, so results on stdout stay parseable.
/// </summary>
internal static class BenchDevices
{
    /// <summary>The device to run on.</summary>
    /// <param name="provider">The provider.</param>
    /// <param name="index">An explicitly given position in the provider's list, or null for the preferred device.</param>
    public static DeviceInfo Select(IExecutionProvider provider, int? index = null) => Select(provider, 1, index)[0];

    /// <summary>The first <paramref name="count"/> preferred devices.</summary>
    /// <param name="provider">The provider.</param>
    /// <param name="count">The number of devices.</param>
    public static IReadOnlyList<DeviceInfo> SelectMany(IExecutionProvider provider, int count) => Select(provider, count, null);

    private static IReadOnlyList<DeviceInfo> Select(IExecutionProvider provider, int count, int? index)
    {
        var listed = provider.GetDevices();
        // DeviceKind is declared in order of preference; OrderBy is stable, so equal devices keep the provider's order.
        IReadOnlyList<DeviceInfo> chosen = index is { } position
            ? [.. listed.Skip(position).Take(position < 0 ? 0 : 1)]
            : [.. listed.OrderBy(device => device.Kind).Take(count)];
        if (chosen.Count < count)
        {
            throw new InvalidOperationException($"{(index is { } i ? $"Device {i}" : $"{count} device(s)")} requested, but provider '{provider.Name}' lists {listed.Count} device(s): {string.Join("; ", listed)}.");
        }

        foreach (var device in chosen)
        {
            Console.Error.WriteLine($"device: {device}");
        }

        return chosen;
    }
}
