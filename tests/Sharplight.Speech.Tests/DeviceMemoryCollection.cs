using Xunit;

namespace Sharplight.Speech.Tests;

/// <summary>
/// <see cref="SpeechMemoryTests"/> measures what the GPU under test holds before and after a load (<c>IComputeDevice.GetMemoryInfo</c>, a
/// device-wide figure that the other collections' models would move), so it runs apart from them.
/// </summary>
[CollectionDefinition(Name, DisableParallelization = true)]
public sealed class DeviceMemoryCollection
{
    /// <summary>The collection name.</summary>
    public const string Name = "Device memory";
}
