using Sharplight.Testing;

[assembly: AssemblyFixture(typeof(Sharplight.Metal.Tests.MetalGpuLockFixture))]

namespace Sharplight.Metal.Tests;

/// <summary>
/// Takes the machine-wide GPU lock (#1898, <see cref="GpuLock"/>) before the suite's first test: nearly every test of this suite opens a Metal
/// device of its own, so the suite holds the lock for its whole run instead of each test asking for it.
/// </summary>
public sealed class MetalGpuLockFixture
{
    /// <summary>Waits for the lock; the process keeps it until it exits.</summary>
    public MetalGpuLockFixture() => GpuLock.Acquire();
}
