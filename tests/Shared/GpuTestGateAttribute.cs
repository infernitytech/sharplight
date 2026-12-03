using System.Reflection;
using Xunit.v3;

namespace Sharplight.Tests;

/// <summary>
/// Lets one test at a time use the GPU under test while the CPU tests keep running in parallel. xunit runs several test classes at
/// once, and every GPU test loads its model onto the same device. A 24 GB card does not hold four GPU models at once (Voxtral, Whisper,
/// Parakeet and GigaAM together reached 21.7 GB of Sharplight device memory on the RTX 4090). Later cases then failed with "no room",
/// although each of them passes alone (#1286).
/// <para>
/// The device accessor of the suite (e.g. <c>SpeechEnvironment.Device</c>, the Vision <c>Env.Vulkan</c>) calls <see cref="Enter"/>.
/// The first call of a test waits until no other test holds the GPU. The gate is released when the test ends: apply this attribute to
/// the assembly (<c>[assembly: GpuTestGate]</c>). Calls outside a running test (discovery, class fixtures) are not gated. The holder
/// is the test, not the thread, so a test's own worker threads pass through.
/// </para>
/// </summary>
[AttributeUsage(AttributeTargets.Assembly | AttributeTargets.Class | AttributeTargets.Method)]
internal sealed class GpuTestGateAttribute : BeforeAfterTestAttribute
{
    // Monitor.Wait / PulseAll need a plain object (System.Threading.Lock has no condition wait).
    private static readonly object s_lock = new();
    private static string? s_holder;

    /// <summary>
    /// Waits until the current test may use the GPU, and holds the GPU for it until it ends. Returns at once outside a running test or
    /// when the test already holds the GPU.
    /// </summary>
    public static void Enter()
    {
        if (Xunit.TestContext.Current.Test?.UniqueID is not { } test)
        {
            return;
        }

        lock (s_lock)
        {
            while (s_holder is not null && s_holder != test)
            {
                Monitor.Wait(s_lock);
            }

            s_holder = test;
        }
    }

    /// <inheritdoc />
    public override void After(MethodInfo methodUnderTest, IXunitTest test)
    {
        lock (s_lock)
        {
            if (s_holder == test.UniqueID)
            {
                s_holder = null;
                Monitor.PulseAll(s_lock);
            }
        }
    }
}
