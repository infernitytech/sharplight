using Microsoft.Extensions.DependencyInjection;
using Sharplight.Cpu;
using Sharplight.Package;
using Sharplight.Runtime;
using Sharplight.WebGpu;
using Sharplight.WebGpuBrowser;

// Host side of the WebGPU browser check (#2130, tools/webgpu-browser/run.sh).
//   prepare MODEL.gguf PROFILE.json OUT.slm   converts the model to a package and precompiles it for the browser's WebGPU device profile
//                                             (WGSL for its code target; the browser has no shader compiler)
//   reference MODEL TOKENS [LOGITS]           the greedy tokens of the browser check on the CPU provider; LOGITS: also writes their
//                                             teacher-forced logits there (WebGpuBrowserCheck.TeacherForcedLogitsAsync)
//   compare CPU.txt CPU.bin WEB.txt WEB.bin   checks the browser's tokens and teacher-forced logits (of the CPU's tokens) against the
//                                             CPU's as WebGpuLlmTests does: logits within 1.0 per step, tokens equal except at a near tie (0.1)
if (args.Length >= 4 && args[0] == "prepare")
{
    await using var services = new ServiceCollection().AddSharplightTasks().AddGgufImporter().AddSharplightArchitectures().BuildServiceProvider();
    var tools = services.GetRequiredService<PackageTools>();
    tools.Convert(args[1], args[3]);
    var profile = DeviceProfile.Load(args[2]);
    using var provider = new WebGpuProvider();
    var result = await tools.PrecompileAsync(args[3], [PrecompileTarget.Profile(provider, profile)], new PrecompileOptions
    {
        ContextLength = WebGpuBrowserCheck.ContextLength,
        BatchTokens = WebGpuBrowserCheck.BatchTokens,
    });
    foreach (var skipped in result.Skipped)
    {
        Console.Error.WriteLine($"webgpu-browser: skipped {skipped}");
    }

    Console.WriteLine($"webgpu-browser: precompiled {Path.GetFileName(args[3])} for {profile.CodeTarget} in {result.Elapsed.TotalSeconds:F1} s: " +
        $"{result.StoredSets.Count} set(s), {result.StoredBytes / 1024} KiB, package {result.PackageBytes / (1024 * 1024)} MiB");
    return result.Skipped.Count == 0 && result.StoredSets.Count + result.UnchangedSets.Count > 0 ? 0 : 1;
}

if (args.Length >= 3 && args[0] == "reference")
{
    int tokens = int.Parse(args[2], System.Globalization.CultureInfo.InvariantCulture);
    static void Cpu(IServiceCollection services) => services.AddGgufImporter().AddCpuProvider();
    int[] ids = await WebGpuBrowserCheck.GenerateAsync(Cpu, OpenCpu, args[1], tokens);
    if (args.Length >= 4)
    {
        WebGpuBrowserCheck.WriteLogits(args[3], await WebGpuBrowserCheck.TeacherForcedLogitsAsync(Cpu, OpenCpu, args[1], ids));
    }

    return ids.Length == tokens ? 0 : 1;
}

if (args.Length >= 5 && args[0] == "compare")
{
    // WebGpuLlmTests' checks: logits within 1.0 at every step, the CPU's token at most 0.1 below WebGPU's top, and at the first different
    // token WebGPU's at most 0.1 below the CPU's on the CPU.
    const float tolerance = 1.0f, nearTie = 0.1f;
    int[] cpu = ReadIds(args[1]), web = ReadIds(args[3]);
    float[][] cpuLogits = WebGpuBrowserCheck.ReadLogits(args[2]), webLogits = WebGpuBrowserCheck.ReadLogits(args[4]);
    bool pass = cpuLogits.Length == cpu.Length && webLogits.Length == cpu.Length && web.Length == cpu.Length;
    float worst = 0;
    for (int step = 0; step < Math.Min(cpuLogits.Length, webLogits.Length); step++)
    {
        float[] x = cpuLogits[step], y = webLogits[step];
        float difference = 0;
        for (int i = 0; i < x.Length; i++)
        {
            difference = Math.Max(difference, Math.Abs(x[i] - y[i]));
        }

        worst = Math.Max(worst, difference);
        int top = Top(y), token = cpu[step];
        float behind = y[top] - y[token];
        string onWeb = top == token ? FormattableString.Invariant($"top, {Margin(y, token):F3} above the next") : FormattableString.Invariant($"{behind:F3} below {top}");
        Console.WriteLine(FormattableString.Invariant(
            $"webgpu-browser: step {step}: logits differ by up to {difference:F3}; CPU token {token} is {Margin(x, token):F3} above the next on the CPU, {onWeb} on WebGPU"));
        pass &= difference <= tolerance && behind <= nearTie;
    }

    int same = cpu.AsSpan().CommonPrefixLength(web);
    if (same < Math.Min(cpu.Length, web.Length) && same < cpuLogits.Length)
    {
        float behind = cpuLogits[same][cpu[same]] - cpuLogits[same][web[same]];
        Console.WriteLine(FormattableString.Invariant($"webgpu-browser: first different token at step {same}: WebGPU's {web[same]} is {behind:F3} below the CPU's {cpu[same]} on the CPU"));
        pass &= behind <= nearTie;
    }

    Console.WriteLine(FormattableString.Invariant($"webgpu-browser: compare {(pass ? "pass" : "FAIL")} (logits within {worst:F3}, tolerance {tolerance}; near tie {nearTie})"));
    return pass ? 0 : 1;
}

Console.Error.WriteLine("usage: prepare MODEL.gguf PROFILE.json OUT.slm | reference MODEL TOKENS [LOGITS] | compare CPU.txt CPU.bin WEB.txt WEB.bin");
return 2;

static IComputeDevice OpenCpu(ExecutionProviderCatalog providers)
{
    if (!providers.TryFind(CpuProvider.ProviderName, out var provider))
    {
        throw new InvalidOperationException("The CPU provider is not registered.");
    }

    return provider.OpenDevice(provider.GetDevices()[0]);
}

static int[] ReadIds(string path)
{
    string line = File.ReadLines(path).Last(l => l.StartsWith("webgpu-browser: ids:", StringComparison.Ordinal));
    return [.. line["webgpu-browser: ids:".Length..].Split(' ', StringSplitOptions.RemoveEmptyEntries).Select(t => int.Parse(t, System.Globalization.CultureInfo.InvariantCulture))];
}

static int Top(float[] logits) => logits.AsSpan().IndexOf(logits.Max());

// How far the token's logit is above the best other token's (negative: below).
static float Margin(float[] logits, int token)
{
    float other = float.NegativeInfinity;
    for (int i = 0; i < logits.Length; i++)
    {
        if (i != token)
        {
            other = Math.Max(other, logits[i]);
        }
    }

    return logits[token] - other;
}
