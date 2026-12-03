namespace Sharplight.Studio.Models;

/// <summary>One third-party component Studio ships or is built on, as the About section of the settings credits it.</summary>
/// <param name="Name">The component's name.</param>
/// <param name="Usage">What Studio uses it for.</param>
/// <param name="License">The license (SPDX expression where there is one).</param>
/// <param name="Url">The project's home page.</param>
/// <param name="Packages">The NuGet package ids that bring it in (empty for native libraries Sharplight builds itself, the runtime and the font).</param>
internal sealed record ThirdPartyCredit(string Name, string Usage, string License, string Url, params string[] Packages);
