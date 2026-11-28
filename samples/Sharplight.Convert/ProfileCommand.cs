using System.CommandLine;
using Sharplight.Runtime;
using Sharplight.Samples;

namespace Sharplight.Convert;

/// <summary>
/// <c>profile --device provider:index [-o file] [--disable-features]</c>: exports what code generation for a device depends on
/// (a <see cref="DeviceProfile"/>) as JSON, for <c>precompile --profile</c> on machines without that device;
/// <c>profile --known provider:model [--driver] [--optional-features] [--disable-features]</c> builds the profile of a device model the
/// provider knows without having it (<see cref="IKnownDeviceCatalog"/>); <c>profile --list</c> lists the shipped profiles and the known
/// models, <c>profile --show name</c> prints a shipped one.
/// </summary>
internal sealed class ProfileCommand
{
    private readonly SampleRuntime _runtime;

    private readonly Option<string?> _device = new("--device")
    {
        Description = "Device to export, as provider:index (e.g. vulkan:0).",
        HelpName = "provider:index",
    };

    private readonly Option<string?> _output = new("--output", "-o")
    {
        Description = "File to write the profile to (default: standard output).",
        HelpName = "file",
    };

    private readonly Option<string[]> _disable = OptionFactory.CommaSeparatedList("--disable-features",
        "Comma-separated device features the profile leaves out, as when the device is opened with --disable-features (e.g. matrix_f16,matrix_bf16).",
        "features");

    private readonly Option<string?> _known = new("--known")
    {
        Description = "Device model to build the profile of without having it, as provider:model (e.g. cuda:rtx-4090; see --list).",
        HelpName = "provider:model",
    };

    private readonly Option<string?> _driver = new("--driver")
    {
        Description = "With --known: driver version of the target machine in the provider's notation (CUDA: e.g. 13.2; default: the oldest supported).",
        HelpName = "version",
    };

    private readonly Option<string[]> _optional = OptionFactory.CommaSeparatedList("--optional-features",
        "With --known: optional features the target machine has installed (CUDA: library_gemm when cuBLASLt is installed).", "features");

    private readonly Option<bool> _list = new("--list") { Description = "List the well-known profiles that ship with this tool and the known device models of the providers." };

    private readonly Option<string?> _show = new("--show")
    {
        Description = "Print a well-known profile.",
        HelpName = "name",
    };

    public ProfileCommand(SampleRuntime runtime)
    {
        _runtime = runtime;
        _device.Validators.Add(result =>
        {
            if (!DeviceSpec.TryParse(result.GetValueOrDefault<string>() ?? "", out _))
            {
                result.AddError("--device expects provider:index, e.g. vulkan:0.");
            }
        });
    }

    public Command Build()
    {
        var command = new Command("profile", "Exports a device profile (what kernel code generation depends on) for offline precompilation, builds one for a known device model, or lists the shipped profiles and known models.");
        command.Options.Add(_device);
        command.Options.Add(_output);
        command.Options.Add(_disable);
        command.Options.Add(_known);
        command.Options.Add(_driver);
        command.Options.Add(_optional);
        command.Options.Add(_list);
        command.Options.Add(_show);
        command.Validators.Add(result =>
        {
            int modes = (result.GetValue(_device) is null ? 0 : 1) + (result.GetValue(_known) is null ? 0 : 1) + (result.GetValue(_list) ? 1 : 0)
                + (result.GetValue(_show) is null ? 0 : 1);
            if (modes != 1)
            {
                result.AddError("Give exactly one of --device, --known, --list or --show.");
            }

            if (result.GetValue(_known) is null && (result.GetValue(_driver) is not null || result.GetValue(_optional) is { Length: > 0 }))
            {
                result.AddError("--driver and --optional-features need --known.");
            }
        });
        command.SetAction(CommandRunner.Guard((parseResult, _) =>
        {
            Run(parseResult);
            return Task.FromResult(ExitCodes.Success);
        }));
        return command;
    }

    private void Run(ParseResult parseResult)
    {
        if (parseResult.GetValue(_list))
        {
            foreach (var name in WellKnownProfiles.Names)
            {
                Console.WriteLine($"{name}: {WellKnownProfiles.Get(name)}");
            }

            foreach (var known in _runtime.Providers.KnownDevices())
            {
                string optional = known.OptionalFeatures.Count == 0 ? "" : $"; optional: {string.Join(",", known.OptionalFeatures)}";
                Console.WriteLine($"{known.QualifiedId}: {known.Name} ({known.Description}{optional})");
            }

            return;
        }

        var profile = parseResult.GetValue(_show) is { } shown ? WellKnownProfiles.Get(shown)
            : parseResult.GetValue(_known) is { } knownId ? CreateKnown(parseResult, knownId)
            : Export(parseResult);
        if (parseResult.GetValue(_output) is { } path)
        {
            File.WriteAllText(path, profile.ToJson() + Environment.NewLine);
            Console.Error.WriteLine($"Wrote {profile} to {path}");
        }
        else
        {
            Console.WriteLine(profile.ToJson());
        }
    }

    private DeviceProfile CreateKnown(ParseResult parseResult, string qualifiedId)
    {
        var options = new KnownDeviceOptions { Driver = parseResult.GetValue(_driver) };
        foreach (var feature in parseResult.GetValue(_optional) ?? [])
        {
            options.OptionalFeatures.Add(feature);
        }

        foreach (var feature in parseResult.GetValue(_disable) ?? [])
        {
            options.DisabledFeatures.Add(feature);
        }

        return WellKnownProfiles.CreateKnown(qualifiedId, options, _runtime.Providers);
    }

    private DeviceProfile Export(ParseResult parseResult)
    {
        DeviceSpec.TryParse(parseResult.GetValue(_device)!, out var spec);
        var options = new DeviceOptions();
        foreach (var feature in parseResult.GetValue(_disable) ?? [])
        {
            options.DisabledFeatures.Add(feature);
        }

        using var device = new DeviceOpener(_runtime.Providers).Open(spec, options);
        return device.CreateProfile()
            ?? throw new SampleException($"Provider '{spec.Provider}' cannot compile offline, so its devices have no profile.", ExitCodes.InvalidInput);
    }
}
