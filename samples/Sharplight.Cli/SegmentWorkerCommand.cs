using System.CommandLine;
using Sharplight.Cpu;
using Sharplight.Distributed.Transport;
using Sharplight.Distributed.Worker;
using Sharplight.Runtime;
using Sharplight.Samples;
using Sharplight.Samples.Hub;

namespace Sharplight.Cli;

/// <summary>
/// <c>segment-worker &lt;model&gt;</c>: serves the layers of a model to coordinators on other machines (multi-node pipeline parallel
/// inference, docs/multinode.md) until interrupted.
/// </summary>
internal sealed class SegmentWorkerCommand(StoreOptionSet store, SampleRuntime sampleRuntime)
{
    private readonly Argument<string> _model = new("model")
    {
        Description = "This node's copy of the model the coordinator runs: a .slm package, a .gguf file, a checkpoint directory or a stored model.",
    };

    private readonly RuntimeOptionSet _runtime = new();
    private readonly PullOptionSet _pull = new(explicitPull: false);

    private readonly Option<SegmentEndpoint> _listen = new("--listen")
    {
        HelpName = "host:port",
        Description = "Address to listen on (0.0.0.0:7070 for every interface; port 0 picks a free one).",
        DefaultValueFactory = _ => new SegmentEndpoint("0.0.0.0", 7070),
        CustomParser = result => ParseEndpoint(result)!,
    };

    private readonly Option<SegmentEndpoint?> _advertise = new("--advertise")
    {
        HelpName = "host:port",
        Description = "Address the neighbouring workers use to reach this one, when it differs from the address the coordinator connects to.",
        CustomParser = ParseEndpoint,
    };

    private readonly Option<string?> _transport = new("--transport")
    {
        HelpName = "tcp|rdma|rdma-or-tcp",
        Description = "How coordinators and neighbours reach this worker: tcp (default, or SHARPLIGHT_SEGMENT_TRANSPORT), rdma (InfiniBand / RoCE verbs; "
            + "the device from SHARPLIGHT_RDMA_DEVICE or the first active one) or rdma-or-tcp (falls back to TCP where an end has no RDMA device).",
    };

    private readonly Option<int> _gpus = OptionFactory.Integer("--gpus",
        "Place this worker's segments over this many GPUs, starting at --device.", 1, minimum: 1, helpName: "count");

    private readonly Option<long?> _memory = OptionFactory.Size("--memory",
        "Memory this worker offers per device (K/M/G suffixes; default: what the device reports as available). Coordinators weight their split by it.");

    public Command Build()
    {
        var command = new Command("segment-worker", "Serves the layers of a model to coordinators on other machines (multi-node pipeline parallel inference): "
            + "loads only the layers placed here, keeps their KV cache, and exchanges boundary activations with its neighbours. Runs until interrupted.");
        command.Arguments.Add(_model);
        _runtime.AddTo(command);
        _pull.AddTo(command);
        command.Options.Add(_listen);
        command.Options.Add(_advertise);
        command.Options.Add(_transport);
        command.Options.Add(_gpus);
        command.Options.Add(_memory);
        command.SetAction(HubGuard.Guard(async (parseResult, cancellationToken) =>
        {
            var runtime = _runtime.Read(parseResult);
            using var hub = new HubContext(sampleRuntime, store.ReadRoot(parseResult));
            var pull = _pull.Read(parseResult, _ => null);
            var path = await new ModelResolver(hub, pull).ResolveAsync(parseResult.GetValue(_model)!, cancellationToken);
            return await RunAsync(path, runtime, parseResult, cancellationToken);
        }));
        return command;
    }

    private async Task<int> RunAsync(string path, RuntimeSettings runtime, ParseResult parseResult, CancellationToken cancellationToken)
    {
        var devices = OpenDevices(runtime, parseResult.GetValue(_gpus), parseResult.GetValue(_memory));
        var fallback = runtime.CpuOffload ? OpenCpu(runtime.Threads) : null;
        try
        {
            var model = sampleRuntime.Loader.Build(sampleRuntime.Loader.Open(path));
            using var worker = new SegmentWorker(model, new SegmentWorkerOptions
            {
                Listen = parseResult.GetValue(_listen)!,
                Advertise = parseResult.GetValue(_advertise),
                Transport = parseResult.GetValue(_transport) is { } transport ? SegmentTransports.Create(transport) : null,
                Devices = [.. devices],
                Fallback = fallback,
                Experts = CliModelLoader.Experts(runtime),
                Log = line => Console.Error.WriteLine($"[{DateTime.Now:HH:mm:ss}] {line}"),
            });
            worker.Start();
            Console.WriteLine($"listening on {worker.Endpoint}");
            try
            {
                await worker.Completion.WaitAsync(cancellationToken);
            }
            catch (OperationCanceledException)
            {
                Console.Error.WriteLine("segment worker stopping");
            }

            return ExitCodes.Success;
        }
        finally
        {
            foreach (var slot in devices)
            {
                slot.Device.Dispose();
            }

            fallback?.Device.Dispose();
        }
    }

    private List<DeviceSlot> OpenDevices(RuntimeSettings runtime, int gpus, long? memory)
    {
        var provider = sampleRuntime.SelectProvider(runtime);
        var options = new DeviceOptions { Threads = runtime.Threads };
        foreach (var feature in runtime.DisabledFeatures)
        {
            options.DisabledFeatures.Add(feature);
        }

        int count = provider is CpuProvider ? 1 : gpus;
        return [.. SampleRuntime.GetDevices(provider, runtime.DeviceIndex, count).Select(device => new DeviceSlot
        {
            Device = provider.OpenDevice(device, options),
            MemoryLimit = memory,
        })];
    }

    private static SegmentEndpoint? ParseEndpoint(System.CommandLine.Parsing.ArgumentResult result)
    {
        if (result.Tokens.Count == 0)
        {
            return null;
        }

        if (SegmentEndpoint.TryParse(result.Tokens[0].Value, out var endpoint))
        {
            return endpoint;
        }

        result.AddError($"'{result.Tokens[0].Value}' is not an endpoint (host:port or [ipv6]:port).");
        return null;
    }

    private static DeviceSlot OpenCpu(int? threads)
    {
        var cpu = new CpuProvider();
        return new DeviceSlot { Device = cpu.OpenDevice(cpu.GetDevices()[0], new DeviceOptions { Threads = threads }) };
    }
}
