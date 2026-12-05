using Microsoft.Extensions.DependencyInjection;
using Sharplight.Cpu;
using Sharplight.Import.Onnx;
using Sharplight.Models;

namespace Sharplight.Bench.GraphStats;

/// <summary>
/// Node counts by IR op and compiled CPU kernel counts per model, with the graph optimizer off (as imported) and on (#1526).
/// <code>
/// GraphStats --zoo [--group zoo,ref,plain,local,torch,diffusers] [--out prefix] [--top 8] [--max-compile-gb 2] [--time 20]
/// GraphStats model.onnx other_dir ...        (".onnx" files import with default options, other paths through the ModelLoader)
/// GraphStats --merge before.json after.json  (markdown table of two runs)
/// </code>
/// </summary>
internal static class Program
{
    private static int Main(string[] args)
    {
        string? outPrefix = null;
        string[]? groups = null;
        bool zoo = false;
        int top = 8;
        double maxGb = 2;
        int batch = 1;
        int timedRuns = 0;
        var paths = new List<string>();
        string[]? merge = null;
        string[]? only = null;
        bool compare = false;
        string? dump = null;
        for (int i = 0; i < args.Length; i++)
        {
            switch (args[i])
            {
                case "--zoo":
                    zoo = true;
                    break;
                case "--group":
                    groups = args[++i].Split(',');
                    break;
                case "--out":
                    outPrefix = args[++i];
                    break;
                case "--top":
                    top = int.Parse(args[++i], System.Globalization.CultureInfo.InvariantCulture);
                    break;
                case "--batch":
                    batch = int.Parse(args[++i], System.Globalization.CultureInfo.InvariantCulture);
                    break;
                case "--max-compile-gb":
                    maxGb = double.Parse(args[++i], System.Globalization.CultureInfo.InvariantCulture);
                    break;
                case "--time":
                    timedRuns = int.Parse(args[++i], System.Globalization.CultureInfo.InvariantCulture);
                    break;
                case "--dump":
                    dump = args[++i];
                    break;
                case "--compare":
                    compare = true;
                    break;
                case "--only":
                    only = args[++i].Split(',');
                    break;
                case "--merge":
                    merge = [args[++i], args[++i]];
                    break;
                default:
                    paths.Add(args[i]);
                    break;
            }
        }

        if (merge is not null)
        {
            string table = Report.Merge(Report.FromJson(merge[0]), Report.FromJson(merge[1]));
            Console.Write(table);
            if (outPrefix is not null)
            {
                File.WriteAllText(outPrefix + ".md", table);
            }

            return 0;
        }

        var specs = new List<(ModelSpec Spec, string Path)>();
        if (zoo)
        {
            var config = ModelsConfig.Load(Path.Combine(AppContext.BaseDirectory, "models.json"));
            foreach (var spec in config.Models.Where(m => (groups is null || groups.Contains(m.Group)) && (only is null || only.Contains(m.Name))))
            {
                specs.Add((spec, config.Resolve(spec)));
            }
        }

        foreach (string path in paths)
        {
            string full = Path.GetFullPath(path);
            string name = Path.GetFileNameWithoutExtension(full.TrimEnd('/'));
            specs.Add((new ModelSpec { Name = name, Path = full, Importer = full.EndsWith(".onnx", StringComparison.OrdinalIgnoreCase) ? "onnx" : "auto", Group = "cli" }, full));
        }

        if (specs.Count == 0)
        {
            Console.Error.WriteLine("usage: GraphStats --zoo | <model path>... [--out prefix] [--group g,..] [--top n] [--batch n] [--max-compile-gb n] [--time runs] [--only name,..] [--compare] [--dump dir] | --merge before.json after.json");
            return 2;
        }

        using var services = SharplightDefaults.CreateServiceProvider();
        var provider = new CpuProvider(new CpuProviderOptions(), new OnnxImageDecoder());
        using var cpu = provider.OpenDevice(provider.GetDevices()[0]);
        var measurer = new GraphMeasurer(services.GetRequiredService<ModelLoader>(), cpu, batch, maxGb, timedRuns, compare, dump);
        var rows = new List<ModelStats>();
        var missing = new List<string>();
        foreach (var (spec, path) in specs)
        {
            if (!File.Exists(path) && !Directory.Exists(path))
            {
                missing.Add(spec.Name);
                continue;
            }

            Console.Error.WriteLine($"[{spec.Name}] {path}");
            try
            {
                rows.Add(measurer.Measure(spec, path));
            }
            catch (Exception e)
            {
                rows.Add(new ModelStats { Name = spec.Name, Path = spec.Path, Group = spec.Group, Skipped = GraphMeasurer.FirstLine(e) });
                Console.Error.WriteLine("  skipped: " + GraphMeasurer.FirstLine(e));
            }

            GC.Collect();
        }

        string markdown = Report.Markdown(rows, top) + (missing.Count > 0 ? $"\nNot present on this machine ({missing.Count}): {string.Join(", ", missing)}\n" : "");
        Console.Write(markdown);
        if (outPrefix is not null)
        {
            File.WriteAllText(outPrefix + ".tsv", Report.Tsv(rows, top));
            File.WriteAllText(outPrefix + ".md", markdown);
            File.WriteAllText(outPrefix + ".json", Report.ToJson(rows));
        }

        return 0;
    }
}
