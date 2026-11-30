using System.Text.Json;

namespace Sharplight.Import.HuggingFace;

/// <summary>
/// One weight config of a torchao checkpoint (<c>quantization_config.quant_type</c>, serialized as <c>{"_type", "_version", "_data"}</c>).
/// </summary>
/// <param name="Type">The config class, e.g. <c>Int4WeightOnlyConfig</c> (the JSON text of an entry that is not a config).</param>
/// <param name="Version">The config version (<c>_version</c>, 2 when absent).</param>
/// <param name="Data">The fields of the config (<c>_data</c>), or an undefined element.</param>
internal sealed record HfTorchAoConfig(string Type, int Version, JsonElement Data)
{
    /// <summary>
    /// The weight configs of <paramref name="settings"/>: those of <c>quant_type</c>, with name-to-config maps (<c>FqnToConfig</c>,
    /// <c>ModuleFqnToConfig</c>; entries without a config are not quantized) and the base config of an <c>AWQConfig</c> resolved.
    /// </summary>
    /// <param name="settings">The <c>quantization_config</c> object.</param>
    public static List<HfTorchAoConfig> All(JsonElement settings)
    {
        var configs = new List<HfTorchAoConfig>();
        if (settings.TryGetProperty("quant_type", out var quantType) && quantType.ValueKind == JsonValueKind.Object)
        {
            foreach (var entry in quantType.EnumerateObject())
            {
                Add(entry.Value, configs);
            }
        }

        return configs;
    }

    /// <summary>The config class, with the packing format when that is not the one the config's tensors are read in.</summary>
    public string Name => Packing is { } packing && !IsRead ? $"{Type} {packing}" : Type;

    /// <summary>Whether <see cref="HfTorchAoLayouts"/> reads the tensors the config produces (float8 ones go through <see cref="HfFp8Weights"/>).</summary>
    public bool IsRead => Type switch
    {
        "Int8WeightOnlyConfig" or "Int8DynamicActivationInt8WeightConfig" or "Float8WeightOnlyConfig" or "Float8DynamicActivationFloat8WeightConfig" => true,

        // Packed for CPUs (Int4OpaqueTensor); torchao 0.18 renamed the config.
        "Int4WeightOnlyOpaqueTensorConfig" or "PrototypeInt4WeightOnlyConfig" => true,

        // Version 1 configs produced AffineQuantizedTensor pickles.
        "Int4WeightOnlyConfig" => Version >= 2 && Packing is null or "plain" or "tile_packed_to_4d"
            && HfPackedBits.Int(Data, "int4_tile_packed_ntile", 8) == 8,
        "IntxWeightOnlyConfig" or "Int8DynamicActivationIntxWeightConfig" => Version >= 2 && Packing is null or "unpacked_to_int8",

        // The default packing format is preshuffled, which torchao cannot save as safetensors.
        "Float8DynamicActivationInt4WeightConfig" => Packing == "plain",
        _ => false,
    };

    /// <summary>The packing format in lower case (an enum by name or its string value), or null.</summary>
    private string? Packing
    {
        get
        {
            foreach (string key in (string[])["int4_packing_format", "intx_packing_format"])
            {
                if (Data.ValueKind == JsonValueKind.Object && Data.TryGetProperty(key, out var value))
                {
                    return (value.ValueKind == JsonValueKind.String ? value.GetString() : HfPackedBits.String(value, "_data"))?.ToLowerInvariant();
                }
            }

            return null;
        }
    }

    private static void Add(JsonElement config, List<HfTorchAoConfig> configs)
    {
        if (HfPackedBits.String(config, "_type") is not { } type)
        {
            configs.Add(new HfTorchAoConfig(config.ToString(), 2, default));
            return;
        }

        config.TryGetProperty("_data", out var data);
        if (type is "FqnToConfig" or "ModuleFqnToConfig" && data.ValueKind == JsonValueKind.Object
            && (data.TryGetProperty("fqn_to_config", out var map) || data.TryGetProperty("module_fqn_to_config", out map))
            && map.ValueKind == JsonValueKind.Object)
        {
            foreach (var entry in map.EnumerateObject().Where(e => e.Value.ValueKind != JsonValueKind.Null))
            {
                Add(entry.Value, configs);
            }
        }
        else if (type == "AWQConfig" && data.ValueKind == JsonValueKind.Object && data.TryGetProperty("base_config", out var baseConfig))
        {
            Add(baseConfig, configs);
        }
        else
        {
            configs.Add(new HfTorchAoConfig(type, HfPackedBits.Int(config, "_version", 2), data));
        }
    }
}
