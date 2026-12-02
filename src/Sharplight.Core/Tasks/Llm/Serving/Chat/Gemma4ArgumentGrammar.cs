using System.Text.Json;
using Sharplight.Llm.Structured;

namespace Sharplight.Llm.Serving.Chat;

/// <summary>
/// Grammar of tool-call arguments in Gemma 4's value notation (<see cref="Gemma4Values"/>, #703), constrained by a tool's JSON
/// parameter schema the way llama.cpp's <c>gemma4_schema_parser</c> does: object members in the template's order (sorted by
/// lower-case name), required / optional members, typed values, enums, <c>anyOf</c> / <c>oneOf</c>, local <c>$ref</c>s and
/// array items. Other constructs (bounds, patterns) accept any value of the type. Keys are written bare where the template
/// writes them bare, others between <c>&lt;|"|&gt;</c> delimiters.
/// </summary>
internal sealed class Gemma4ArgumentGrammar
{
    private const string Value = "gemma4-value";
    private const string Dict = "gemma4-dict";
    private const string Array = "gemma4-array";
    private const string String = "gemma4-string";
    private const string KeyValue = "gemma4-dict-kv";

    private readonly GrammarBuilder _builder;

    /// <summary>Defines the generic Gemma 4 value rules in <paramref name="builder"/> (once; JSON's common rules must be defined).</summary>
    public Gemma4ArgumentGrammar(GrammarBuilder builder)
    {
        _builder = builder;
        JsonSchemaCompiler.DefineCommonRules(builder);
        if (builder.Contains(Value))
        {
            return;
        }

        var ws = JsonSchemaCompiler.Whitespace();
        var lit = GrammarExpr.Literal;
        builder.Add(String, GrammarExpr.Seq(lit(Gemma4Values.Quote), builder.Until(Gemma4Values.Quote)));
        // Keys are bare in the template; the model occasionally delimits them.
        var bareKey = GrammarExpr.Plus(GrammarExpr.Bytes(KeyBytes()));
        var key = GrammarExpr.Choice(GrammarExpr.Ref(String), bareKey);
        builder.Add(KeyValue, GrammarExpr.Seq(key, lit(":"), ws, GrammarExpr.Ref(Value)));
        var member = GrammarExpr.Ref(KeyValue);
        builder.Add(Dict, GrammarExpr.Seq(lit("{"), ws,
            GrammarExpr.Optional(GrammarExpr.Seq(member, GrammarExpr.Star(GrammarExpr.Seq(lit(","), ws, member)), ws)), lit("}")));
        builder.Add(Array, ArrayOf(GrammarExpr.Ref(Value)));
        builder.Add(Value, GrammarExpr.Choice(
            GrammarExpr.Ref(String), GrammarExpr.Ref(Dict), GrammarExpr.Ref(Array), JsonSchemaCompiler.Number(),
            lit("true"), lit("false"), lit("null")));
    }

    /// <summary>The arguments object of a tool with parameter schema <paramref name="parametersJson"/> (any object when null or empty).</summary>
    /// <exception cref="JsonException">The schema is not JSON.</exception>
    public GrammarExpr Arguments(string? parametersJson)
    {
        if (string.IsNullOrWhiteSpace(parametersJson))
        {
            return GrammarExpr.Ref(Dict);
        }

        using var doc = JsonDocument.Parse(parametersJson);
        var root = doc.RootElement;
        var schema = new Schema(this, root, _builder.NewName("gemma4-args"));
        var resolved = schema.Resolve(root);
        bool isObject = resolved.ValueKind == JsonValueKind.Object
            && ((resolved.TryGetProperty("type", out var t) && t.ValueKind == JsonValueKind.String && t.GetString() == "object")
                || resolved.TryGetProperty("properties", out _));
        return isObject ? schema.Object(resolved) : GrammarExpr.Ref(Dict);
    }

    /// <summary>Bytes of a bare key: anything but the delimiters around it, quotes, the string delimiter's <c>&lt;</c> and whitespace.</summary>
    private static ByteSet KeyBytes()
    {
        ByteSet set = default;
        for (int b = 0x21; b < 256; b++)
        {
            if (b is not (':' or '{' or '}' or '[' or ']' or ',' or '<' or '"' or '\'') && b != 0x7f)
            {
                set = set.Union(ByteSet.Of((byte)b));
            }
        }

        return set;
    }

    private static GrammarExpr ArrayOf(GrammarExpr item)
    {
        var ws = JsonSchemaCompiler.Whitespace();
        var lit = GrammarExpr.Literal;
        return GrammarExpr.Seq(lit("["), ws,
            GrammarExpr.Optional(GrammarExpr.Seq(item, GrammarExpr.Star(GrammarExpr.Seq(lit(","), ws, item)), ws)), lit("]"));
    }

    /// <summary>True when the template writes <paramref name="key"/> bare and a reader finds its end (an identifier).</summary>
    private static bool IsIdentifier(string key)
        => key.Length > 0 && !char.IsAsciiDigit(key[0]) && key.All(c => char.IsAsciiLetterOrDigit(c) || c == '_');

    /// <summary>One parameter schema's rules (its <c>$ref</c>s are local to it).</summary>
    private sealed class Schema(Gemma4ArgumentGrammar owner, JsonElement root, string prefix)
    {
        private const int MaxDepth = 32;
        private int _rules;
        private int _depth;

        public JsonElement Resolve(JsonElement schema)
        {
            for (int hops = 0; hops < MaxDepth && schema.ValueKind == JsonValueKind.Object && schema.TryGetProperty("$ref", out var r)
                && r.GetString() is { } reference && reference.StartsWith('#'); hops++)
            {
                if (Target(reference) is not { } target)
                {
                    break;
                }

                schema = target;
            }

            return schema;
        }

        private JsonElement? Target(string reference)
        {
            var target = root;
            foreach (string part in reference[1..].Split('/', StringSplitOptions.RemoveEmptyEntries))
            {
                string key = Uri.UnescapeDataString(part).Replace("~1", "/").Replace("~0", "~");
                if (target.ValueKind != JsonValueKind.Object || !target.TryGetProperty(key, out target))
                {
                    return null;
                }
            }

            return target;
        }

        public GrammarExpr Compile(JsonElement schema)
        {
            if (schema.ValueKind != JsonValueKind.Object || _depth > MaxDepth)
            {
                return GrammarExpr.Ref(Value);
            }

            _depth++;
            try
            {
                var expr = CompileObjectSchema(schema);
                if (schema.TryGetProperty("nullable", out var nullable) && nullable.ValueKind == JsonValueKind.True)
                {
                    expr = GrammarExpr.Choice(expr, GrammarExpr.Literal("null"));
                }

                return expr;
            }
            finally
            {
                _depth--;
            }
        }

        private GrammarExpr CompileObjectSchema(JsonElement schema)
        {
            if (schema.TryGetProperty("$ref", out var r) && r.GetString() is { } reference)
            {
                return Reference(reference);
            }

            if (schema.TryGetProperty("const", out var constant))
            {
                return Literal(constant);
            }

            if (schema.TryGetProperty("enum", out var values) && values.ValueKind == JsonValueKind.Array && values.GetArrayLength() > 0)
            {
                return GrammarExpr.Choice(values.EnumerateArray().Select(Literal));
            }

            foreach (string combinator in (ReadOnlySpan<string>)["anyOf", "oneOf"])
            {
                if (schema.TryGetProperty(combinator, out var options) && options.ValueKind == JsonValueKind.Array && options.GetArrayLength() > 0)
                {
                    return GrammarExpr.Choice(options.EnumerateArray().Select(Compile));
                }
            }

            if (schema.TryGetProperty("allOf", out var all) && all.ValueKind == JsonValueKind.Array && all.GetArrayLength() == 1)
            {
                return Compile(all[0]);
            }

            if (schema.TryGetProperty("type", out var type))
            {
                if (type.ValueKind == JsonValueKind.Array)
                {
                    return GrammarExpr.Choice(type.EnumerateArray().Select(t => Type(t.GetString() ?? "", schema)));
                }

                return Type(type.GetString() ?? "", schema);
            }

            if (schema.TryGetProperty("properties", out _))
            {
                return Object(schema);
            }

            if (schema.TryGetProperty("items", out _))
            {
                return Type("array", schema);
            }

            return GrammarExpr.Ref(Value);
        }

        /// <summary>A constant in Gemma 4 notation (strings between delimiters, objects with sorted bare keys).</summary>
        private static GrammarExpr Literal(JsonElement value) => GrammarExpr.Literal(Gemma4Values.FromJson(value));

        private GrammarExpr Type(string type, JsonElement schema) => type switch
        {
            "object" => Object(schema),
            "array" => schema.TryGetProperty("items", out var items) && items.ValueKind == JsonValueKind.Object
                ? ArrayOf(Compile(items)) : GrammarExpr.Ref(Array),
            "string" => GrammarExpr.Ref(String),
            "integer" => JsonSchemaCompiler.Integer(),
            "number" => JsonSchemaCompiler.Number(),
            "boolean" => GrammarExpr.Choice(GrammarExpr.Literal("true"), GrammarExpr.Literal("false")),
            "null" => GrammarExpr.Literal("null"),
            _ => GrammarExpr.Ref(Value),
        };

        private GrammarExpr Reference(string reference)
        {
            if (!reference.StartsWith('#') || Target(reference) is not { } target)
            {
                return GrammarExpr.Ref(Value);
            }

            string name = $"{prefix}-ref:{reference}";
            if (!owner._builder.Contains(name))
            {
                owner._builder.Add(name, GrammarExpr.Empty);   // placeholder: lets recursive schemas refer to themselves
                owner._builder.Add(name, Compile(target));
            }

            return GrammarExpr.Ref(name);
        }

        /// <summary>
        /// An object whose members come in the template's order (by lower-case name). Optional members make the comma placement depend
        /// on whether a member was already written, so the tail after member i exists in two variants (first / not first), each a rule.
        /// </summary>
        public GrammarExpr Object(JsonElement schema)
        {
            var ws = JsonSchemaCompiler.Whitespace();
            var lit = GrammarExpr.Literal;
            var properties = schema.TryGetProperty("properties", out var props) && props.ValueKind == JsonValueKind.Object
                ? props.EnumerateObject().OrderBy(p => p.Name.ToLowerInvariant(), StringComparer.Ordinal).ToList()
                : [];
            bool additional = schema.TryGetProperty("additionalProperties", out var extra) && extra.ValueKind is JsonValueKind.True or JsonValueKind.Object;
            if (properties.Count == 0)
            {
                bool closed = extra.ValueKind == JsonValueKind.False;
                return closed ? GrammarExpr.Seq(lit("{"), ws, lit("}")) : GrammarExpr.Ref(Dict);
            }

            var required = new HashSet<string>(StringComparer.Ordinal);
            if (schema.TryGetProperty("required", out var req) && req.ValueKind == JsonValueKind.Array)
            {
                required.UnionWith(req.EnumerateArray().Select(r => r.GetString() ?? ""));
            }

            var separator = GrammarExpr.Seq(lit(","), ws);
            var members = properties.Select(p => GrammarExpr.Seq(
                lit(IsIdentifier(p.Name) ? p.Name : Gemma4Values.Quote + p.Name + Gemma4Values.Quote), lit(":"), ws, Compile(p.Value))).ToArray();
            // Extra members (additionalProperties) may follow the declared ones.
            var extras = additional ? GrammarExpr.Star(GrammarExpr.Seq(separator, GrammarExpr.Ref(KeyValue))) : GrammarExpr.Empty;
            int n = members.Length;
            string name = $"{prefix}-obj{_rules++}";
            GrammarExpr Tail(int i, bool first) => i == n ? (first ? GrammarExpr.Empty : extras) : GrammarExpr.Ref($"{name}-{i}{(first ? "f" : "")}");
            for (int i = n - 1; i >= 0; i--)
            {
                foreach (bool first in (ReadOnlySpan<bool>)[true, false])
                {
                    var take = GrammarExpr.Seq(first ? GrammarExpr.Empty : separator, members[i], Tail(i + 1, false));
                    var body = required.Contains(properties[i].Name) ? take : GrammarExpr.Choice(take, Tail(i + 1, first));
                    owner._builder.Add($"{name}-{i}{(first ? "f" : "")}", body);
                }
            }

            return GrammarExpr.Seq(lit("{"), ws, Tail(0, true), ws, lit("}"));
        }
    }
}
