using System.Text.Json.Nodes;
using Sharplight.Studio.Models;
using Sharplight.Studio.Services.CodingTools;
using Sharplight.Studio.Tests.Fakes;
using Sharplight.Studio.ViewModels.Settings;

namespace Sharplight.Studio.Tests;

/// <summary>
/// Settings &gt; Coding tools (#1003): Claude Code, Codex CLI and OpenCode settings files pointed at Studio's server and put back as they
/// were — always in a temporary home, never the real one.
/// </summary>
public sealed class CodingToolsTests : IDisposable
{
    private static readonly CodingToolEndpoint s_endpoint = new("http://127.0.0.1:8080", "", "qwen3-8b");

    private readonly TempDir _dir = new();

    public void Dispose() => _dir.Dispose();

    private string Home => _dir.File("home");

    private CodingToolsService Service(Func<string, string?>? variable = null)
        => new(_dir.File("data/coding-tools.json"), Home, variable ?? (_ => null), _ => false);

    private string Write(string relative, string text)
    {
        var path = Path.Combine(Home, relative);
        Directory.CreateDirectory(Path.GetDirectoryName(path)!);
        File.WriteAllText(path, text);
        return path;
    }

    [Fact]
    public void ClaudeCode_PointsAtTheServer_AndResetPutsTheFileBackAsItWas()
    {
        const string original = """
            {
              "model": "opus",
              "env": {
                "ANTHROPIC_API_KEY": "sk-user",
                "OTHER": "kept"
              },
              "permissions": { "allow": ["Bash(ls:*)"] }
            }
            """;
        var path = Write(".claude/settings.json", original);
        var service = Service();

        service.Connect("claude-code", s_endpoint with { ApiKey = "sk-studio" });

        var env = JsonNode.Parse(File.ReadAllText(path))!["env"]!;
        Assert.Equal("http://127.0.0.1:8080", (string?)env["ANTHROPIC_BASE_URL"]);
        Assert.Equal("sk-studio", (string?)env["ANTHROPIC_AUTH_TOKEN"]);
        Assert.Equal("qwen3-8b", (string?)env["ANTHROPIC_MODEL"]);
        Assert.Equal("qwen3-8b", (string?)env["ANTHROPIC_DEFAULT_HAIKU_MODEL"]);
        Assert.Null(env["ANTHROPIC_API_KEY"]);
        Assert.Equal("kept", (string?)env["OTHER"]);
        var reopened = Service();
        Assert.Equal("claude-code", Assert.Single(reopened.Tools, tool => reopened.ConnectionOf(tool.Id) is not null).Id);

        service.Reset("claude-code");

        Assert.True(JsonNode.DeepEquals(JsonNode.Parse(original), JsonNode.Parse(File.ReadAllText(path))));
        Assert.False(service.HasConnections);
        Assert.False(File.Exists(_dir.File("data/coding-tools.json")));
    }

    [Fact]
    public void ClaudeCode_WithoutAKey_SendsAPlaceholderToken_AndAFileStudioCreatedIsRemoved()
    {
        var service = Service();
        service.Connect("claude-code", s_endpoint);
        var path = Path.Combine(Home, ".claude", "settings.json");
        Assert.Equal("sharplight", (string?)JsonNode.Parse(File.ReadAllText(path))!["env"]!["ANTHROPIC_AUTH_TOKEN"]);

        service.Reset("claude-code");

        Assert.False(File.Exists(path));
    }

    [Fact]
    public void Reset_KeepsValuesTheUserChangedSince()
    {
        var path = Write(".claude/settings.json", """{"env":{"ANTHROPIC_MODEL":"sonnet"}}""");
        var service = Service();
        service.Connect("claude-code", s_endpoint);
        var json = JsonNode.Parse(File.ReadAllText(path))!;
        json["env"]!["ANTHROPIC_MODEL"] = "my-own";
        json["theme"] = "dark";
        File.WriteAllText(path, json.ToJsonString());

        service.Reset("claude-code");

        var after = JsonNode.Parse(File.ReadAllText(path))!;
        Assert.Equal("my-own", (string?)after["env"]!["ANTHROPIC_MODEL"]);
        Assert.Equal("dark", (string?)after["theme"]);
        Assert.Null(after["env"]!["ANTHROPIC_BASE_URL"]);
    }

    [Fact]
    public void ConnectingAgain_KeepsTheFirstOriginals()
    {
        var path = Write(".claude/settings.json", """{"env":{"ANTHROPIC_MODEL":"sonnet"}}""");
        var service = Service();
        service.Connect("claude-code", s_endpoint);
        service.Connect("claude-code", s_endpoint with { Model = "gemma-4", BaseUrl = "http://127.0.0.1:9000" });
        Assert.Equal("gemma-4", service.ConnectionOf("claude-code")!.Model);
        Assert.Equal("http://127.0.0.1:9000", (string?)JsonNode.Parse(File.ReadAllText(path))!["env"]!["ANTHROPIC_BASE_URL"]);

        service.Reset("claude-code");

        Assert.True(JsonNode.DeepEquals(JsonNode.Parse("""{"env":{"ANTHROPIC_MODEL":"sonnet"}}"""), JsonNode.Parse(File.ReadAllText(path))));
    }

    [Fact]
    public void ClaudeConfigDir_IsHonoured()
    {
        var dir = _dir.File("claude-config");
        var service = Service(name => name == "CLAUDE_CONFIG_DIR" ? dir : null);
        Assert.Equal(Path.Combine(dir, "settings.json"), service.Tools.Single(tool => tool.Id == "claude-code").ConfigPath);
    }

    [Fact]
    public void JsonWithComments_IsRefusedAndLeftAlone()
    {
        const string text = "{\n  // mine\n  \"env\": {}\n}\n";
        var path = Write(".claude/settings.json", text);
        var service = Service();

        var error = Assert.Throws<CodingToolException>(() => service.Connect("claude-code", s_endpoint));

        Assert.Contains("comments", error.Message, StringComparison.Ordinal);
        Assert.Equal(text, File.ReadAllText(path));
        Assert.False(service.HasConnections);
    }

    [Fact]
    public void Codex_AddsAProvider_AndResetRestoresTheExactText()
    {
        const string original = """
            # my codex settings
            model = "gpt-5.5" # the default
            approval_policy = "on-request"

            [model_providers.other]
            name = "Other"
            base_url = "https://example.invalid/v1"

            [profiles.fast]
            model = "gpt-5.5-mini"

            """;
        var path = Write(".codex/config.toml", original);
        var service = Service();

        service.Connect("codex", s_endpoint with { ApiKey = "sk-studio" });

        var text = File.ReadAllText(path);
        Assert.Contains("model = \"qwen3-8b\"", text, StringComparison.Ordinal);
        Assert.Contains("model_provider = \"sharplight-studio\"", text, StringComparison.Ordinal);
        Assert.Contains("[model_providers.sharplight-studio]", text, StringComparison.Ordinal);
        Assert.Contains("base_url = \"http://127.0.0.1:8080/v1\"", text, StringComparison.Ordinal);
        Assert.Contains("wire_api = \"responses\"", text, StringComparison.Ordinal);
        Assert.Contains("\"Authorization\" = \"Bearer sk-studio\"", text, StringComparison.Ordinal);
        Assert.Contains("model = \"gpt-5.5-mini\"", text, StringComparison.Ordinal);
        // The top-level keys stay before the first table.
        Assert.True(text.IndexOf("model_provider =", StringComparison.Ordinal) < text.IndexOf('[', StringComparison.Ordinal));

        service.Reset("codex");

        Assert.Equal(original.Replace("model = \"gpt-5.5\" # the default", "model = \"gpt-5.5\"", StringComparison.Ordinal), File.ReadAllText(path));
    }

    [Fact]
    public void Codex_WithoutAFile_CreatesAndRemovesIt()
    {
        var service = Service();
        service.Connect("codex", s_endpoint);
        var path = Path.Combine(Home, ".codex", "config.toml");
        Assert.DoesNotContain("http_headers", File.ReadAllText(path), StringComparison.Ordinal);

        service.Reset("codex");

        Assert.False(File.Exists(path));
    }

    [Fact]
    public void ContextLength_TellsEachToolTheModelsWindow_AndAnOutputBudget()
    {
        var codex = Write(".codex/config.toml", "[profiles.fast]\nmodel = \"m\"\n");
        var service = Service();
        var endpoint = s_endpoint with { ContextLength = 40960 };

        service.Connect("claude-code", endpoint);
        service.Connect("codex", endpoint);
        service.Connect("opencode", endpoint);

        var env = JsonNode.Parse(File.ReadAllText(Path.Combine(Home, ".claude", "settings.json")))!["env"]!;
        Assert.Equal("40960", (string?)env["CLAUDE_CODE_MAX_CONTEXT_TOKENS"]);
        Assert.Equal("5120", (string?)env["CLAUDE_CODE_MAX_OUTPUT_TOKENS"]);
        var text = File.ReadAllText(codex);
        Assert.Contains("model_context_window = 40960", text, StringComparison.Ordinal);
        Assert.True(text.IndexOf("model_context_window", StringComparison.Ordinal) < text.IndexOf('[', StringComparison.Ordinal));
        var limit = JsonNode.Parse(File.ReadAllText(Path.Combine(Home, ".config", "opencode", "opencode.json")))!["provider"]!["sharplight-studio"]!["models"]!["qwen3-8b"]!["limit"]!;
        Assert.Equal(40960, (int)limit["context"]!);
        Assert.Equal(5120, (int)limit["output"]!);

        service.ResetAll();

        Assert.Equal("[profiles.fast]\nmodel = \"m\"\n", File.ReadAllText(codex));
    }

    [Theory]
    [InlineData(0, 0)]
    [InlineData(32768, 4096)]
    [InlineData(131072, 16384)]
    [InlineData(1048576, 32000)]
    public void MaxOutputTokens_IsAnEighthOfTheContext_Bounded(int context, int expected)
        => Assert.Equal(expected, (s_endpoint with { ContextLength = context }).MaxOutputTokens);

    [Fact]
    public void WithoutAContextLength_NoWindowKeysAreWritten()
    {
        var service = Service();
        service.Connect("claude-code", s_endpoint);
        service.Connect("codex", s_endpoint);

        Assert.Null(JsonNode.Parse(File.ReadAllText(Path.Combine(Home, ".claude", "settings.json")))!["env"]!["CLAUDE_CODE_MAX_CONTEXT_TOKENS"]);
        Assert.DoesNotContain("model_context_window", File.ReadAllText(Path.Combine(Home, ".codex", "config.toml")), StringComparison.Ordinal);
    }

    [Fact]
    public void OpenCode_AddsAProviderAndTheModel()
    {
        var path = Write(".config/opencode/opencode.json", """{"$schema":"https://opencode.ai/config.json","provider":{"mine":{"name":"Mine"}}}""");
        var service = Service();

        service.Connect("opencode", s_endpoint);

        var json = JsonNode.Parse(File.ReadAllText(path))!;
        Assert.Equal("sharplight-studio/qwen3-8b", (string?)json["model"]);
        var provider = json["provider"]!["sharplight-studio"]!;
        Assert.Equal("@ai-sdk/openai-compatible", (string?)provider["npm"]);
        Assert.Equal("http://127.0.0.1:8080/v1", (string?)provider["options"]!["baseURL"]);
        Assert.NotNull(provider["models"]!["qwen3-8b"]);
        Assert.NotNull(json["provider"]!["mine"]);

        service.Reset("opencode");

        Assert.True(JsonNode.DeepEquals(JsonNode.Parse("""{"$schema":"https://opencode.ai/config.json","provider":{"mine":{"name":"Mine"}}}"""),
            JsonNode.Parse(File.ReadAllText(path))));
    }

    [Fact]
    public void Connections_SurviveARestart_AndResetAllPutsEverythingBack()
    {
        var claude = Write(".claude/settings.json", """{"theme":"light"}""");
        var first = Service();
        first.Connect("claude-code", s_endpoint);
        first.Connect("codex", s_endpoint);

        // A new process (Studio crashed or was killed) still knows what to put back.
        var second = Service();
        Assert.True(second.HasConnections);
        Assert.Empty(second.ResetAll());

        Assert.True(JsonNode.DeepEquals(JsonNode.Parse("""{"theme":"light"}"""), JsonNode.Parse(File.ReadAllText(claude))));
        Assert.False(File.Exists(Path.Combine(Home, ".codex", "config.toml")));
        Assert.False(second.HasConnections);
        // The file as it was before the first change is kept beside the state file.
        Assert.Single(Directory.GetFiles(_dir.File("data/coding-tools"), "claude-code-*.json"));
    }

    [Theory]
    [InlineData("127.0.0.1", "http://127.0.0.1:8080")]
    [InlineData("0.0.0.0", "http://127.0.0.1:8080")]
    [InlineData("::", "http://[::1]:8080")]
    [InlineData("fe80::1", "http://[fe80::1]:8080")]
    [InlineData("studio.local", "http://studio.local:8080")]
    public void ClientBaseUrl_ReachesTheListenAddress(string host, string expected)
        => Assert.Equal(expected, CodingToolEndpoint.ClientBaseUrl(new ServerSettings { Host = host, Port = 8080 }));

    /// <summary>A loaded model the coding tools can use: tool calls and a 32K context.</summary>
    private static FakeModel CodingModel(string id, int context = CodingTool.DefaultMinimumContextLength)
        => new(id, ModelCapabilities.Chat | ModelCapabilities.Tools) { Settings = new LoadSettings { ContextLength = context } };

    [Fact]
    public async Task Page_ConnectStartsTheServer_AndResetAllPutsTheSettingsBack()
    {
        using var services = new TestServices();
        services.Runtime.Add(CodingModel("qwen3-8b"));
        var page = new SettingsPageViewModel(services.Services).CodingTools;
        Assert.Equal("qwen3-8b", page.Model);
        Assert.Equal("qwen3-8b", page.SelectedModel?.Id);
        Assert.Equal(["claude-code", "codex", "opencode"], page.Tools.Select(tool => tool.Id));
        var claude = page.Tools[0];

        await claude.ConnectCommand.ExecuteAsync(null);

        Assert.True(services.Server.IsRunning);
        Assert.True(claude.IsConnected);
        Assert.True(page.AnyConnected);
        Assert.Contains("qwen3-8b", claude.StatusText, StringComparison.Ordinal);
        Assert.True(File.Exists(Path.Combine(services.Directory, "home", ".claude", "settings.json")));

        page.ResetAllCommand.Execute(null);

        Assert.False(claude.IsConnected);
        Assert.False(page.AnyConnected);
        Assert.False(File.Exists(Path.Combine(services.Directory, "home", ".claude", "settings.json")));
    }

    [Fact]
    public async Task Page_RefusesWithoutAModelOrWithTheApiOff()
    {
        using var services = new TestServices(new AppSettings { Server = new ServerSettings { OpenAi = false } });
        var page = new SettingsPageViewModel(services.Services).CodingTools;

        await page.Tools[1].ConnectCommand.ExecuteAsync(null);
        Assert.Contains("model", page.Message, StringComparison.Ordinal);

        services.Runtime.Add(CodingModel("qwen3-8b"));
        Assert.Equal("qwen3-8b", page.Model);
        await page.Tools[1].ConnectCommand.ExecuteAsync(null);
        Assert.Contains("OpenAI API", page.Message, StringComparison.Ordinal);
        Assert.False(page.Tools[1].IsConnected);
        Assert.False(services.Server.IsRunning);
        Assert.Equal("qwen3-8b", services.Settings.Current.CodingTools.Model);
    }

    [Fact]
    public void Page_OffersOnlyResidentModelsWithToolCallsAndEnoughContext()
    {
        using var services = new TestServices();
        services.Runtime.Add(new FakeModel("no-tools", ModelCapabilities.Chat) { Settings = new LoadSettings { ContextLength = 65536 } });
        services.Runtime.Add(CodingModel("short", 8192));
        services.Runtime.Add(new FakeModel("embedder", ModelCapabilities.Embedding) { Kind = ModelKindCatalog.Embeddings });
        services.Runtime.Add(new FakeModel("broken", ModelCapabilities.Chat | ModelCapabilities.Tools)
        {
            Settings = new LoadSettings { ContextLength = 65536 },
            State = ResidentState.Failed,
        });
        var page = new SettingsPageViewModel(services.Services).CodingTools;

        Assert.Empty(page.Models);
        Assert.Equal("", page.Model);
        Assert.Contains("No loaded model fits", page.ModelsText, StringComparison.Ordinal);
        Assert.Contains("no-tools (its chat template has no tool calls)", page.ModelsText, StringComparison.Ordinal);
        Assert.Contains("short (context 8", page.ModelsText, StringComparison.Ordinal);
        Assert.DoesNotContain("embedder", page.ModelsText, StringComparison.Ordinal);
        Assert.DoesNotContain("broken", page.ModelsText, StringComparison.Ordinal);

        services.Runtime.Add(CodingModel("qwen3-8b", 40960));
        services.Runtime.Add(CodingModel("qwen3-30b"));

        Assert.Equal(["qwen3-8b", "qwen3-30b"], page.Models.Select(model => model.Id));
        Assert.Equal("qwen3-8b", page.SelectedModel?.Id);
        Assert.Contains("40", page.SelectedModel!.Label, StringComparison.Ordinal);
        page.SelectedModel = page.Models[1];
        Assert.Equal("qwen3-30b", services.Settings.Current.CodingTools.Model);
    }

    [Fact]
    public async Task Page_KeepsASavedModelThatIsNotResident_ButDoesNotConnectIt()
    {
        using var services = new TestServices(new AppSettings { CodingTools = new CodingToolsSettings { Model = "gone" } });
        services.Runtime.Add(CodingModel("qwen3-8b"));
        var page = new SettingsPageViewModel(services.Services).CodingTools;

        Assert.Equal("gone", page.Model);
        Assert.Null(page.SelectedModel);
        Assert.Contains("gone is not loaded", page.ModelsText, StringComparison.Ordinal);

        await page.Tools[0].ConnectCommand.ExecuteAsync(null);

        Assert.False(page.Tools[0].IsConnected);
        Assert.Contains("Choose the model", page.Message, StringComparison.Ordinal);
        Assert.Equal("gone", services.Settings.Current.CodingTools.Model);
    }
}
