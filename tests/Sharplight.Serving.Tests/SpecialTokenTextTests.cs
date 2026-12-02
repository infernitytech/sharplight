using System.Net;
using System.Text;
using System.Text.Json;

namespace Sharplight.Serving.Tests;

/// <summary>
/// Control tokens inside generated text (#677): Gemma 4 12B QAT greedily emits its image-end token <c>&lt;image|&gt;</c> mid-sentence. The
/// APIs leave such tokens out of the text (<c>skip_special_tokens</c>, default true, as llama-server and vLLM) but keep the markers the
/// output parser reads and those a stop string names.
/// </summary>
public class SpecialTokenTextTests
{
    private const string Hi = """{"model":"m","messages":[{"role":"user","content":"hi"}],"temperature":0""";

    private static int[] Reply(params object[] parts)
        => [.. parts.SelectMany(p => p is string s ? Encoding.UTF8.GetBytes(s).Select(b => (int)b) : [(int)p])];

    [Fact]
    public async Task Chat_HidesAStrayControlToken()
    {
        await using var h = await ApiHost.Create();
        h.Decoder.ScriptTokens(Reply("auf", FakeTokenizer.ImageEnd, "die"));
        var (st, b) = await h.PostJson("/v1/chat/completions", Hi + "}");
        Assert.Equal(HttpStatusCode.OK, st);
        Assert.Equal("aufdie", b.GetProperty("choices")[0].GetProperty("message").GetProperty("content").GetString());
        Assert.Equal(7, b.GetProperty("usage").GetProperty("completion_tokens").GetInt32());

        var ev = await h.PostSse("/v1/chat/completions", Hi + ",\"stream\":true}");
        var text = string.Concat(ev.Where(e => e.Data != "[DONE]")
            .Select(e => JsonDocument.Parse(e.Data).RootElement.GetProperty("choices"))
            .Where(c => c.GetArrayLength() > 0 && c[0].GetProperty("delta").TryGetProperty("content", out _))
            .Select(c => c[0].GetProperty("delta").GetProperty("content").GetString()));
        Assert.Equal("aufdie", text);
    }

    [Fact]
    public async Task Chat_RendersControlTokensWhenAskedTo()
    {
        await using var h = await ApiHost.Create();
        h.Decoder.ScriptTokens(Reply("auf", FakeTokenizer.ImageEnd, "die"));
        var (_, b) = await h.PostJson("/v1/chat/completions", Hi + ",\"skip_special_tokens\":false}");
        Assert.Equal("auf<image|>die", b.GetProperty("choices")[0].GetProperty("message").GetProperty("content").GetString());
    }

    [Fact]
    public async Task Chat_KeepsAReasoningMarkerThatIsAControlToken()
    {
        await using var h = await ApiHost.Create();
        h.Decoder.ScriptTokens(Reply(FakeTokenizer.Think, "hmm</think>\n\nan", FakeTokenizer.ImageEnd, "swer"));
        var (_, b) = await h.PostJson("/v1/chat/completions", Hi + "}");
        var msg = b.GetProperty("choices")[0].GetProperty("message");
        Assert.Equal("answer", msg.GetProperty("content").GetString());
        Assert.Equal("hmm", msg.GetProperty("reasoning_content").GetString());
    }

    [Fact]
    public async Task Chat_SplitsGemma4ThoughtChannelOfControlTokens()
    {
        // Gemma 4 (#693): <|channel> and <channel|> are control tokens the template writes; with the default skip_special_tokens they stay
        // visible to the parser, which turns the thought channel into reasoning_content.
        const string template = "{% for m in messages %}<|turn>{{ m.role }}\n{{ m.content }}<turn|>\n{% endfor %}" +
            "{% if add_generation_prompt %}<|turn>model\n\u0001{% endif %}{# '<|channel>thought\\n' + t + '\\n<channel|>' #}";
        await using var h = await ApiHost.Create(template: template);
        h.Decoder.ScriptTokens(Reply(FakeTokenizer.ChannelStart, "thought\nThe result is 51.", FakeTokenizer.ChannelEnd, "17 * 3 = 51", FakeTokenizer.ImageEnd));
        var (_, b) = await h.PostJson("/v1/chat/completions", Hi + "}");
        var msg = b.GetProperty("choices")[0].GetProperty("message");
        Assert.Equal("17 * 3 = 51", msg.GetProperty("content").GetString());
        Assert.Equal("The result is 51.", msg.GetProperty("reasoning_content").GetString());
    }

    [Fact]
    public async Task Chat_KeepsControlTokensTheTemplateWrites()
    {
        // A template that writes <image|> itself makes it a protocol token: it stays in the text.
        await using var h = await ApiHost.Create(template: ApiHost.Template.Replace("<|im_end|>", "<image|>"));
        h.Decoder.ScriptTokens(Reply("auf", FakeTokenizer.ImageEnd, "die"));
        var (_, b) = await h.PostJson("/v1/chat/completions", Hi + "}");
        Assert.Equal("auf<image|>die", b.GetProperty("choices")[0].GetProperty("message").GetProperty("content").GetString());
    }

    [Fact]
    public async Task Completion_HidesControlTokensButAStopStringStillMatches()
    {
        await using var h = await ApiHost.Create();
        h.Decoder.ScriptTokens(Reply("auf", FakeTokenizer.ImageEnd, "die"));
        const string Prompt = """{"prompt":"hello\u0001","max_tokens":20,"temperature":0""";
        var (_, b) = await h.PostJson("/v1/completions", Prompt + "}");
        Assert.Equal("aufdie", b.GetProperty("choices")[0].GetProperty("text").GetString());

        var (_, raw) = await h.PostJson("/v1/completions", Prompt + ",\"skip_special_tokens\":false}");
        Assert.Equal("auf<image|>die", raw.GetProperty("choices")[0].GetProperty("text").GetString());

        var (_, stopped) = await h.PostJson("/v1/completions", Prompt + ",\"stop\":[\"<image|>\"]}");
        Assert.Equal("auf", stopped.GetProperty("choices")[0].GetProperty("text").GetString());
        Assert.Equal("stop", stopped.GetProperty("choices")[0].GetProperty("finish_reason").GetString());
    }
}
