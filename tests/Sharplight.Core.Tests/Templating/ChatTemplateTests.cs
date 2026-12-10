using Xunit;

namespace Sharplight.Templating.Tests;

public sealed class ChatTemplateTests
{
    private static ChatTemplate Qwen() =>
        new(TestData.ReadTemplate("Qwen3.8-27B"), "", "<|im_end|>", TestData.ChatEnv());

    private static readonly ChatMessage[] Basic =
    [
        new("system", "You are helpful."),
        new("user", "Hi"),
    ];

    [Fact]
    public void Qwen38_basic_prompt_thinking_default()
    {
        const string expected =
            "<|im_start|>system\nReasoning effort is set to xhigh. Please think carefully through the task, validate key assumptions, consider plausible alternatives, and prioritize correctness, consistency, and clarity in the final answer.\n\nYou are helpful.<|im_end|>\n" +
            "<|im_start|>user\nHi<|im_end|>\n<|im_start|>assistant\n<think>\n";
        Assert.Equal(expected, Qwen().Render(Basic, true));
        Assert.Equal(expected, Qwen().Render(Basic, true, new Dictionary<string, object?> { ["enable_thinking"] = true }));
    }

    [Fact]
    public void Qwen38_basic_prompt_thinking_disabled()
    {
        const string expected =
            "<|im_start|>system\nYou are helpful.<|im_end|>\n<|im_start|>user\nHi<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n";
        Assert.Equal(expected, Qwen().Render(Basic, true, new Dictionary<string, object?> { ["enable_thinking"] = false }));
    }

    [Fact]
    public void Qwen38_without_generation_prompt()
    {
        var s = Qwen().Render(Basic, false, new Dictionary<string, object?> { ["enable_thinking"] = false });
        Assert.EndsWith("<|im_start|>user\nHi<|im_end|>\n", s);
    }

    [Fact]
    public void Qwen38_tools_and_tool_calls()
    {
        var tools = new[]
        {
            ToolDefinition.FromJson("""{"type":"function","function":{"name":"get_weather","description":"Get weather","parameters":{"type":"object","properties":{"city":{"type":"string"}},"required":["city"]}}}"""),
        };
        var msgs = new ChatMessage[]
        {
            new("user", "Weather in Zürich?"),
            new("assistant", "", ToolCalls: [new ChatToolCall("c1", "get_weather", new Dictionary<string, object?> { ["city"] = "Zürich", ["days"] = 3, ["opts"] = new Dictionary<string, object?> { ["x"] = true } })]),
            new("tool", "sunny", ToolCallId: "c1"),
        };
        var s = Qwen().Render(msgs, true, new Dictionary<string, object?> { ["enable_thinking"] = false }, tools);
        Assert.Contains("<tools>\n{\"type\": \"function\", \"function\": {\"name\": \"get_weather\", \"description\": \"Get weather\", \"parameters\": {\"type\": \"object\", \"properties\": {\"city\": {\"type\": \"string\"}}, \"required\": [\"city\"]}}}\n</tools>", s);
        Assert.Contains("<tool_call>\n<function=get_weather>\n<parameter=city>\nZürich\n</parameter>\n<parameter=days>\n3\n</parameter>\n<parameter=opts>\n{\"x\": true}\n</parameter>\n</function>\n</tool_call><|im_end|>\n", s);
        Assert.Contains("<|im_start|>user\n<tool_response>\nsunny\n</tool_response><|im_end|>\n", s);
        Assert.EndsWith("<|im_start|>assistant\n<think>\n\n</think>\n\n", s);
    }

    [Fact]
    public void Call_only_assistant_turn_with_null_content_renders_like_empty_content()
    {
        // Qwen3's template tests '</think>' in message.content on assistant turns: content must reach it as "", not None (#1165).
        var t = new ChatTemplate(TestData.ReadTemplate("Qwen-Qwen3-0.6B"), "", "<|im_end|>", TestData.ChatEnv());
        ChatMessage[] Msgs(string? content) =>
        [
            new("user", "hi"),
            new("assistant", content, ToolCalls: [new ChatToolCall("call_1", "f", new Dictionary<string, object?>())]),
            new("tool", "ok", ToolCallId: "call_1"),
        ];
        var s = t.Render(Msgs(null), true);
        Assert.Equal(t.Render(Msgs(""), true), s);
        Assert.Contains("<tool_call>\n{\"name\": \"f\", \"arguments\": {}}\n</tool_call><|im_end|>", s);
    }

    [Fact]
    public void Continuation_ends_with_the_final_assistant_text()
    {
        // #2281 (HF continue_final_message): no end of turn after the answer, no new assistant turn; Qwen3 puts the answer after a closed think block.
        var t = new ChatTemplate(TestData.ReadTemplate("Qwen-Qwen3-0.6B"), "", "<|im_end|>", TestData.ChatEnv());
        var off = new Dictionary<string, object?> { ["enable_thinking"] = false };
        ChatMessage[] msgs = [new("user", "Complete: the capital of France"), new("assistant", "The capital of France is")];
        Assert.EndsWith("<|im_start|>user\nComplete: the capital of France<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\nThe capital of France is",
            t.RenderContinuation(msgs, off));

        // The stored reasoning stays in its closed block; trailing whitespace the template keeps stays too.
        ChatMessage[] withReasoning = [msgs[0], new("assistant", "The capital of France is ", ReasoningContent: "Easy.")];
        Assert.EndsWith("<|im_start|>assistant\n<think>\nEasy.\n</think>\n\nThe capital of France is ", t.RenderContinuation(withReasoning, off));

        Assert.Throws<ArgumentException>(() => t.RenderContinuation([msgs[0]], off));
        Assert.Throws<ArgumentException>(() => t.RenderContinuation([msgs[0], new("assistant", " ")], off));
    }

    [Fact]
    public void Continuation_cuts_after_the_trimmed_text_when_the_template_strips_it()
    {
        var t = new ChatTemplate("{% for m in messages %}<s>{{ m.role }}: {{ m.content | trim }}</s>{% endfor %}{% if add_generation_prompt %}<s>assistant: {% endif %}", "", "</s>");
        Assert.Equal("<s>user: hi</s><s>assistant: Hello the", t.RenderContinuation([new("user", "hi"), new("assistant", "\nHello the  ")]));

        // A message with parts is continued after its last text part.
        var parts = new ChatTemplate("{% for m in messages %}{% if m.content is string %}{{ m.content }}{% else %}{% for p in m.content %}[{{ p.text }}]{% endfor %}{% endif %}|{% endfor %}", "", "");
        Assert.Equal("hi|[The capital][ of France is", parts.RenderContinuation(
            [new("user", "hi"), new("assistant", Parts: [ChatContentPart.FromText("The capital"), ChatContentPart.FromText(" of France is")])]));

        // A template that rewrites the answer cannot continue it.
        var upper = new ChatTemplate("{% for m in messages %}{{ m.content | upper }}{% endfor %}", "", "");
        Assert.Throws<InvalidOperationException>(() => upper.RenderContinuation([new("user", "hi"), new("assistant", "hello")]));
    }

    [Fact]
    public void Multimodal_parts_render_vision_tokens()
    {
        var msgs = new ChatMessage[]
        {
            new("user", Parts: [ChatContentPart.Image(), ChatContentPart.FromText("What is this?")]),
        };
        var s = Qwen().Render(msgs, true, new Dictionary<string, object?> { ["enable_thinking"] = false });
        Assert.Contains("<|im_start|>user\n<|vision_start|><|image_pad|><|vision_end|>What is this?<|im_end|>\n", s);
    }

    [Fact]
    public void Templates_without_list_content_are_detected_and_take_flattened_parts()
    {
        // Plain chatml (Qwen2 / InternVL3 GGUFs) concatenates message.content as a string: a list fails, so the image goes into the text (#136).
        const string chatml = "{% for message in messages %}{{ '<|im_start|>' + message.role + '\\n' + message.content + '<|im_end|>\\n' }}{% endfor %}"
            + "{% if add_generation_prompt %}{{ '<|im_start|>assistant\\n' }}{% endif %}";
        var plain = new ChatTemplate(chatml, null, null);
        Assert.False(plain.TakesImageParts);
        var msg = new ChatMessage("user", Parts: [ChatContentPart.Image(), ChatContentPart.FromText("Describe this image.")]);
        Assert.Throws<TemplateRuntimeException>(() => plain.Render([msg], true));
        Assert.Equal("<|im_start|>user\n<IMG_CONTEXT>Describe this image.<|im_end|>\n<|im_start|>assistant\n", plain.Render([msg.FlattenParts("<IMG_CONTEXT>")], true));

        // Printing the list as is, or keeping only the text parts, loses the image too.
        Assert.False(new ChatTemplate("{% for m in messages %}{{ m.content }}{% endfor %}", null, null).TakesImageParts);
        Assert.False(new ChatTemplate("{% for m in messages %}{% if m.content is string %}{{ m.content }}{% else %}{% for c in m.content %}{% if c.type == 'text' %}{{ c.text }}{% endif %}{% endfor %}{% endif %}{% endfor %}", null, null).TakesImageParts);

        Assert.True(Qwen().TakesImageParts);
    }

    [Theory]
    [InlineData("Qwen3.5-4B", true)]
    [InlineData("MiMo-VL", false)]
    [InlineData("google-gemma-4-31B-it", true)]
    [InlineData("Mistral-Small-3.2-24B-Instruct-2506", true)]
    [InlineData("Qwen-Qwen2.5-7B-Instruct", false)]
    [InlineData("meta-llama-Llama-3.1-8B-Instruct", false)]
    public void Real_templates_report_whether_they_take_image_parts(string name, bool expected)
    {
        Assert.Equal(expected, new ChatTemplate(TestData.ReadTemplate(name), "<BOS>", "<EOS>", TestData.ChatEnv()).TakesImageParts);
    }

    [Theory]
    [InlineData("Qwen-Qwen2.5-7B-Instruct", true)]
    [InlineData("Qwen-Qwen3-0.6B", true)]
    [InlineData("meta-llama-Llama-3.1-8B-Instruct", true)]
    [InlineData("Qwen3.8-27B", false)]
    [InlineData("google-gemma-4-31B-it", true)]
    [InlineData("google-gemma-2-2b-it", false)]
    [InlineData("mistralai-Mistral-Nemo-Instruct-2407", false)]
    public void Real_templates_report_whether_they_take_a_mid_conversation_system_message(string name, bool expected)
    {
        Assert.Equal(expected, new ChatTemplate(TestData.ReadTemplate(name), "<BOS>", "<EOS>", TestData.ChatEnv()).TakesMidConversationSystem);
    }

    [Fact]
    public void Mid_conversation_system_probe_sees_raised_and_dropped_messages()
    {
        Assert.True(new ChatTemplate("{% for m in messages %}{{ m.role }}:{{ m.content }}\n{% endfor %}", null, null).TakesMidConversationSystem);
        Assert.False(new ChatTemplate("{% for m in messages %}{% if m.role == 'system' and not loop.first %}{{ raise_exception('no') }}{% endif %}{{ m.content }}{% endfor %}", null, null).TakesMidConversationSystem);
        Assert.False(new ChatTemplate("{% for m in messages %}{% if m.role != 'system' %}{{ m.content }}{% endif %}{% endfor %}", null, null).TakesMidConversationSystem);
    }

    [Fact]
    public void FoldSystemMessages_joins_every_system_message_into_the_leading_one()
    {
        var plain = new List<ChatMessage> { new("system", "s"), new("user", "u") };
        Assert.Same(plain, ChatMessage.FoldSystemMessages(plain));
        var folded = ChatMessage.FoldSystemMessages([new("user", "u1"), new("system", "a"), new("assistant", "x"), new("system", Parts: [ChatContentPart.FromText("b")]), new("user", "u2")]);
        Assert.Equal(["system", "user", "assistant", "user"], folded.Select(m => m.Role));
        Assert.Equal("a\n\nb", folded[0].Content);
        Assert.Null(folded[0].Parts);
        Assert.Equal("s\n\nt", ChatMessage.FoldSystemMessages([new("system", "s"), new("user", "u"), new("system", "t")])[0].Content);
    }

    [Fact]
    public void Template_exceptions_surface_as_TemplateRaisedException()
    {
        var ex = Assert.Throws<TemplateRaisedException>(() => Qwen().Render([], true));
        Assert.Equal("No messages provided.", ex.Message);
    }

    [Fact]
    public void Bos_eos_and_extra_context_are_visible()
    {
        var t = new ChatTemplate("{{ bos_token }}|{{ eos_token }}|{{ x }}|{{ tools is none }}|{{ add_generation_prompt }}", "<s>", "</s>");
        Assert.Equal("<s>|</s>|7|True|False", t.Render([], false, new Dictionary<string, object?> { ["x"] = 7 }));
    }

    [Fact]
    public void Default_environment_uses_hf_whitespace_settings()
    {
        var t = new ChatTemplate("a\n  {% if true %}\nb\n  {% endif %}\nc\n", null, null);
        Assert.Equal("a\nb\nc", t.Render([], false));
        Assert.True(t.Environment.TrimBlocks);
        Assert.True(t.Environment.LstripBlocks);
    }

    [Fact]
    public void Role_dict_has_expected_keys()
    {
        var t = new ChatTemplate("{% for k in messages[0] %}{{ k }},{% endfor %}", null, null);
        var m = new ChatMessage("assistant", "x", ReasoningContent: "r", ToolCalls: [new ChatToolCall("i", "f")], Name: "n", ToolCallId: "t");
        Assert.Equal("role,content,reasoning_content,tool_calls,name,tool_call_id,", t.Render([m], false));
    }

    private const string Phi4MiniTemplate =
        "{% for message in messages %}{% if message['role'] == 'system' and 'tools' in message and message['tools'] is not none %}"
        + "{{ '<|' + message['role'] + '|>' + message['content'] + '<|tool|>' + message['tools'] + '<|/tool|>' + '<|end|>' }}"
        + "{% else %}{{ '<|' + message['role'] + '|>' + message['content'] + '<|end|>' }}{% endif %}{% endfor %}"
        + "{% if add_generation_prompt %}{{ '<|assistant|>' }}{% else %}{{ eos_token }}{% endif %}";

    private static readonly ToolDefinition[] WeatherTool =
    [
        ToolDefinition.FromJson("""{"type":"function","function":{"name":"get_weather","description":"Get weather","parameters":{"type":"object","properties":{"city":{"type":"string"}}}}}"""),
    ];

    private const string WeatherDeclaration =
        "<|tool|>[{\"name\": \"get_weather\", \"description\": \"Get weather\", \"parameters\": {\"type\": \"object\", \"properties\": {\"city\": {\"type\": \"string\"}}}}]<|/tool|>";

    [Fact]
    public void Phi4Mini_tools_are_declared_in_the_system_turn()
    {
        // #2811: the template reads message['tools'] of the system message, not the tools variable.
        var t = new ChatTemplate(Phi4MiniTemplate, null, "<|endoftext|>");
        Assert.Equal("<|system|>You are helpful." + WeatherDeclaration + "<|end|><|user|>Hi<|end|><|assistant|>", t.Render(Basic, true, null, WeatherTool));
        Assert.Equal("<|system|>" + WeatherDeclaration + "<|end|><|user|>Hi<|end|><|assistant|>", t.Render([new ChatMessage("user", "Hi")], true, null, WeatherTool));
        Assert.Equal("<|user|>Hi<|end|><|assistant|>", t.Render([new ChatMessage("user", "Hi")], true));
    }

    [Fact]
    public void Templates_reading_the_tools_variable_get_no_tools_on_messages()
    {
        var t = new ChatTemplate("{{ tools | tojson }}|{% for m in messages %}{{ m | tojson }}{% endfor %}", null, null);
        string s = t.Render(Basic, false, null, WeatherTool);
        Assert.DoesNotContain("\"tools\"", s.Split('|')[1]);
    }
}
