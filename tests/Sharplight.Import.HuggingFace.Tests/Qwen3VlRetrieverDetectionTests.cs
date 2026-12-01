using Xunit;

namespace Sharplight.Import.HuggingFace.Tests;

/// <summary>
/// qwen3_vl-typed visual retrievers (#571): detection (<see cref="VisualRetrievalHfMapping.IsQwen3VlRetriever"/>, the mapping
/// <see cref="HfArchitectureMappings.Find(HfConfig)"/> picks) and the prompts <see cref="HfMessagePrompts"/> renders from a sentence-transformers
/// multi-vector encoder's chat template, on folders that hold only the small files (the token texts are what sentence-transformers 6.3
/// renders for SauerkrautLM-ColQwen3 and tomaarsen's ColQwen3-VL-Embedding).
/// </summary>
public sealed class Qwen3VlRetrieverDetectionTests : IDisposable
{
    private const string Qwen3VlConfig = """{"model_type": "qwen3_vl", "architectures": ["Qwen3VLModel"], "text_config": {"hidden_size": 8}, "vision_config": {"depth": 1}}""";

    // SauerkrautLM-ColQwen3's additional_chat_templates/sentence_transformers.jinja.
    private const string SauerkrautTemplate = """
        {%- for message in messages -%}
        {%- set ns = namespace(text='') -%}
        {%- if message['content'] is string -%}
        {%- set ns.text = message['content'] -%}
        {%- else -%}
        {%- for item in message['content'] -%}
        {%- if 'text' in item -%}
        {%- set ns.text = ns.text + item.text -%}
        {%- endif -%}
        {%- endfor -%}
        {%- endif -%}
        {%- if task is defined and task == 'query' -%}
        {{- 'Query: ' + ns.text + '<|endoftext|>' * 10 -}}
        {%- else -%}
        {{- '<|im_start|>user\n<|vision_start|><|image_pad|><|vision_end|>Describe the image.<|im_end|><|endoftext|>' -}}
        {%- endif -%}
        {%- endfor -%}
        """;

    // The parts of Qwen3-VL-Embedding's chat template (default system message) that a single user message without tools reaches.
    private const string EmbeddingTemplate = """
        {%- set default_system_message = 'Represent the user\'s input.' -%}
        {%- if messages[0].role == 'system' %}
        {{- '<|im_start|>system\n' + messages[0].content[0].text + '<|im_end|>\n' }}
        {%- else %}
        {{- '<|im_start|>system\n' + default_system_message + '<|im_end|>\n' }}
        {%- endif %}
        {%- for message in messages %}
        {%- if message.role == 'user' %}
        {{- '<|im_start|>user\n' }}
        {%- for content in message.content %}
        {%- if content.type == 'image' or 'image' in content %}<|vision_start|><|image_pad|><|vision_end|>
        {%- elif 'text' in content %}{{- content.text }}
        {%- endif %}
        {%- endfor %}
        {{- '<|im_end|>\n' }}
        {%- endif %}
        {%- endfor %}
        {%- if add_generation_prompt %}
        {{- '<|im_start|>assistant\n' }}
        {%- endif %}
        """;

    private static readonly string[] s_addedTokens = ["<|endoftext|>", "<|im_start|>", "<|im_end|>", "<|vision_start|>", "<|vision_end|>", "<|image_pad|>"];

    private readonly string _dir = Directory.CreateTempSubdirectory("sharplight-qwen3vl-retriever-").FullName;

    public void Dispose() => Directory.Delete(_dir, recursive: true);

    private void Write(string name, string text)
    {
        string path = Path.Combine(_dir, name);
        Directory.CreateDirectory(Path.GetDirectoryName(path)!);
        File.WriteAllText(path, text);
    }

    private void WriteTokenizer(bool appendEos)
    {
        string added = string.Join(",", s_addedTokens.Select((t, i) => $$"""{"id": {{151643 + i}}, "content": "{{t}}", "special": true}"""));
        string post = appendEos
            ? """{"type": "Sequence", "processors": [{"type": "ByteLevel"}, {"type": "TemplateProcessing", "single": [{"Sequence": {"id": "A", "type_id": 0}}, {"SpecialToken": {"id": "<|endoftext|>", "type_id": 0}}]}]}"""
            : """{"type": "ByteLevel"}""";
        Write("tokenizer.json", $$"""{"added_tokens": [{{added}}], "post_processor": {{post}}}""");
    }

    private void WriteModules(string third)
        => Write("modules.json", $$"""
            [{"idx": 0, "name": "0", "path": "", "type": "sentence_transformers.base.modules.transformer.Transformer"},
             {"idx": 1, "name": "1", "path": "1_Dense", "type": "sentence_transformers.base.modules.dense.Dense"},
             {"idx": 2, "name": "2", "path": "2", "type": "{{third}}"}]
            """);

    private HfConfig Config(string json)
    {
        Write("config.json", json);
        return HfConfig.Load(_dir);
    }

    [Fact]
    public void PlainQwen3VlStaysAChatModel()
    {
        using var config = Config(Qwen3VlConfig);
        Assert.False(VisualRetrievalHfMapping.IsQwen3VlRetriever(config));
        Assert.IsType<Qwen3VlHfMapping>(HfArchitectureMappings.Find(config));
    }

    [Fact]
    public void SentenceTransformersMultiVectorEncoderIsARetriever()
    {
        WriteModules("sentence_transformers.multi_vector_encoder.modules.multi_vector_mask.MultiVectorMask");
        using var config = Config(Qwen3VlConfig);
        Assert.True(VisualRetrievalHfMapping.IsQwen3VlRetriever(config));
        Assert.IsType<VisualRetrievalHfMapping>(HfArchitectureMappings.Find(config));
    }

    [Fact]
    public void SentenceTransformersEmbedderWithoutMaskIsNot()
    {
        WriteModules("sentence_transformers.base.modules.normalize.Normalize");
        using var config = Config(Qwen3VlConfig);
        Assert.False(VisualRetrievalHfMapping.IsQwen3VlRetriever(config));
    }

    [Fact]
    public void ColpaliEngineColQwen3IsARetriever()
    {
        // goodman2001/colqwen3-v0.2 names the class in text_config only.
        using var config = Config("""{"model_type": "qwen3_vl", "text_config": {"architectures": ["ColQwen3"]}, "vision_config": {"depth": 1}}""");
        Assert.True(VisualRetrievalHfMapping.IsQwen3VlRetriever(config));
    }

    [Fact]
    public void SauerkrautTemplateGivesColpaliEnginePrompts()
    {
        Write("sentence_bert_config.json", """
            {"modality_config": {"text": {"method": "forward"}, "message": {"method": "forward", "format": "structured"}},
             "processing_kwargs": {"chat_template": {"chat_template": "sentence_transformers"}, "text": {"return_mm_token_type_ids": true}}}
            """);
        Write(Path.Combine("additional_chat_templates", "sentence_transformers.jinja"), SauerkrautTemplate);
        Write("config_sentence_transformers.json", """{"model_type": "MultiVectorEncoder", "prompts": {}, "default_prompt_name": null}""");
        WriteTokenizer(appendEos: false);

        var p = HfMessagePrompts.Read(_dir)!;
        Assert.Equal("", p.QueryStart);
        Assert.Equal("Query: ", p.QueryPrefix);
        Assert.Equal(string.Concat(Enumerable.Repeat("<|endoftext|>", 10)), p.QuerySuffix);
        Assert.Equal("<|im_start|>user\n<|vision_start|><|image_pad|><|vision_end|>Describe the image.<|im_end|><|endoftext|>", p.ImagePrompt);
        Assert.Null(p.DocumentSuffix);
    }

    [Fact]
    public void ChatTemplateWithGenerationPromptAndPostProcessorEos()
    {
        Write("sentence_bert_config.json", """
            {"modality_config": {"message": {"method": "forward", "format": "structured"}},
             "processing_kwargs": {"chat_template": {"add_generation_prompt": true}}}
            """);
        Write("chat_template.jinja", EmbeddingTemplate);
        Write("config_sentence_transformers.json", """{"default_prompt_name": "default", "prompts": {"default": "Represent the user's input.", "document": "", "query": ""}}""");
        WriteTokenizer(appendEos: true);

        var p = HfMessagePrompts.Read(_dir)!;
        Assert.Equal("<|im_start|>system\nRepresent the user's input.<|im_end|>\n<|im_start|>", p.QueryStart);
        Assert.Equal("user\n", p.QueryPrefix);
        Assert.Equal("<|im_end|>\n<|im_start|>assistant\n<|endoftext|>", p.QuerySuffix);
        Assert.Equal("<|im_start|>system\nRepresent the user's input.<|im_end|>\n<|im_start|>user\n<|vision_start|><|image_pad|><|vision_end|><|im_end|>\n<|im_start|>assistant\n<|endoftext|>",
            p.ImagePrompt);
        Assert.Null(p.DocumentSuffix);
    }

    [Fact]
    public void TaskPromptBecomesASystemMessage()
    {
        Write("sentence_bert_config.json", """{"modality_config": {"message": {"format": "structured"}}, "processing_kwargs": {"chat_template": {"add_generation_prompt": true}}}""");
        Write("chat_template.jinja", EmbeddingTemplate);
        Write("config_sentence_transformers.json", """{"prompts": {"query": "Find the page.", "document": ""}}""");
        WriteTokenizer(appendEos: false);

        var p = HfMessagePrompts.Read(_dir)!;
        Assert.Equal("<|im_start|>system\nFind the page.<|im_end|>\n<|im_start|>", p.QueryStart);
        Assert.StartsWith("<|im_start|>system\nRepresent the user's input.<|im_end|>", p.ImagePrompt, StringComparison.Ordinal);
    }

    [Fact]
    public void TextModalityModelsHaveNoMessagePrompts()
    {
        Write("sentence_bert_config.json", """{"max_seq_length": 512}""");
        Assert.Null(HfMessagePrompts.Read(_dir));
    }
}
