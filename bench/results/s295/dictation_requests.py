import json, sys, time, urllib.request
url = sys.argv[1]; label = sys.argv[2]
rules = []
topics = ["punctuation", "numbers", "dates", "medical terms", "abbreviations", "speaker labels", "paragraphs", "lists", "corrections", "filler words"]
for i in range(60):
    t = topics[i % len(topics)]
    rules.append(f"Rule {i+1}: When the dictation contains {t}, normalize them consistently, keep the original meaning, do not invent content, and prefer the spelling used in the clinic's style guide section {i % 7 + 1}.")
system = "You are a medical dictation assistant. Convert the raw dictation into a structured JSON report. " + " ".join(rules)
dictations = [
 "patient is a fifty two year old male presenting with chest pain since yesterday evening comma radiating to the left arm period no history of diabetes period blood pressure one forty over ninety period plan ECG troponin and follow up tomorrow period",
 "follow up visit for the seventy year old female with known hypertension period she reports dizziness in the mornings comma especially after standing up quickly period current medication ramipril five milligrams once daily period blood pressure today one ten over seventy period reduce ramipril to two point five milligrams and recheck in two weeks period " * 3,
 "new patient comma thirty four years old comma presenting with recurrent headaches for three months period headaches are bilateral comma pressing comma worse in the evening period no aura comma no nausea period neurological examination unremarkable period sleep is poor because of shift work period advised headache diary comma regular sleep and ibuprofen as needed comma maximum three days per week period review in six weeks period " * 4,
]
schema = {"type": "object", "properties": {"summary": {"type": "string"}, "findings": {"type": "array", "items": {"type": "string"}}, "plan": {"type": "string"}}, "required": ["summary", "findings", "plan"]}
for i, d in enumerate(dictations):
    body = {"model": "m", "messages": [{"role": "system", "content": system}, {"role": "user", "content": d}], "temperature": 0, "max_tokens": 300, "stream": True, "chat_template_kwargs": {"enable_thinking": False},
            "stream_options": {"include_usage": True},
            "response_format": {"type": "json_schema", "json_schema": {"name": "report", "schema": schema}}}
    req = urllib.request.Request(url + "/v1/chat/completions", data=json.dumps(body).encode(), headers={"Content-Type": "application/json"})
    t0 = time.time(); first = None; n = 0; usage = None; times = []
    with urllib.request.urlopen(req) as r:
        for line in r:
            line = line.decode().strip()
            if not line.startswith("data:") or line == "data: [DONE]": continue
            j = json.loads(line[5:])
            if j.get("usage"): usage = j["usage"]
            for c in j.get("choices", []):
                if c.get("delta", {}).get("content") or c.get("delta", {}).get("reasoning_content"):
                    now = time.time(); first = first or now; n += 1; times.append(now)
    t1 = time.time()
    pt = usage.get("prompt_tokens") if usage else None; ct = usage.get("completion_tokens") if usage else n
    dec = (ct - 1) / (times[-1] - first) if len(times) > 1 and ct else 0
    print(f"{label} req{i}: prompt {pt} tok, out {ct} tok, TTFT {first - t0:.2f} s, total {t1 - t0:.2f} s, decode {dec:.1f} tok/s")
