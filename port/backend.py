"""LLM backends for the LangGraph port. Same request shape as the research code: (messages | raw prompt, max_tokens, stop).

- OllamaBackend: Colab / course setting (qwen2.5:7b-instruct 4-bit via Ollama). temperature 0, seed 0.
- OpenAIBackend: any OpenAI-compatible server (e.g. `vllm serve` locally) -- used to check that the port
  reproduces the frozen research runs.
Every call returns (text, prompt_tokens, generated_tokens); the graph counts calls and tokens per item.
"""

import requests

GREEDY = {"repetition_penalty": 1.0, "top_p": 1.0, "top_k": -1}


class TokenCounter:
    """Counts input tokens BEFORE sending, with the model's own HF tokenizer and chat template. Ollama's
    prompt_eval_count may be post-truncation or exclude cached prefix tokens, so it cannot prove "no truncation"."""

    def __init__(self, path="Qwen/Qwen2.5-7B-Instruct"):
        from transformers import AutoTokenizer
        self.tok = AutoTokenizer.from_pretrained(path)

    def chat(self, messages):
        text = self.tok.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
        return len(self.tok(text, add_special_tokens=False)["input_ids"])

    def raw(self, prompt):
        return len(self.tok(prompt, add_special_tokens=False)["input_ids"])


class OllamaBackend:
    def __init__(self, model="qwen2.5:7b-instruct", host="http://localhost:11434", num_ctx=8192, timeout=600):
        self.model, self.host, self.num_ctx, self.timeout = model, host.rstrip("/"), num_ctx, timeout

    def _opts(self, max_tokens, stop):
        # Ollama defaults include repeat_penalty 1.1; the research runs used plain greedy decoding, so pin it to 1.0.
        o = {"temperature": 0, "seed": 0, "num_predict": max_tokens, "num_ctx": self.num_ctx, "repeat_penalty": 1.0, "top_k": 1, "top_p": 1.0}
        if stop:
            o["stop"] = list(stop)
        return o

    def chat(self, messages, max_tokens, stop=None):
        r = requests.post(f"{self.host}/api/chat", json={"model": self.model, "messages": messages, "stream": False,
                                                         "options": self._opts(max_tokens, stop)}, timeout=self.timeout)
        r.raise_for_status()
        j = r.json()
        return j["message"]["content"], j.get("prompt_eval_count", 0), j.get("eval_count", 0)

    def complete(self, prompt, max_tokens, stop=None):
        """Raw continuation of an already chat-templated prompt (text ReAct baseline)."""
        r = requests.post(f"{self.host}/api/generate", json={"model": self.model, "prompt": prompt, "raw": True, "stream": False,
                                                             "options": self._opts(max_tokens, stop)}, timeout=self.timeout)
        r.raise_for_status()
        j = r.json()
        return j["response"], j.get("prompt_eval_count", 0), j.get("eval_count", 0)


class OpenAIBackend:
    def __init__(self, model, base_url="http://localhost:8000/v1", timeout=600):
        self.model, self.base, self.timeout = model, base_url.rstrip("/"), timeout

    def chat(self, messages, max_tokens, stop=None):
        # vLLM serve applies the model's generation_config (repetition_penalty 1.05) unless overridden; offline runs did not.
        body = {"model": self.model, "messages": messages, "max_tokens": max_tokens, "temperature": 0, "seed": 0, **GREEDY}
        if stop:
            body["stop"] = list(stop)
        j = requests.post(f"{self.base}/chat/completions", json=body, timeout=self.timeout).json()
        return j["choices"][0]["message"]["content"], j["usage"]["prompt_tokens"], j["usage"]["completion_tokens"]

    def complete(self, prompt, max_tokens, stop=None):
        body = {"model": self.model, "prompt": prompt, "max_tokens": max_tokens, "temperature": 0, "seed": 0, **GREEDY}
        if stop:
            body["stop"] = list(stop)
        j = requests.post(f"{self.base}/completions", json=body, timeout=self.timeout).json()
        return j["choices"][0]["text"], j["usage"]["prompt_tokens"], j["usage"]["completion_tokens"]
