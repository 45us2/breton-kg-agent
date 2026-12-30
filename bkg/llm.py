"""OpenAI-compatible client (OpenRouter by default) with rate-limit handling and a trace of every call."""
import functools, json, os, re, threading, time
from openai import OpenAI

LOG = os.environ.get("BKG_LOGS", "logs")
LLAMA, GPT5 = "meta-llama/llama-3.1-8b-instruct", "openai/gpt-5"
LOCK = threading.Lock()                                  # the ReAct agent calls the LLM from several threads


class LLM:
    def __init__(self, model=None, replay=False):
        """replay=True: a prompt already answered in logs/llm_calls.jsonl is not sent (nor paid) again, and needs no API key."""
        self.model = model or os.environ.get("LLM_MODEL", LLAMA)
        if not replay:
            self.client                                      # stops now if there is no key
        self.delay = float(os.environ.get("LLM_DELAY", 1))   # pause between calls; rate-limit errors are waited out anyway
        os.makedirs(LOG, exist_ok=True)
        self.replay, self.known = replay, {}
        if replay and os.path.exists(f"{LOG}/llm_calls.jsonl"):
            for d in map(json.loads, open(f"{LOG}/llm_calls.jsonl", encoding="utf-8")):
                if d["model"] == self.model and d["response"]:
                    self.known[d["prompt"]] = d["response"]

    @functools.cached_property
    def client(self):
        """OpenRouter, or any OpenAI-compatible server (vLLM, Ollama...) with LLM_BASE_URL and LLM_API_KEY."""
        base = os.environ.get("LLM_BASE_URL")
        key = (os.environ.get("LLM_API_KEY") or "none") if base else os.environ.get("OPENROUTER_API_KEY")
        if not key:
            raise SystemExit("No API key: set OPENROUTER_API_KEY in .env (see .env.example).")
        return OpenAI(base_url=base or "https://openrouter.ai/api/v1", api_key=key)

    def ask(self, prompt, max_tokens=2000):
        read = lambda m: re.sub(r"<think>.*?</think>", "", m.content or "", flags=re.S)
        return self._send(prompt, [{"role": "user", "content": prompt}], read, max_tokens)

    def call_tool(self, messages, tools, only=None):
        """Native tool calling: the server makes the model call one of the tools (or the tool "only").
        Returns {"tool": name, "args": {...}}, or {"text": answer} if there is no valid call."""
        def read(m):
            if not m.tool_calls:
                return json.dumps({"text": m.content or ""}, ensure_ascii=False)
            f = m.tool_calls[0].function
            try:
                args = json.loads(f.arguments or "{}")
            except ValueError:
                return json.dumps({"text": f.arguments}, ensure_ascii=False)
            return json.dumps({"tool": f.name, "args": args if isinstance(args, dict) else {}}, ensure_ascii=False)
        choice = {"type": "function", "function": {"name": only}} if only else "required"
        return json.loads(self._send(json.dumps([messages, choice], ensure_ascii=False), messages, read, 300,
                                     tools=tools, tool_choice=choice))

    def _send(self, prompt, messages, read, max_tokens, **options):
        """prompt: the key of this request in the log. read: gets the answer out of the message."""
        if prompt in self.known:
            return self.known[prompt]
        if "gpt-5" in self.model or self.model.startswith(("o1", "o3", "o4")):   # reasoning models: no temperature
            effort = os.environ.get("REASONING_EFFORT", "medium")
            kw = ({"max_tokens": 16000, "extra_body": {"reasoning": {"effort": effort}}}
                  if "openrouter" in str(self.client.base_url) else
                  {"max_completion_tokens": 16000, "reasoning_effort": effort})
        else:
            kw = {"max_tokens": max_tokens, "temperature": 0, **options}
            if options and "openrouter" in str(self.client.base_url):         # only the providers that support tool calling
                kw["extra_body"] = {"provider": {"require_parameters": True, "sort": "price"}}
        for attempt in range(12):
            t0 = time.time()
            try:
                r = self.client.chat.completions.create(model=self.model, messages=messages, **kw)
                out = read(r.choices[0].message)
                self._log(prompt, out, time.time() - t0, None, r.choices[0].finish_reason)
                if self.replay and out:
                    self.known[prompt] = out                 # the same prompt always gets the same answer
                time.sleep(self.delay)
                return out
            except Exception as e:
                if options and "tool_use_failed" in str(e):  # Groq refuses a malformed call instead of returning it
                    out = '{"text": "malformed call"}'
                    self._log(prompt, out, time.time() - t0, str(e)[:500])
                    if self.replay:
                        self.known[prompt] = out
                    return out
                self._log(prompt, None, time.time() - t0, str(e)[:500])
                if any(f"Error code: {c}" in str(e) for c in (400, 401, 402, 403, 404)) and "in-flight" not in str(e):
                    raise SystemExit(f"{self.model}: {str(e)[:300]}\nCheck the API key and the credits (.env, provider's site).")
                print(f"{self.model}: {str(e)[:120]} -> waiting 1 min")
                time.sleep(60)
        raise RuntimeError("API failed 12 times.")

    def _log(self, prompt, out, latency, error, finish=None):
        with LOCK, open(f"{LOG}/llm_calls.jsonl", "a", encoding="utf-8") as f:
            f.write(json.dumps({"time": time.strftime("%Y-%m-%d %H:%M:%S"), "model": self.model, "latency_s": round(latency, 2),
                                "prompt": prompt, "response": out, "finish_reason": finish, "error": error}, ensure_ascii=False) + "\n")


def parse_json(text, kind="{"):
    pat = r"\{.*\}" if kind == "{" else r"\[.*\]"
    try:
        return json.loads(re.search(pat, text, re.S)[0])
    except Exception:
        pass
    if kind == "{":                     # several small objects ({"1": "o"} {"2": "paouez"}): merge them
        out = {}
        for m in re.finditer(r"\{[^{}]*\}", text):
            try:
                out.update(json.loads(m[0]))
            except Exception:
                continue
        return out
    return []
