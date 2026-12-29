"""OpenAI-compatible client (OpenRouter by default, Groq, OpenAI) with rate-limit handling and a trace of every call."""
import json, os, re, threading, time
from openai import OpenAI

LOG = os.environ.get("BKG_LOGS", "logs")
LOCK = threading.Lock()                                  # the ReAct agent calls the LLM from several threads


class LLM:
    def __init__(self, model=None):
        # run.py sets LLM_BASE_URL, LLM_MODEL and LLM_API_KEY; without them: Llama 3.1 8B on OpenRouter
        base = os.environ.get("LLM_BASE_URL")
        key = os.environ.get("LLM_API_KEY" if base else "OPENROUTER_API_KEY")
        if not key:
            raise SystemExit("No API key: set OPENROUTER_API_KEY in .env (see .env.example).")
        self.model = model or (os.environ["LLM_MODEL"] if base else "meta-llama/llama-3.1-8b-instruct")
        self.client = OpenAI(base_url=base or "https://openrouter.ai/api/v1", api_key=key)
        self.delay = float(os.environ.get("LLM_DELAY", 1))   # pause between calls; rate-limit errors are waited out anyway
        os.makedirs(LOG, exist_ok=True)

    def ask(self, prompt, max_tokens=2000):
        if "gpt-5" in self.model or self.model.startswith(("o1", "o3", "o4")):   # reasoning models: no temperature
            effort = os.environ.get("REASONING_EFFORT", "medium")
            kw = ({"max_tokens": 16000, "extra_body": {"reasoning": {"effort": effort}}}
                  if "openrouter" in str(self.client.base_url) else
                  {"max_completion_tokens": 16000, "reasoning_effort": effort})
        elif "gpt-oss" in self.model:
            kw = {"max_tokens": 3000, "temperature": 0, "reasoning_effort": "low"}
        else:
            kw = {"max_tokens": max_tokens, "temperature": 0}
        content = prompt + (" /no_think" if "qwen" in self.model.lower() else "")
        for attempt in range(12):
            t0 = time.time()
            try:
                r = self.client.chat.completions.create(model=self.model, messages=[{"role": "user", "content": content}], **kw)
                out = re.sub(r"<think>.*?</think>", "", r.choices[0].message.content or "", flags=re.S)
                self._log(prompt, out, time.time() - t0, None, r.choices[0].finish_reason)
                time.sleep(self.delay)
                return out
            except Exception as e:
                self._log(prompt, None, time.time() - t0, str(e)[:500])
                if any(f"Error code: {c}" in str(e) for c in (400, 401, 402, 403, 404)):
                    raise SystemExit(f"{self.model}: {str(e)[:300]}\nCheck the API key and the credits (.env, provider's site).")
                m = re.search(r"try again in (?:(\d+)m)?([\d.]+)s", str(e))   # Groq says how long to wait
                wait = int(m[1] or 0) * 60 + float(m[2]) + 5 if m else 60
                print(f"{self.model}: {str(e)[:120]} -> waiting {wait / 60:.0f} min")
                time.sleep(wait)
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
