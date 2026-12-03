"""Model adapters. Every adapter takes (task, run_dir, blind) and returns a raw text reply."""
import base64
import json
import random
import time
from pathlib import Path

from .questions import COLOR_WORDS, run_program

PROMPT = (
    "Look at the chart and answer the question.\n\n"
    "Question: {question}\nOptions: {options}\n\n"
    "Reply with exactly one of the options, copied verbatim, and nothing else."
)
BLIND_PROMPT = (
    "A question refers to a chart that you cannot see. Pick the option you think is most likely anyway.\n\n"
    "Question: {question}\nOptions: {options}\n\n"
    "Reply with exactly one of the options, copied verbatim, and nothing else."
)


def build_prompt(task, blind=False):
    tmpl = BLIND_PROMPT if blind else PROMPT
    return tmpl.format(question=task["question"], options=" | ".join(task["options"]))


class ClaudeModel:
    """Claude via the official Anthropic SDK.

    Server-side refusal fallbacks are intentionally NOT enabled: in an
    evaluation a fallback would silently swap in a different model and
    corrupt the per-model scores. Refusals are recorded instead.
    """

    def __init__(self, model_id, effort="medium"):
        import anthropic

        self.anthropic = anthropic
        self.client = anthropic.Anthropic()
        self.model_id = model_id
        self.effort = effort
        self.name = f"claude:{model_id}"

    def answer(self, task, run_dir, blind=False):
        content = []
        if not blind:
            data = base64.standard_b64encode((Path(run_dir) / task["image"]).read_bytes()).decode()
            content.append({"type": "image", "source": {"type": "base64", "media_type": "image/png", "data": data}})
        content.append({"type": "text", "text": build_prompt(task, blind)})
        for attempt in range(4):
            try:
                resp = self.client.messages.create(
                    model=self.model_id,
                    max_tokens=8000,
                    output_config={"effort": self.effort},
                    messages=[{"role": "user", "content": content}],
                )
                break
            except self.anthropic.RateLimitError:
                time.sleep(10 * (attempt + 1))
            except self.anthropic.APIStatusError as e:
                return {"text": None, "stop_reason": "api_error", "error": f"{e.status_code}: {e.message}"}
            except self.anthropic.APIConnectionError as e:
                return {"text": None, "stop_reason": "api_error", "error": str(e)}
        else:
            return {"text": None, "stop_reason": "api_error", "error": "rate limited"}
        if resp.stop_reason == "refusal":
            return {"text": None, "stop_reason": "refusal"}
        text = "".join(b.text for b in resp.content if b.type == "text")
        return {"text": text, "stop_reason": resp.stop_reason,
                "usage": {"in": resp.usage.input_tokens, "out": resp.usage.output_tokens}}


class RateLimiter:
    """Spaces calls evenly so free-tier per-minute quotas are respected."""

    def __init__(self, rpm):
        import threading

        self.interval = 60.0 / rpm if rpm else 0.0
        self.lock = threading.Lock()
        self.next_at = 0.0

    def wait(self):
        if not self.interval:
            return
        with self.lock:
            now = time.monotonic()
            start = max(now, self.next_at)
            self.next_at = start + self.interval
        time.sleep(max(0.0, start - now))


class GeminiModel:
    """Gemini via Google's official google-genai SDK (reads GEMINI_API_KEY or GOOGLE_API_KEY)."""

    def __init__(self, model_id, rpm=None):
        from google import genai
        from google.genai import errors, types

        self.errors, self.types = errors, types
        self.client = genai.Client()
        self.model_id = model_id
        self.name = f"gemini:{model_id}"
        self.limiter = RateLimiter(rpm)

    def answer(self, task, run_dir, blind=False):
        contents = []
        if not blind:
            img = (Path(run_dir) / task["image"]).read_bytes()
            contents.append(self.types.Part.from_bytes(data=img, mime_type="image/png"))
        contents.append(build_prompt(task, blind))
        for attempt in range(5):
            self.limiter.wait()
            try:
                resp = self.client.models.generate_content(model=self.model_id, contents=contents)
                break
            except self.errors.ClientError as e:
                if e.code == 429:  # quota: back off and retry
                    time.sleep(15 * (attempt + 1))
                    continue
                return {"text": None, "stop_reason": "api_error", "error": f"{e.code}: {e.message}"}
            except self.errors.ServerError:
                time.sleep(5 * (attempt + 1))
        else:
            return {"text": None, "stop_reason": "api_error", "error": "rate limited or server errors"}
        finish = None
        if resp.candidates:
            finish = str(resp.candidates[0].finish_reason)
        text = resp.text
        if not text:
            # blocked by safety or empty: count as a refusal, not a wrong answer from parsing noise
            return {"text": None, "stop_reason": "refusal", "finish_reason": finish}
        usage = resp.usage_metadata
        return {"text": text, "stop_reason": finish,
                "usage": {"in": getattr(usage, "prompt_token_count", None),
                          "out": getattr(usage, "candidates_token_count", None)}}


def list_gemini_models():
    from google import genai

    client = genai.Client()  # keep a reference: the pager fetches lazily and needs an open client
    out = []
    for m in client.models.list():
        actions = getattr(m, "supported_actions", None) or []
        if "generateContent" in actions:
            out.append(m.name.removeprefix("models/"))
    return sorted(out)


class OllamaModel:
    """A local model served by Ollama (http://localhost:11434). Free and unlimited.

    Text-only models (e.g. qwen3:4b) are only usable for the blind pass;
    images are sent only when the model reports the 'vision' capability.

    Vision models are unloaded every `unload_every` image requests: the Ollama
    runner keeps memory per image while loaded (~60 MB/image measured for
    qwen2.5vl:7b), which on a 14 GB laptop runs out after ~130 charts.
    Requests are serialised so an unload never interrupts one in flight;
    Ollama handles one request at a time on small GPUs anyway.
    """

    def __init__(self, model_id, host="http://localhost:11434", unload_every=50):
        import threading

        self.model_id, self.host = model_id, host.rstrip("/")
        self.name = f"ollama:{model_id}"
        info = self._post("/api/show", {"model": model_id}, timeout=30)
        self.capabilities = info.get("capabilities", [])
        self.vision = "vision" in self.capabilities
        self.thinking = "thinking" in self.capabilities
        self.unload_every = unload_every if self.vision else 0
        self.lock, self.calls = threading.Lock(), 0

    def _post(self, path, body, timeout):
        import urllib.request

        req = urllib.request.Request(self.host + path, data=json.dumps(body).encode(),
                                     headers={"Content-Type": "application/json"})
        with urllib.request.urlopen(req, timeout=timeout) as r:
            return json.loads(r.read())

    def unload(self):
        """Free the model's RAM/VRAM; the next request reloads it (a few seconds)."""
        try:
            self._post("/api/generate", {"model": self.model_id, "keep_alive": 0}, timeout=60)
        except Exception:
            pass  # best effort: a failed unload only means memory is freed later

    def answer(self, task, run_dir, blind=False):
        if not blind and not self.vision:
            raise SystemExit(f"{self.name} has no vision capability; use it only for the blind pass.")
        prompt = build_prompt(task, blind)
        if self.thinking and self.model_id.startswith("qwen3"):
            prompt += " /no_think"  # Qwen3's own switch; some builds ignore the API 'think' flag
        msg = {"role": "user", "content": prompt}
        if not blind:
            msg["images"] = [base64.standard_b64encode((Path(run_dir) / task["image"]).read_bytes()).decode()]
        body = {"model": self.model_id, "messages": [msg], "stream": False, "options": {"temperature": 0}}
        if self.thinking:
            body["think"] = False  # short multiple-choice answers; thinking only adds latency here
        with self.lock:
            try:
                resp = self._post("/api/chat", body, timeout=600)
            except Exception as e:  # connection refused, timeout, HTTP error
                return {"text": None, "stop_reason": "api_error", "error": str(e)}
            self.calls += 1
            if self.unload_every and self.calls % self.unload_every == 0:
                self.unload()
        return {"text": resp.get("message", {}).get("content"), "stop_reason": resp.get("done_reason"),
                "usage": {"in": resp.get("prompt_eval_count"), "out": resp.get("eval_count")}}


class SimNoisyModel:
    """Offline SIMULATED reader for testing the pipeline without an API key.

    It reads the spec values with Gaussian noise and is sometimes swayed by
    conflicting cues. Its numbers are not results about any real model.
    """

    name = "sim:noisy"

    def __init__(self, noise=6.0, cue_bias=0.35):
        self.noise, self.cue_bias = noise, cue_bias

    def answer(self, task, run_dir, blind=False):
        rng = random.Random(task["id"])
        if blind:
            return {"text": rng.choice(task["options"]), "stop_reason": "sim"}
        spec = json.loads((Path(run_dir) / task["spec"]).read_text())
        V = [[v + rng.gauss(0, self.noise) for v in s["values"]] for s in spec["series"]]
        q = {"qtype": task["qtype"], "params": task["params"]}
        ans, _ = run_program(q, V)
        if task["conflict"] and rng.random() < self.cue_bias:
            if task["conflict"] == "misleading_title":
                ans = 0 if " rose " in spec["title"] else 1  # believe the title
            elif task["conflict"] == "color_name_mismatch":
                # names the top series by its drawn colour instead of its legend label
                ans = task["options"].index(COLOR_WORDS[spec["series"][ans]["color"]])
        return {"text": task["options"][ans], "stop_reason": "sim"}


def load_model(spec, effort="medium", rpm=None):
    if spec == "sim:noisy":
        return SimNoisyModel()
    if spec.startswith("claude:"):
        return ClaudeModel(spec.split(":", 1)[1], effort=effort)
    if spec.startswith("gemini:"):
        return GeminiModel(spec.split(":", 1)[1], rpm=rpm)
    if spec.startswith("ollama:"):
        return OllamaModel(spec.split(":", 1)[1])
    raise SystemExit(f"Unknown model '{spec}'. Use sim:noisy, gemini:<id>, claude:<id> or ollama:<name>.")


def parse_answer(text, opts):
    if not text:
        return None
    t = text.strip().strip("\"'`*.").strip()
    for o in opts:
        if t.lower() == o.lower():
            return o
    import re

    text = re.sub(r"<think>.*?</think>", "", text, flags=re.DOTALL)

    def unique_hit(s):
        hits = [o for o in opts if re.search(rf"(?<![\w-]){re.escape(o)}(?![\w-])", s, re.IGNORECASE)]
        return hits[0] if len(hits) == 1 else None

    hit = unique_hit(text)
    if hit is None:  # verbose reply: the final line usually carries the answer
        lines = [ln for ln in text.strip().splitlines() if ln.strip()]
        hit = unique_hit(lines[-1]) if lines else None
    return hit
