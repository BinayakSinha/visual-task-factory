"""Run models over a task set, with an on-disk response cache."""
import hashlib
import json
import threading
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from .models import build_prompt, parse_answer
from .pipeline import read_jsonl


def _slug(name):
    return name.replace(":", "__").replace("/", "_")


class Cache:
    def __init__(self, path):
        self.path = Path(path)
        self.lock = threading.Lock()
        self.data = {r["key"]: r["reply"] for r in read_jsonl(self.path)}

    def key(self, model, task, run_dir, blind):
        h = hashlib.sha256()
        h.update(model.name.encode())
        h.update(build_prompt(task, blind).encode())
        if not blind:
            h.update((Path(run_dir) / task["image"]).read_bytes())
        return h.hexdigest()

    def get(self, k):
        return self.data.get(k)

    def put(self, k, reply):
        with self.lock:
            self.data[k] = reply
            with open(self.path, "a") as f:
                f.write(json.dumps({"key": k, "reply": reply}) + "\n")


def run_model(model, tasks, run_dir, blind=False, workers=8):
    run_dir = Path(run_dir)
    (run_dir / "cache").mkdir(exist_ok=True)
    # one cache file per model, so models can run in parallel processes safely
    cache = Cache(run_dir / "cache" / f"{_slug(model.name)}.jsonl")

    def one(task):
        k = cache.key(model, task, run_dir, blind)
        reply = cache.get(k)
        if reply is None:
            reply = model.answer(task, run_dir, blind=blind)
            if reply.get("stop_reason") != "api_error":
                cache.put(k, reply)
        pred = parse_answer(reply.get("text"), task["options"])
        return {"id": task["id"], "model": model.name, "blind": blind, "prediction": pred,
                "correct": pred == task["answer"], "stop_reason": reply.get("stop_reason"),
                "raw": reply.get("text"), "error": reply.get("error")}

    with ThreadPoolExecutor(max_workers=workers) as ex:
        return list(ex.map(one, tasks))


def in_subset(task, frac):
    """Stable subset by hashing the pair (or task) id: a pair is always kept or dropped
    together, and membership does not depend on which other tasks survive filtering."""
    unit = task["pair_id"] or task["id"]
    return int(hashlib.sha256(unit.encode()).hexdigest(), 16) % 10000 < frac * 10000


def evaluate(run_dir, models, limit=None, subset=1.0, source="tasks"):
    run_dir = Path(run_dir)
    tasks = read_jsonl(run_dir / f"{source}.jsonl")
    if not tasks:
        raise SystemExit(f"No {source}.jsonl - run `build`/`finalize` first.")
    if subset < 1.0:
        tasks = [t for t in tasks if in_subset(t, subset)]
    if limit:
        tasks = tasks[:limit]
    (run_dir / "results").mkdir(exist_ok=True)
    summary = {}
    for model in models:
        rows = run_model(model, tasks, run_dir)
        with open(run_dir / "results" / f"{_slug(model.name)}.jsonl", "w") as f:
            for r in rows:
                f.write(json.dumps(r) + "\n")
        answered = [r for r in rows if r["stop_reason"] != "api_error"]
        acc = sum(r["correct"] for r in answered) / len(answered) if answered else None
        summary[model.name] = {"n": len(rows), "answered": len(answered),
                               "accuracy_on_answered": None if acc is None else round(acc, 4),
                               "api_errors": len(rows) - len(answered)}
    return summary
