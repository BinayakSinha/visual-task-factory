"""Quality filters applied after verification.

1. Blind filter: a model answers each question WITHOUT the image. Items it
   gets right are guessable from wording or priors and are dropped. A
   minimal pair is dropped only if BOTH twins are answered correctly blind:
   the twins share a question but have different answers, so a constant
   guess always gets exactly one right; the pair itself defeats guessing. Per-question-type blind accuracy vs chance is logged.
2. Answer balancing: per question type, cap how often each answer occurs so
   "always pick the most common answer" scores close to chance.
"""
import json
import math
import random
from collections import Counter, defaultdict
from pathlib import Path

from .evaluate import run_model
from .pipeline import _write_jsonl, read_jsonl
from .questions import BINARY


def _units(tasks):
    groups = defaultdict(list)
    for t in tasks:
        groups[t["pair_id"] or t["id"]].append(t)
    return list(groups.values())


def blind_pass(run_dir, model):
    run_dir = Path(run_dir)
    tasks = read_jsonl(run_dir / "candidates.jsonl")
    rows = run_model(model, tasks, run_dir, blind=True)
    _write_jsonl(run_dir / "logs" / "blind.jsonl", rows)
    by_q = defaultdict(list)
    for t, r in zip(tasks, rows):
        by_q[t["qtype"]].append((r["correct"], 1 / len(t["options"])))
    report = {q: {"n": len(v), "blind_acc": round(sum(c for c, _ in v) / len(v), 3),
                  "chance": round(sum(ch for _, ch in v) / len(v), 3)} for q, v in sorted(by_q.items())}
    (run_dir / "logs" / "blind_summary.json").write_text(json.dumps({"model": model.name, "by_qtype": report}, indent=1))
    return report


def _majority_rate(tasks):
    by_q = defaultdict(Counter)
    for t in tasks:
        by_q[t["qtype"]][t["answer_idx"]] += 1
    return {q: round(c.most_common(1)[0][1] / sum(c.values()), 3) for q, c in sorted(by_q.items())}


def _balance(units, seed):
    rng = random.Random(seed)
    by_q = defaultdict(lambda: defaultdict(list))
    kept = []
    for u in units:
        if u[0]["qtype"] in BINARY and len(u) == 2:
            kept.append(u)  # a binary minimal pair holds one of each answer: already balanced
        else:
            by_q[u[0]["qtype"]][u[0]["answer_idx"]].append(u)
    for qtype, by_ans in sorted(by_q.items()):
        counts = [len(v) for v in by_ans.values()]
        if qtype in BINARY:
            cap = min(counts) if len(counts) == 2 else 0
        else:
            cap = max(1, math.ceil(1.5 * sum(counts) / len(counts)))
        for ans in sorted(by_ans):
            us = by_ans[ans][:]
            rng.shuffle(us)
            kept.extend(us[:cap])
    return kept


def finalize(run_dir, seed=0):
    run_dir = Path(run_dir)
    cands = read_jsonl(run_dir / "candidates.jsonl")
    funnel = {"verified": len(cands)}
    blind = {r["id"]: r for r in read_jsonl(run_dir / "logs" / "blind.jsonl")}
    units = _units(cands)
    if blind:
        units = [u for u in units if not all(blind.get(t["id"], {}).get("correct") for t in u)]
        funnel["after_blind_filter"] = sum(len(u) for u in units)
    else:
        funnel["after_blind_filter"] = None  # blind pass not run
    before = [t for u in units for t in u]
    units = _balance(units, seed)
    final = sorted((t for u in units for t in u), key=lambda t: t["id"])
    funnel["after_balancing"] = len(final)
    funnel["majority_answer_rate_before"] = _majority_rate(before)
    funnel["majority_answer_rate_after"] = _majority_rate(final)
    _write_jsonl(run_dir / "tasks.jsonl", final)
    (run_dir / "logs" / "funnel.json").write_text(json.dumps(funnel, indent=1))
    return funnel
