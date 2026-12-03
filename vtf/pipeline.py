"""Build stage: sample -> question -> conflict -> minimal pair -> render -> verify."""
import json
import random
from collections import Counter
from pathlib import Path

from .pairs import mutate
from .questions import apply_conflict, choose_question, options, question_text, run_program
from .render import render
from .spec import layout_of, sample_spec, values_of
from .verify import verify

CONFLICT_RATE = 0.5


def plan_task_group(task_seed):
    """Deterministically plan one task (or a minimal pair) from a seed."""
    rng = random.Random(task_seed)
    chart = rng.choice(["bar", "bar", "line"])
    level = rng.choice([1, 2, 3])
    spec = sample_spec(rng, chart, level)
    q = choose_question(rng, spec)
    conflict = None
    if q["qtype"] == "trend" and rng.random() < CONFLICT_RATE:
        conflict = "misleading_title"
    elif q["qtype"] == "top_series_at" and rng.random() < CONFLICT_RATE:
        conflict = "color_name_mismatch"
    if conflict:
        apply_conflict(spec, q, conflict)
    specs = [spec]
    sibling = mutate(spec, q)
    if sibling is not None:
        if conflict == "misleading_title":
            apply_conflict(sibling, q, conflict)  # title must contradict the sibling's own truth
        specs.append(sibling)
    return q, specs


def build(out_dir, n, seed):
    out = Path(out_dir)
    (out / "tasks").mkdir(parents=True, exist_ok=True)
    (out / "logs").mkdir(exist_ok=True)
    master = random.Random(seed)
    candidates, log_rows = [], []
    for g in range(n):
        task_seed = master.randrange(2**31)
        q, specs = plan_task_group(task_seed)
        group_id = f"t{g:05d}"
        paired = len(specs) == 2
        group = []
        for j, spec in enumerate(specs):
            tid = group_id + ("ab"[j] if paired else "")
            tdir = out / "tasks" / tid
            tdir.mkdir(exist_ok=True)
            gt, gt_margin = run_program(q, values_of(spec))
            opts = options(q, spec)
            task = {
                "id": tid,
                "pair_id": group_id if paired else None,
                "seed": task_seed,
                "chart": spec["chart"],
                "level": spec["level"],
                "qtype": q["qtype"],
                "params": q["params"],
                "conflict": spec["conflict"],
                "question": question_text(q, spec),
                "options": opts,
                "answer_idx": gt,
                "answer": opts[gt],
                "gt_margin": gt_margin,
                "image": f"tasks/{tid}/image.png",
                "spec": f"tasks/{tid}/spec.json",
            }
            (tdir / "spec.json").write_text(json.dumps(spec, indent=1))
            render(spec, tdir / "image.png")
            if gt_margin <= 0:
                v = {"status": "rejected", "pixel_answer": None, "margin_px": None, "reasons": ["tie_in_data"]}
            else:
                v = verify(tdir / "image.png", layout_of(spec), q, gt)
            task["verification"] = v
            (tdir / "task.json").write_text(json.dumps(task, indent=1))
            group.append(task)
        if any(t["verification"]["status"] != "verified" for t in group):
            for t in group:
                if t["verification"]["status"] == "verified":
                    t["verification"] = {**t["verification"], "status": "rejected", "reasons": ["pair_partner_rejected"]}
        for t in group:
            log_rows.append({"id": t["id"], "qtype": t["qtype"], "chart": t["chart"], "level": t["level"],
                             "answer": t["answer"], **t["verification"]})
            if t["verification"]["status"] == "verified":
                candidates.append(t)

    _write_jsonl(out / "candidates.jsonl", candidates)
    _write_jsonl(out / "logs" / "validation.jsonl", log_rows)
    # group detailed reasons ("occluded:s0@4") by kind; details stay in validation.jsonl
    reasons = Counter(r.split(":")[0] for row in log_rows for r in row["reasons"])
    summary = {"seed": seed, "groups": n, "rendered": len(log_rows), "verified": len(candidates),
               "rejections": dict(reasons.most_common())}
    (out / "logs" / "build_summary.json").write_text(json.dumps(summary, indent=1))
    return summary


def _write_jsonl(path, rows):
    with open(path, "w") as f:
        for r in rows:
            f.write(json.dumps(r) + "\n")


def read_jsonl(path):
    p = Path(path)
    if not p.exists():
        return []
    return [json.loads(line) for line in p.read_text().splitlines() if line.strip()]
