"""Static HTML failure report: funnel, accuracy breakdowns, pair consistency, failure gallery."""
import html
import json
from collections import defaultdict
from pathlib import Path

from .pipeline import read_jsonl

CSS = """
:root{--bg:#fff;--fg:#1d1d1f;--muted:#6e6e73;--line:#e3e3e6;--card:#f7f7f8;--good:#1a7f37;--bad:#c62828;--accent:#4363d8}
@media (prefers-color-scheme:dark){:root{--bg:#141416;--fg:#ececef;--muted:#9a9aa2;--line:#2c2c31;--card:#1c1c20;--good:#5cc77a;--bad:#ff7b72;--accent:#8aa2ff}}
body{background:var(--bg);color:var(--fg);font:15px/1.5 system-ui,-apple-system,sans-serif;margin:0;padding:24px 16px}
main{max-width:1100px;margin:0 auto} h1{font-size:26px;margin:0 0 4px} h2{font-size:19px;margin:36px 0 10px}
.muted{color:var(--muted)} table{border-collapse:collapse;width:100%;margin:8px 0;font-variant-numeric:tabular-nums}
th,td{border-bottom:1px solid var(--line);padding:6px 10px;text-align:left} th{font-weight:600;color:var(--muted);font-size:13px}
.wrap{overflow-x:auto} .kpis{display:flex;flex-wrap:wrap;gap:12px;margin:16px 0}
.kpi{background:var(--card);border:1px solid var(--line);border-radius:10px;padding:12px 16px;min-width:150px}
.kpi b{display:block;font-size:24px} .grid{display:grid;grid-template-columns:repeat(auto-fill,minmax(300px,1fr));gap:14px}
.card{background:var(--card);border:1px solid var(--line);border-radius:10px;padding:10px}
.card img{width:100%;border-radius:6px;background:#fff} .bad{color:var(--bad)} .good{color:var(--good)} code{font-size:13px}
"""


def _pct(x):
    return "-" if x is None else f"{100 * x:.1f}%"


def _acc(rows):
    return sum(r["correct"] for r in rows) / len(rows) if rows else None


def _table(headers, rows):
    head = "".join(f"<th>{html.escape(h)}</th>" for h in headers)
    body = "".join("<tr>" + "".join(f"<td>{c}</td>" for c in r) + "</tr>" for r in rows)
    return f'<div class="wrap"><table><thead><tr>{head}</tr></thead><tbody>{body}</tbody></table></div>'


def build_report(run_dir):
    run_dir = Path(run_dir)
    tasks = {t["id"]: t for t in read_jsonl(run_dir / "tasks.jsonl")}
    build = json.loads((run_dir / "logs" / "build_summary.json").read_text())
    funnel = json.loads((run_dir / "logs" / "funnel.json").read_text())
    blind_path = run_dir / "logs" / "blind_summary.json"
    blind = json.loads(blind_path.read_text()) if blind_path.exists() else None
    results, api_errors = {}, {}
    for f in sorted((run_dir / "results").glob("*.jsonl")):
        rows = [r for r in read_jsonl(f) if r["id"] in tasks]
        if rows:
            # API errors (quota, outages) are not answers: exclude them instead of scoring them wrong
            api_errors[rows[0]["model"]] = sum(r["stop_reason"] == "api_error" for r in rows)
            rows = [r for r in rows if r["stop_reason"] != "api_error"]
            if rows:
                results[rows[0]["model"]] = rows

    parts = [f"<!doctype html><html lang=en><head><meta charset=utf-8>"
             f"<meta name=viewport content='width=device-width,initial-scale=1'>"
             f"<title>Visual Task Factory Report</title><style>{CSS}</style></head><body><main>",
             "<h1>Visual Task Factory - evaluation report</h1>",
             f"<p class=muted>Run <code>{html.escape(run_dir.name)}</code>, seed {build['seed']}. "
             "Every task's answer is computed from the scene spec and independently re-derived from the rendered pixels.</p>"]

    # Funnel
    kpi = [("Rendered", build["rendered"]), ("Pixel-verified", build["verified"]),
           ("After blind filter", funnel["after_blind_filter"] if funnel["after_blind_filter"] is not None else "not run"),
           ("Final tasks", funnel["after_balancing"])]
    parts.append('<h2>Generation funnel</h2><div class="kpis">' +
                 "".join(f'<div class="kpi"><span class=muted>{k}</span><b>{v}</b></div>' for k, v in kpi) + "</div>")
    parts.append(_table(["Rejection reason", "Tasks"],
                        [[html.escape(k), v] for k, v in build["rejections"].items()]))
    mb, ma = funnel["majority_answer_rate_before"], funnel["majority_answer_rate_after"]
    parts.append("<p class=muted>Majority-answer rate per question type (how well \"always pick the most common answer\" scores), before vs after balancing:</p>")
    parts.append(_table(["Question type", "Before", "After"], [[q, _pct(mb[q]), _pct(ma.get(q))] for q in mb]))
    if blind:
        parts.append(f"<p class=muted>Blind pass with <code>{html.escape(blind['model'])}</code> (question only, no image):</p>")
        parts.append(_table(["Question type", "Blind accuracy", "Chance"],
                            [[q, _pct(v["blind_acc"]), _pct(v["chance"])] for q, v in blind["by_qtype"].items()]))

    if not results:
        parts.append("<p>No model results yet - run <code>python -m vtf eval</code>.</p>")
    real = {m: rows for m, rows in results.items() if not m.startswith("sim:")}
    if len(real) >= 2:
        common = set.intersection(*({r["id"] for r in rows} for rows in real.values()))
        parts.append("<h2>Head-to-head on common tasks</h2>")
        parts.append(f"<p class=muted>Only the {len(common)} tasks every model answered, so the comparison is fair "
                     "even when quota-limited models ran on a subset.</p>")
        trows = []
        for m, rows in real.items():
            rs = [r for r in rows if r["id"] in common]
            pr = defaultdict(list)
            for r in rs:
                if tasks[r["id"]]["pair_id"]:
                    pr[tasks[r["id"]]["pair_id"]].append(r["correct"])
            full = [v for v in pr.values() if len(v) == 2]
            conf = [r for r in rs if tasks[r["id"]]["conflict"]]
            ctrl = [r for r in rs if not tasks[r["id"]]["conflict"]
                    and tasks[r["id"]]["qtype"] in ("trend", "top_series_at")]
            trows.append([html.escape(m), len(rs), _pct(_acc(rs)),
                          _pct(sum(all(v) for v in full) / len(full) if full else None),
                          _pct(_acc(ctrl)), _pct(_acc(conf))])
        parts.append(_table(["Model", "n", "Accuracy", "Both-in-pair correct",
                             "Control (trend/top series)", "With conflicting cue"], trows))
    for model, rows in results.items():
        sim = model.startswith("sim:")
        parts.append(f"<h2>{html.escape(model)}</h2>")
        if sim:
            parts.append("<p class=bad>Simulated offline reader used to exercise the pipeline. These numbers are not results about any real model.</p>")
        groups = {"qtype": defaultdict(list), "level": defaultdict(list), "chart": defaultdict(list)}
        for r in rows:
            t = tasks[r["id"]]
            for g in groups:
                groups[g][t[g]].append(r)
        # pair consistency
        pairs = defaultdict(list)
        for r in rows:
            if tasks[r["id"]]["pair_id"]:
                pairs[tasks[r["id"]]["pair_id"]].append(r)
        full = [v for v in pairs.values() if len(v) == 2]
        pair_both = sum(all(x["correct"] for x in v) for v in full) / len(full) if full else None
        refusals = sum(r["stop_reason"] == "refusal" for r in rows)
        unparsed = sum(r["prediction"] is None for r in rows)
        parts.append('<div class="kpis">' + "".join(
            f'<div class="kpi"><span class=muted>{k}</span><b>{v}</b></div>' for k, v in [
                ("Tasks answered", len(rows)), ("Accuracy", _pct(_acc(rows))),
                ("Both-in-pair correct", _pct(pair_both)), ("Pairs", len(full)),
                ("Unparsed / refusals", f"{unparsed} / {refusals}"),
                ("API errors (excluded)", api_errors.get(model, 0))]) + "</div>")
        for g, title in [("qtype", "Question type"), ("level", "Difficulty level"), ("chart", "Chart type")]:
            parts.append(_table([title, "n", "Accuracy"],
                                [[html.escape(str(k)), len(v), _pct(_acc(v))] for k, v in sorted(groups[g].items(), key=lambda kv: str(kv[0]))]))
        # conflict vs control within the same question types
        conf_rows = []
        for kind, qtype in [("misleading_title", "trend"), ("color_name_mismatch", "top_series_at")]:
            c = [r for r in rows if tasks[r["id"]]["conflict"] == kind]
            ctrl = [r for r in rows if tasks[r["id"]]["qtype"] == qtype and not tasks[r["id"]]["conflict"]]
            conf_rows.append([kind, f"{_pct(_acc(ctrl))} (n={len(ctrl)})", f"{_pct(_acc(c))} (n={len(c)})"])
        parts.append("<p class=muted>Conflicting cues: accuracy on the same question type with a neutral vs a contradicting title/legend.</p>")
        parts.append(_table(["Conflict", "Control", "With conflict"], conf_rows))
        fails = [r for r in rows if not r["correct"]][:12]
        if fails:
            parts.append('<h2 style="font-size:16px">Failure gallery</h2><div class="grid">')
            for r in fails:
                t = tasks[r["id"]]
                parts.append(f'<div class="card"><img loading=lazy src="{t["image"]}" alt="chart {t["id"]}">'
                             f'<div><b>{html.escape(t["question"])}</b></div>'
                             f'<div class=good>Truth: {html.escape(t["answer"])}</div>'
                             f'<div class=bad>Model: {html.escape(str(r["prediction"] or r["raw"]))}</div>'
                             f'<div class=muted>{t["id"]} · {t["qtype"]} · level {t["level"]}'
                             f'{" · " + t["conflict"] if t["conflict"] else ""} · pixel margin {t["verification"]["margin_px"]}px</div></div>')
            parts.append("</div>")
    parts.append("</main></body></html>")
    out = run_dir / "report.html"
    out.write_text("\n".join(parts))
    return out
