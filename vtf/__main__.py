"""CLI: python -m vtf {build,blind,finalize,eval,report,demo,models}"""
import argparse
import json
import os
from pathlib import Path

from .evaluate import evaluate
from .filters import blind_pass, finalize
from .models import list_gemini_models, load_model
from .pipeline import build
from .report import build_report

DEFAULT_MODEL = "gemini:gemini-2.5-flash"


def load_dotenv(path=".env"):
    """Minimal .env loader: KEY=value lines; never overrides variables already set."""
    p = Path(path)
    if not p.exists():
        return
    for line in p.read_text().splitlines():
        line = line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, val = line.split("=", 1)
        os.environ.setdefault(key.strip().removeprefix("export ").strip(), val.strip().strip("\"'"))


def main():
    load_dotenv()
    ap = argparse.ArgumentParser(prog="vtf", description="Visual Task Factory")
    sub = ap.add_subparsers(dest="cmd", required=True)

    b = sub.add_parser("build", help="sample, render and pixel-verify tasks")
    b.add_argument("--out", required=True)
    b.add_argument("--n", type=int, default=300, help="task groups (each may yield a minimal pair)")
    b.add_argument("--seed", type=int, default=7)

    bl = sub.add_parser("blind", help="answer questions without the image to find guessable items")
    bl.add_argument("--run", required=True)
    bl.add_argument("--model", default=DEFAULT_MODEL)
    bl.add_argument("--rpm", type=float, default=10, help="max requests per minute (free tiers are low)")

    f = sub.add_parser("finalize", help="drop guessable items and balance answers")
    f.add_argument("--run", required=True)
    f.add_argument("--seed", type=int, default=0)

    e = sub.add_parser("eval", help="evaluate models on the final task set")
    e.add_argument("--run", required=True)
    e.add_argument("--models", nargs="+", default=[DEFAULT_MODEL])
    e.add_argument("--effort", default="medium", choices=["low", "medium", "high", "xhigh", "max"],
                   help="Claude only")
    e.add_argument("--rpm", type=float, default=10, help="max requests per minute per model")
    e.add_argument("--limit", type=int)
    e.add_argument("--subset", type=float, default=1.0,
                   help="stable fraction of task pairs to evaluate (e.g. 0.5 for quota-limited models)")
    e.add_argument("--source", choices=["tasks", "candidates"], default="tasks",
                   help="'candidates' evaluates all verified tasks before filtering")

    r = sub.add_parser("report", help="write report.html")
    r.add_argument("--run", required=True)

    d = sub.add_parser("demo", help="offline end-to-end run with the simulated reader")
    d.add_argument("--out", default="runs/demo")
    d.add_argument("--n", type=int, default=150)
    d.add_argument("--seed", type=int, default=7)

    sub.add_parser("models", help="list Gemini models your key can use")

    a = ap.parse_args()
    if a.cmd == "build":
        print(json.dumps(build(a.out, a.n, a.seed), indent=1))
    elif a.cmd == "blind":
        print(json.dumps(blind_pass(a.run, load_model(a.model, effort="low", rpm=a.rpm)), indent=1))
    elif a.cmd == "finalize":
        print(json.dumps(finalize(a.run, a.seed), indent=1))
    elif a.cmd == "eval":
        models = [load_model(m, effort=a.effort, rpm=a.rpm) for m in a.models]
        print(json.dumps(evaluate(a.run, models, a.limit, a.subset, a.source), indent=1))
    elif a.cmd == "report":
        print(build_report(a.run))
    elif a.cmd == "demo":
        print(json.dumps(build(a.out, a.n, a.seed), indent=1))
        print(json.dumps(finalize(a.out), indent=1))
        print(json.dumps(evaluate(a.out, [load_model("sim:noisy")]), indent=1))
        print(build_report(a.out))
    elif a.cmd == "models":
        print("\n".join(list_gemini_models()))


if __name__ == "__main__":
    main()
