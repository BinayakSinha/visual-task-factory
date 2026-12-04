# Visual Task Factory

A reusable pipeline that generates chart-understanding tasks for multimodal AI,
**proves every answer twice**, filters out questions that can be answered
without looking, and pairs each task with a twin that differs by one data value
so the answer flips. The output is a clean, balanced task set and a report
showing where models succeed and where they struggle.

Built for the Innodata AI Hackathon 2026, Visual Task Factory track.

## Results (run `runs/main`, seed 7)

The full run is committed in [`runs/main/`](runs/main): every rendered task
(including rejected ones, with reasons in `logs/validation.jsonl`), the final
`tasks.jsonl`, per-model results and [`report.html`](runs/main/report.html).

Funnel: 579 rendered → 536 pixel-verified → 509 after the blind filter → **491 final tasks**.
A text-only model answering without the image (qwen3:4b) scored at chance on every question type.

On the 263 tasks every model answered (Gemini models ran on a stable half of the set because of free-tier quotas):

| | gemini-2.5-flash | gemini-3.5-flash-lite | qwen2.5vl:7b (local) | qwen2.5vl:3b (local) |
|---|---|---|---|---|
| Accuracy | **95.4%** | 95.1% | 87.1% | 81.4% |
| Both tasks of a minimal pair correct | **92.3%** | 90.8% | 79.2% | 71.5% |
| "How many are greater than X" | **96.8%** | **96.8%** | 48.4% | 19.4% |
| Trend, title contradicts the data | **94.4%** | 88.9% | 77.8% | 66.7% |

Counting is where model scale and reasoning matter most; a misleading title pulls
small models away from what the chart shows.

## Why it is different

| Problem with naive synthetic VQA | What this pipeline does |
|---|---|
| The answer key is only as good as the generator; rendering bugs (overlaps, invisible bars, near-ties) silently produce wrong or unanswerable items | **Independent pixel verification**: the verifier never sees data values. It measures bar heights / line markers straight from the PNG, re-runs the question, and rejects the task if the pixel answer disagrees, the decisive difference is under 4-6 px, or an element is missing or occluded |
| Many questions can be guessed from wording or priors | **Blind filter**: a model answers each question *without the image*; items it gets right are dropped (a minimal pair only if both twins are guessed right, since one guess always hits one twin). Blind accuracy vs chance is logged per question type |
| Skewed answer distributions let "always say Yes" score well | **Answer balancing** per question type; majority-answer rate is reported before and after |
| Random variety does not show *why* a model fails | **Minimal pairs**: one value is edited so the answer flips. "Both-in-pair correct" separates real reading from lucky guessing |
| Benchmarks rarely test whether models trust what they see | **Conflicting cues**: a title that claims the opposite trend, or series named after colours they are not drawn in. Accuracy with vs without the conflict is reported |

## Architecture

```
seed ─► scene spec (JSON) ─► renderer (matplotlib, deterministic)
             │                     │
             ▼                     ▼
   question program ──► ground truth      pixel verifier (sees layout only)
             │                     └──► pixel answer + margin ──► verified / rejected (+ reason)
             ▼
   minimal-pair mutator (1 value edit, answer flips)
             │
             ▼
   blind filter (no image) ─► answer balancing ─► tasks.jsonl
             │
             ▼
   eval harness (Gemini / Claude adapters, cached) ─► report.html
```

- `vtf/spec.py` – scene spec sampler, 3 difficulty levels (categories, series, value gaps, gridlines, labels, rotation)
- `vtf/questions.py` – 8 question types as programs over a value matrix; conflict injection
- `vtf/render.py` – deterministic renderer (fixed DPI, no antialiasing on data marks, stripped PNG metadata)
- `vtf/verify.py` – independent pixel verifier
- `vtf/pairs.py` – minimal-pair mutator
- `vtf/filters.py` – blind filter and answer balancing
- `vtf/models.py`, `vtf/evaluate.py` – Gemini and Claude adapters, rate limiting, cached parallel evaluation
- `vtf/report.py` – static HTML report

Question types: highest / lowest / second-highest category, pairwise comparison,
"how many are higher than X", top series at a category, trend direction, and
"is A above B everywhere". Chart types: single and grouped bar, single and
multi-series line.

## Task package format

Each task lives in `runs/<run>/tasks/<id>/`:

- `image.png` – the chart
- `spec.json` – the full scene spec (data, colours, layout, conflict)
- `task.json` – question, options, answer, question type and parameters, difficulty, pair id, and the verification record (`pixel_answer`, `margin_px`, `reasons`)

`tasks.jsonl` is the final, filtered and balanced manifest. Logs in `logs/`:
`validation.jsonl` (every rendered task with its verification outcome),
`build_summary.json`, `blind.jsonl`, `blind_summary.json`, `funnel.json`.

## Setup

```bash
python3 -m venv .venv
.venv/bin/pip install -r requirements.txt
```

## Run

Offline demo (no API key; uses a **simulated** reader so you can see the whole pipeline):

```bash
.venv/bin/python -m vtf demo --out runs/demo
```

Real run. Put API keys in a `.env` file in the project root (it is gitignored
and loaded automatically):

```
GEMINI_API_KEY=...
ANTHROPIC_API_KEY=...   # optional
```

List the Gemini models your key can use, then run the pipeline:

```bash
.venv/bin/python -m vtf models
.venv/bin/python -m vtf build --out runs/main --n 300 --seed 7
.venv/bin/python -m vtf blind --run runs/main --model gemini:gemini-2.5-flash-lite
.venv/bin/python -m vtf finalize --run runs/main
.venv/bin/python -m vtf eval --run runs/main --models gemini:gemini-2.5-flash gemini:gemini-2.5-flash-lite
.venv/bin/python -m vtf report --run runs/main
```

Model ids are `gemini:<id>` (Google google-genai SDK), `claude:<id>`
(Anthropic SDK) or `ollama:<name>` (a local model served by Ollama: free and
unlimited; text-only models such as `ollama:qwen3:4b` are used for the blind
pass, vision models can also be evaluated). `--rpm` caps requests per minute per model (default 10, for
free tiers); `--limit 50` evaluates a subset first.

Local vision models tested on a laptop (RTX 3050 6 GB, 14 GB RAM):
`ollama:qwen2.5vl:3b` (fast) and `ollama:qwen2.5vl:7b` (about 4.6 s per chart,
split about 66% GPU / 34% CPU). The Ollama runner holds about 60 MB per image while a
model stays loaded, so the adapter unloads a vision model every 50 images
(a reload costs a few seconds); without that, the 7B run exhausted memory
after about 130 charts.

Responses are cached in `runs/<run>/cache/<model>.jsonl`, so re-running is free.
Blocked or empty replies and refusals are counted separately from wrong
answers. Claude's server-side refusal fallbacks are deliberately off: in an
evaluation, silently switching to another model would corrupt per-model scores.

## Tests

```bash
.venv/bin/python -m unittest -v
```

Checks: same seed gives identical tasks and identical pixels; the verifier
accepts most tasks; every verified task's pixel answer matches ground truth;
every minimal pair differs in exactly one value and has a different answer.

## Honest limits

- The verifier shares the question logic with the ground-truth path; what it
  independently checks is the data path (spec → pixels). It needs layout
  knowledge (category count, series colours, plotting order), not values.
- Questions are relational (ordering, comparison, trend), which can be checked
  from geometry. Exact value reading would need OCR of axis labels.
- The `sim:noisy` model exists only to exercise the pipeline offline; its
  numbers say nothing about real models.

## Next steps

- Adaptive difficulty: raise difficulty knobs on the axes where a model still passes, to find its breaking point
- More domains on the same spec → render → verify pattern: tables, scatter plots, simple diagrams

## License

MIT, see [LICENSE](LICENSE).
