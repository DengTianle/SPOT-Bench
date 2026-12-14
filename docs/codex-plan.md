# SPOT-Bench with Codex CLI

`run_codex.py` defaults to the [Section 5 first-match sweep](https://arxiv.org/html/2604.24317v2#S5)
for PNR and ABD, following `soclaas-run` at `43b6164`. The default input is
**64 frames packed into four 4×4 JPEG grids**, matching the Qwen setup.
Use `--protocol streaming` to reproduce the earlier sliding-window experiment.

## Setup

Run from the repository root with Python 3.10+ and [the dataset](../data/README.md).
The selected task needs `data/pnr.json` or `data/abd.json` and the corresponding
`data/videos/<id>.mp4` files. Pass `--data /path/to/data` for another location.
PyAV provides the Section 5 decoder. No GPU or OpenAI Python SDK is required.

```bash
# Create the environment only if it doesn't already exist
uv venv .spot-env
uv pip install --python .spot-env/bin/python 'av>=13' numpy pillow tqdm
source .spot-env/bin/activate
```

## Preview and run

Preview the video IDs, number of annotated responses (slots) and upper bound
on CLI calls offline. This reads annotations and MP4 metadata without logging in,
sending requests or creating results. Defaults are `--task PNR --n 1 --seed 42
--model gpt-6.1-terra --reasoning-effort low`. Use `--all` for a full task split.
Keep the annotations, seed and subset size identical for comparisons.

```bash
python run_codex.py --task PNR
python run_codex.py --task ABD --n 4 --images-per-request 8
```

Live runs require a ChatGPT login and a Codex CLI with image input, JSON events,
`--ephemeral` and `--ignore-user-config`. The optional `--check` sends one
synthetic request to verify the first and last frame colors. It uses no dataset.
Before running `--live`, confirm that you can send the questions and sampled
images to OpenAI. Use a new output directory for each run.

```bash
codex login status
# If needed, run codex login --device-auth
python run_codex.py --check
python run_codex.py --task PNR --live --max-calls 50 --out results/codex/pnr

python run_codex.py --check --images-per-request 8
python run_codex.py --task ABD --n 4 --images-per-request 8 \
    --live --max-calls 200 --out results/codex/abd-8
```

`--max-calls` is required for live benchmarks and counts `codex exec` invocations
in the current job. Codex handles its own token limits and internal retries.
The runner sets no token cap and makes no extra attempts on failure.
`--timeout` defaults to 300 seconds per process. Use `--reasoning-effort` with
a value supported by the chosen model.

## Resume and inspect

If a job reaches its call budget with work left, times out or receives an
incomplete turn, it exits nonzero. Repeat the same command with `--resume` to
continue at the first unanswered second. You can change the budget and timeout.
Use a new directory to change model, reasoning effort, input layout or subset.
Keep video files unchanged and use one writer per directory.

```bash
python run_codex.py --task PNR --live --max-calls 50 --out results/codex/pnr --resume
python scripts/inspect_section5.py results/codex/pnr --sort latency --top 10
python scripts/inspect_section5.py results/codex/pnr --slot 1 --full
```

- `settings.json` records the selected videos, annotation digest, model, timing and image layout.
- Each `slot_*.json` stores one annotation, eligible seconds, answers, durations,
  available token counts, failures and score. The runner saves each completed
  answer atomically. An interrupted call without a saved answer can be repeated.
  Log slot 1 corresponds to `slot_000000.json`. Keep these files private.
- `summary.json` appears only when the full subset is complete. Compare
  **`t_score_at_1_pct`** per task. Scoring is local. No judge or separate scoring step is needed.

## Protocol details

Each annotated response gets an independent sweep, including both boundaries
of an ABD turn. Eligible seconds run from question onset through clip end at
1 Hz, restricted to [timeliness](../evals/config.py) of at least 0.05.
The first matching single-word answer ends the sweep and earns that second's
timeliness. Unmatched slots and slots with no eligible seconds contribute zero.
T-score@1 is the mean over all slots, expressed as a percentage. Early stopping
suppresses false positives, so this protocol does not report T-F1.

At second `t`, sample uniformly from `max(0, t - 60)` through `t`, taking the
last displayed frame at or before each sample. Early windows can repeat frames.
The [Qwen prompt](../model_wrappers/qwen_vl.py) contains only the current question
and instructions. It omits gold annotations, earlier answers and future frames.
Frame JPEGs have a maximum long edge of 512 pixels and quality 85. Grids use
quality 85 with a maximum long edge of 1024 pixels. Read each grid left to
right, then top to bottom. Report the image count with the results.

| `--images-per-request` | Rows × columns per image |
| --- | --- |
| 1 | 8 × 8 |
| 2 | 4 × 8 |
| **4 (default)** | **4 × 4** |
| 8 | 2 × 4 |
| 16 | 2 × 2 |
| 32 | 1 × 2 |
| 64 | Individual frames |

Each decision uses a fresh ephemeral CLI process in a temporary directory.
The wrapper strips API key variables, ignores user configuration, requests
a read-only sandbox, disables web search and rejects tool events. This does
not isolate all readable files. Use a trusted account and separate filesystem
isolation for adversarial inputs. CLI diagnostics go to stderr. Only a completed
turn with a nonempty final answer and successful exit counts. Latency includes
startup and networking and does not advance simulated video time. Codex system
instructions, decoding and image processing can differ from Qwen.

## Original streaming pilot

`--protocol streaming` uses the Qwen sliding window at 2 FPS, up to eight PNGs
per decision, and the original `score.py` evaluation at K=5. It requires FFmpeg
5.1+ and ffprobe. The full preflight must fit within `--max-calls` for live runs.
This mode has no resume or image packing options. It writes `settings.json`,
`subset.json`, `pnr_Codex.json` and `Codex_PNR.json` (or ABD equivalents).

```bash
python run_codex.py --protocol streaming --task PNR
python run_codex.py --protocol streaming --task PNR --out results/streaming --live --max-calls 75
```
