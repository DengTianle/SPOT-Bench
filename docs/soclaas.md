# SPOT-Bench Section 5 on NUS SoCLaaS

This runner evaluates ABD and PNR with SoCLaaS chat models that accept image inputs.
It implements the [Section 5 first-match sweep and Table 4 metric](https://arxiv.org/html/2604.24317v2#S5).
The existing `inference.py` and `run_codex.py` streaming experiments are separate.

## Prepare the cluster

Run from the SPOT-Bench repository root with Python 3.10+ (tested on 3.12).
A CPU node with HTTPS access to the SoCLaaS gateway is enough. The PyAV wheels
include the video decoder. The OpenAI SDK talks to the NUS endpoint.

```bash
python3 -m venv .spot-env
.spot-env/bin/python -m pip install -r requirements-soclaas.txt
```

Place `abd.json`, `pnr.json` and `videos/<id>.mp4` under `data/` as described
in [the dataset guide](../data/README.md). Use `--data /path/to/data` for a
shared dataset. Before running live, confirm your dataset permissions cover
sending sampled frames and question text to the school service.

## Store the key once

Create a personal key in the [NUS SoCLaaS portal](https://soclaas-portal.comp.nus.edu.sg/)
from the NUS network. Revoke any key previously pasted into chat. In an interactive
**Bash** shell on the cluster, run the following and paste the replacement key
at the hidden prompt. The file contains only the key, on one line.

```bash
set +x
umask 077
mkdir -p "$HOME/.config/soclaas"
chmod 700 "$HOME/.config/soclaas"
read -rsp 'New SoCLaaS key: ' key
printf '\n'
printf '%s\n' "$key" > "$HOME/.config/soclaas/api_key"
chmod 600 "$HOME/.config/soclaas/api_key"
unset key SOCLAAS_API_KEY
```

The [job wrapper](../scripts/soclaas.sh) loads this file on the compute node for
`--list-models`, `--check`, `--diagnose` or `--live`. The file must be accessible there. An existing
`SOCLAAS_API_KEY` from a cluster secret manager takes precedence. The wrapper
sets `SOCLAAS_BASE_URL=https://soclaas-api.comp.nus.edu.sg/v1`. If using Python
directly, export those two variables yourself. Pass `--model` explicitly to
override `SOCLAAS_MODEL=default`. Keep keys out of Git, job arguments and logs.

## Find and test a model

Use the exact ID from [the model catalogue](https://soclaas.comp.nus.edu.sg/guides/api.html).
Any listed chat model can be selected. Chat support alone does not confirm
vision support. Test each candidate before running inference. For example, if
`glm-5.3-flash` appears in the list, use it anywhere you would use a Qwen ID.

```bash
bash scripts/soclaas.sh --list-models
bash scripts/soclaas.sh --model glm-5.3-flash --check
bash scripts/soclaas.sh --model qwen4:35b --check
bash scripts/soclaas.sh --model deepseek-v4.1-flash --check
```

`--list-models` only reads the catalogue. Each `--check` validates the ID
then sends **one** chat request with 64 synthetic images to test support for
ordered image inputs. No dataset files are needed. A pass checks the first
and last colors. Actual frame payloads can be larger. If a model is missing,
check the IDs enabled for your key. For HTTP 400/413 check the provider's
image count, context and request size limits. For 401/403 check credentials
and access. For 429 wait for quota to recover before resuming. The runner
never substitutes another model or silently drops frames.

### Diagnose a rejected request

```bash
bash scripts/soclaas.sh --model qwen4:35b --diagnose
```

This makes up to three synthetic chat requests, stopping at the first failure.
It prints a sanitized gateway message when available. Live runs suppress
free-form error messages because they could contain private dataset content.

1. A failure on text alone points to the selected endpoint or chat parameters.
2. If text works but a single image fails, check the deployment's image support.
3. If one image passes but 64 fail, inspect the error for image count, context
   length or payload size limits. Account quota and per-request limits are separate.

Only for case 3, try an **alternative input format** with the same 64 timestamps.

```bash
bash scripts/soclaas.sh --model qwen4:35b --check --images-per-request 4
```

Use the same `--images-per-request 4` on the benchmark command with a new output
directory. Values 16, 4 and 1 group the frames into 2×2, 4×4 and 8×8 grids
respectively, read left to right then top to bottom. Each grid has a maximum
long edge of 1024 pixels. The default 64 sends one image per frame. The grid
format changes spatial detail and prompting, so report grid results separately
and use matching settings for comparisons. Checkpoints cannot mix formats.

## Pilot all four combinations

Preview the maximum chat calls offline. The default subset is one video per
task with seed 42. Identical annotations, seed and subset size select the same
videos for both models.

```bash
for task in ABD PNR; do
    for model in qwen4:35b deepseek-v4.1-flash; do
        bash scripts/soclaas.sh --model "$model" --task "$task" --n 1
    done
done
```

Once the checks pass, run the pilots. Use a fresh output directory for each
combination. For a full split, replace `--n 1` with `--all` in both loops,
choose a separate output prefix, and set your call budget from the preview.

```bash
for task in ABD PNR; do
    for model in qwen4:35b deepseek-v4.1-flash; do
        bash scripts/soclaas.sh --model "$model" --task "$task" --n 1 \
            --live --max-calls 50 --out "results/pilot/$model/$task"
    done
done
```

For Slurm, submit from the repository root on a shared filesystem. Adjust
account, partition and time limit to your cluster. This example runs one
combination. Put scheduler options before the script name.

```bash
sbatch --cpus-per-task=2 --mem=4G --time=02:00:00 scripts/soclaas.sh \
    --model qwen4:35b --task ABD --n 1 --live --max-calls 50 --out results/slurm/qwen-abd
```

The cap (default 50) applies to chat requests per invocation. The model list
request is separate. SDK retries are disabled. Reaching the cap with work left
exits nonzero. After a time limit, API error or budget stop, run the same
command with `--resume` appended. Completed answers are checkpointed after
each call. An interrupted request without a saved answer can be repeated.
Use one writer per directory. Do not change videos in place during a run.

## Read the results

`summary.json` appears only once the whole subset is scored. Compare
`t_score_at_1_pct` across models for each task. The mean includes zero for
every unmatched slot. `settings.json` records the model, subset and timing
parameters. Each `slot_*.json` records the annotation, eligible seconds,
answers, request latency and fractional score. Keep these files private.
Scoring is local and needs no judge or separate `score.py` step.

- Each annotated response is swept independently, including both boundaries
  of a two-response ABD turn. The paper describes the window as positive
  timeliness. We implement that using the [released scorer](../evals/config.py)
  cutoff of 0.05, including the Gaussian shoulders. We use integer video
  seconds from query onset through clip end. No eligible seconds yields zero.
- Each fresh request has 64 chronological JPEGs followed by the current
  question in the repository's [Qwen detection prompt](../model_wrappers/qwen_vl.py).
  The model receives no gold timestamps, response labels from the annotations,
  previous responses or future frames. We sample uniformly from
  `max(0, t - 60)` through `t`, using the last displayed frame at each sample.
  Short prefixes can repeat frames. JPEG quality 85 and a maximum long edge
  of 512 pixels are adapter choices. The gateway can apply further processing.
- The first single-word answer matching the repository's detection rules
  stops that slot. The score is its timeliness at that second. Misses score
  zero. Truncated or empty API responses stop the run for diagnosis. The
  simulated clock excludes network latency. Section 5 reports T-score@1 only,
  since early stopping suppresses false positives.
