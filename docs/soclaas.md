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
then sends **one** chat request with 64 synthetic frames to test support for
ordered image inputs. No dataset files are needed. A pass checks the first
and last colors. Actual frame payloads can be larger. If a model is missing,
check the IDs enabled for your key. For HTTP 400/413 check the provider's
image count, context and request size limits. For 401/403 check credentials
and access. For 429 wait for quota to recover before resuming. The runner
never substitutes another model or silently drops frames.

### Diagnose a rejected request

```bash
bash scripts/soclaas.sh --model deepseek-v4.1-flash --diagnose
```

This makes up to three synthetic chat requests, stopping at the first failure.
It prints a sanitized gateway message when available. Live runs suppress
free-form error messages because they could contain private dataset content.

1. A failure on text alone points to the selected endpoint or chat parameters.
2. If text works but a single image fails, check the deployment's image support.
3. If one image passes but the 64-frame request fails, inspect the error for image count, context
   length or payload size limits. Account quota and per-request limits are separate.

### Four-image Qwen deployment

The `qwen4:35b` deployment has a four-image limit, so this ID defaults to
four chronological 4×4 grids. The following spells out that default.

```bash
bash scripts/soclaas.sh --model qwen4:35b --check --images-per-request 4
```

Use the same `--images-per-request 4` on the benchmark command with a new output
directory. Values 16, 4 and 1 group the frames into 2×2, 4×4 and 8×8 grids
respectively, read left to right then top to bottom. Each grid has a maximum
long edge of 1024 pixels. All other IDs default to 64 separate images. The grid
format changes spatial detail and prompting, so report grid results separately
and use matching settings for comparisons. Checkpoints cannot mix formats.

## Read progress and inspect long calls

A **slot** is one annotated response, such as one action onset or one action
end. A **tick** is an eligible integer second within that slot. Each tick gets
one independent 64-frame request. The first matching label ends the slot. Its
timeliness is the slot score. The runner reports cumulative chat calls since
the current invocation began, including retries. It excludes model discovery
and work saved by previous jobs. For example, a counter rising from 5 to 6
means the next slot used one new request. A printed slot number is one-based,
so slot 1 is stored in `slot_000000.json`.

Inspect any run offline, including incomplete or older checkpoints.

```bash
out=results/pilot/deepseek-v4.1-flash/ABD
python3 scripts/inspect_soclaas.py "$out" --sort latency --top 10
python3 scripts/inspect_soclaas.py "$out" --sort tokens --top 2 --full
python3 scripts/inspect_soclaas.py "$out" --slot 1 --full
```

The table shows the video second, elapsed wall time, available token counts,
final answer length in characters and an answer preview or failure. A dash
means unavailable. The `--full` view includes the video ID and all saved fields
of the selected events. Older answers have end-to-end latency only, which can
include retries. New entries include UTC start time, individual request duration
and token usage when supplied. Failed requests and length stops are separate
from scored answers.

New runs store final answers by default. If your deployment explicitly returns
`reasoning_content`, its character count is saved when present. Use
`--save-reasoning` only when you want to retain that additional text in private
checkpoints for successful answers. It may be large and sensitive. This flag
cannot recover old responses or make the provider return additional fields.
Only the final answer is scored.

## Reasoning and timeouts

Try the following on the cluster before starting a fresh low-effort comparison.
The check reports usage when available. A successful request confirms the
gateway accepted the payload. It does not establish that the backend honored
the effort setting.

```bash
for model in glm-5.3-flash deepseek-v4.1-flash; do
    bash scripts/soclaas.sh --model "$model" --reasoning-effort low --check
done
bash scripts/soclaas.sh --model deepseek-v4.1-flash --task ABD --n 4 \
    --reasoning-effort low --max-tokens 16384 --transient-retries 1 \
    --max-calls 200 --live --out results/low/deepseek-v4.1-flash/ABD
```

For DeepSeek you can also test `--reasoning-effort none`. GLM-5.3-Flash
requires thinking. The default omits this parameter. A large `--max-tokens`
only requests a higher output ceiling. It cannot extend a gateway deadline.
Keep effort and visual settings fixed within each experiment.

The SDK timeout is configurable with `--timeout` (330 seconds by default).
This allows a gateway error near 300 seconds to reach the client. It does not
extend the server timeout. Set `--transient-retries 1` for one extra live attempt
per tick on a connection error, timeout, or HTTP 408/500/502/503/504. The first
retry waits 5 seconds, doubling up to 60 seconds on subsequent failures.
The default is zero because a timed-out request may still consume quota.
Every attempt counts toward `--max-calls`. An unresolved failure leaves the
tick unanswered and exits for later resume.

## Resume a pilot after a length stop or timeout

Keep the original output directory intact. `settings.json` describes the initial
run. A `slot_*.json` can represent a partially evaluated event. Only
`summary.json` indicates completion. From the same project root, resume the
existing four-video pilots with the same data path, seed, task and input format.
Adjust `--n` and `out` to match your run. Add the original `--reasoning-effort`
if you set it. Start a fresh directory to change effort.

```bash
for model in deepseek-v4.1-flash glm-5.3-flash; do
    for task in ABD PNR; do
        out="results/pilot/$model/$task"
        if [[ -f "$out/settings.json" && ! -f "$out/summary.json" ]]; then
            bash scripts/soclaas.sh --model "$model" --task "$task" --n 4 \
                --max-tokens 16384 --transient-retries 1 \
                --live --resume --max-calls 200 --out "$out"
        fi
    done
done
```

Without an explicit cap the two IDs above default to `--max-tokens 8192`. Live inference retries
a `length` stop once at the same second with `--retry-max-tokens 16384` if the
call budget allows. A primary cap of 16384 or higher disables the default retry.
Other IDs default to 2048 and no retry. Pass a larger retry limit explicitly to
enable it, or zero to disable it. Synthetic checks never retry.

If a request still hits the cap, review the prompt, completion and reasoning
token counts printed when supplied by the gateway. A context limit can also
cause a length stop. If the completion reached 16384 and the deployment has
enough context, try `--max-tokens 32768` on resume. For **new** runs you can test
`--reasoning-effort low` with `--check` first. Provider support depends on
the gateway. See the [DeepSeek](https://api-docs.deepseek.com/api/create-chat-completion/)
and [GLM](https://docs.z.ai/api-reference/llm/chat-completion) parameters.

Only the token caps may change on resume among generation options. New answers
record their cap and older ones inherit the original cap in `settings.json`.
The `truncations` list records seconds and available usage counts, with no
partial text. Truncations never count as predictions or advance the sweep.
The summary lists the token caps that produced answers and the number of
recorded truncations since this update.

## Run new pilots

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

The cap (default 50) applies to live chat requests per invocation, including
length and transient retries. The model list request is separate. SDK retries are disabled. Reaching the cap with work left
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
- Each fresh request has 64 chronological frames followed by the current
  question in the repository's [Qwen detection prompt](../model_wrappers/qwen_vl.py).
  The model receives no gold timestamps, response labels from the annotations,
  previous responses or future frames. We sample uniformly from
  `max(0, t - 60)` through `t`, using the last displayed frame at each sample.
  Short prefixes can repeat frames. JPEG quality 85 and a maximum long edge
  of 512 pixels are adapter choices. The gateway can apply further processing.
- The first single-word answer matching the repository's detection rules
  stops that slot. The score is its timeliness at that second. Misses score
  zero. Persistent truncation or an empty API response stops the run for diagnosis. The
  simulated clock excludes network latency. Section 5 reports T-score@1 only,
  since early stopping suppresses false positives.
