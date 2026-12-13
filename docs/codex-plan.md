# SPOT-Bench with Codex plan authentication

This detection pilot uses the Qwen sliding-window protocol from https://github.com/dibschat/SPOT-Bench at 7c62555b04a9d871900f7e8ca7f3d8587bc1cc53 (MIT, see LICENSE). The Qwen wrapper uses lazy imports and replaceable timer and video reader hooks. Codex consumes ordered PNGs via a fresh CLI process per decision. No vLLM service, OpenAI Python package or GPU is required.

Run from the repository root with data/pnr.json, data/abd.json and data/videos in place. Use Python 3.10+ and FFmpeg 5.1+ with ffprobe. Use a private trusted cluster account with outbound internet and permission to send the sampled images to OpenAI.

```bash
python3 -m venv .spot-env
source .spot-env/bin/activate
python -m pip install numpy pillow tqdm
codex login status
# If needed run codex login --device-auth
python run_codex.py --out results/terra
python run_codex.py --out results/terra --live --max-calls 75
```

Defaults are --data data --task pnr --seed 42 --n 1 --model gpt-6.1-terra. Choose --task abd for action boundaries. Keep the annotations, seed and n identical across models. Use a new --out for each live run. The offline pass counts active decisions and does not create results. Live mode repeats preflight and refuses to start if the complete subset exceeds --max-calls. This limits CLI invocations, not credits, tokens or internal retries. If a run fails, completed videos are in the temp JSON. There is no automatic resume.

Live mode checks for ChatGPT authentication, removes API-key environment variables from child processes, and ignores user config. Use a current Codex CLI with --ignore-user-config, --json, --ephemeral and image support. Each call gets a clean temporary directory, read-only sandbox and instructions against tool use. Unexpected tool items abort the run. This is not an OS-level barrier to reading other files. Use separate filesystem isolation for adversarial testing. No raw video or labels are included in prompts. Low reasoning effort is requested. Codex system instructions, decoding and image processing differ from Qwen. Report as a Codex CLI baseline. The clock is simulated. Recorded latency includes CLI startup and networking.

The wrapper prints CLI error events and error items to stderr. It accepts a later answer only if the turn completes and the process exits successfully. A failed turn or missing answer stops the run without recording a prediction for that video. Check the CLI diagnostic in the traceback before retrying. Use a fresh `--out` directory because `run_codex.py` does not support `--resume`.

Results include settings.json, subset.json, pnr_Codex.json and Codex_PNR.json (or ABD equivalents). The subset includes ground truth. Keep results private. This supports detection only, with no paid LLM judge.
