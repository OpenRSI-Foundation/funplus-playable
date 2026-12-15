# Running the FunPlus experiment

Use a remote Linux CPU job with Python 3.12, FFmpeg and ffprobe. Install dependencies from the repository root. Store data, caches and run outputs outside Git. The default workspace is `~/private-playable`. Override it with `WORK` or pass `--work-dir` to the runner.

## Data access

The [dataset](https://huggingface.co/datasets/OpenRSI-Foundation/funplus-playable) is public. No Hugging Face login is required. For authenticated downloads, set `HF_TOKEN` or use a saved token named `funplus-playable`.

```bash
umask 077
python -m pip install -r requirements.txt
export WORK="$HOME/private-playable"
python scripts/prepare.py --check-access
python scripts/prepare.py
```

Preparation is optional. The runner prepares missing data automatically. For an offline job, use `python scripts/prepare.py --snapshot /path/to/dataset` instead of downloading. Both options verify checksums for the two CSV files and all 302 clips. Use Test labels only for scoring.

## Run and resume

Set PLAYABLE_FUNPLUS_API_KEY through your job secret manager. These commands send frames and prompts to the FunPlus gateway and incur API charges.

```bash
python scripts/run.py --dev-set clean --revisions 10
python scripts/run.py --dev-set all --revisions 10
```

Use `--dev-set both` to run these sequentially. Both share one v00 evaluated on all 374 Dev pairs and 100 hidden pairs. The Clean score uses the 209 matching Dev predictions. Use `--revisions 0` to stop after v00.

Each revision uses Opus 5.5 medium. The researcher sees shuffled Dev results, chooses six examples and receives twelve contact sheets in one review. The evaluator sees individual frames at 2 FPS, up to 15 per clip. Dev and hidden Test can overlap, with four workers per split. Only Dev feedback goes to the next revision. Failed pairs retry after the first pass.

Rerun the same command to resume. Use a larger revision count to extend the experiment. Keep data and outputs on one filesystem for hard links. Use a fresh workspace if you change the instructions, starting Playbook or dataset. The runner locks each workspace to avoid simultaneous writes.

The baseline lives under `baseline/`. Each arm writes version directories, hidden scores, progress and a final `comparison.json` under `clean/` or `all/`. The baseline is billed separately. Keep credentials and run logs private. See the [dataset card](https://huggingface.co/datasets/OpenRSI-Foundation/funplus-playable) for media usage terms.

[Back to the project](../README.md)
