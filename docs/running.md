# Running the FunPlus experiment

Use a remote Linux CPU job with Python 3.12, FFmpeg and ffprobe. Install dependencies from the repository root. Keep the cache, outputs and data on private storage outside Git. The default workspace is `~/private-playable`. Override it with `WORK` or pass `--work-dir` to the runner.

## Data access

A GitHub invitation does not grant access to the [private dataset](https://huggingface.co/datasets/OpenRSI-Foundation/funplus-playable). The operator needs read access to this dataset. Set `HF_TOKEN` via the job secret manager, or use `hf auth login` on the remote host. An explicit token takes precedence, followed by a locally saved token named `funplus-playable`, then the active Hub login. The code never switches your default login.

```bash
umask 077
python -m pip install -r requirements.txt
export WORK="$HOME/private-playable"
python scripts/prepare.py --check-access
python scripts/prepare.py
unset HF_TOKEN
```

A private repository may return 404 when the active token lacks access. Verify the token's selected repositories and check for a stale HF_TOKEN. Changing HF_HOME also changes where the CLI looks for saved credentials. For isolated storage, set HF_HUB_CACHE to a private directory.

Preparation is optional. The runner prepares missing data automatically. For an offline job, use `python scripts/prepare.py --snapshot /path/to/authorized-snapshot` instead of downloading. Both routes verify the two split files and all 302 clips against the reviewed inventory. Test labels stay with the operator. Restrict access to prepared files and logs.

## Run and resume

Set PLAYABLE_FUNPLUS_API_KEY through your job secret manager. These commands send frames and prompts to the FunPlus gateway and incur API charges.

```bash
python scripts/run.py --dev-set clean --revisions 10
python scripts/run.py --dev-set all --revisions 10
```

Use `--dev-set both` to run these sequentially. Both share one v00 evaluated on all 374 Dev pairs and 100 hidden pairs. The Clean score uses the 209 matching Dev predictions. Use `--revisions 0` to stop after v00.

Each revision uses Opus 5.5 medium. The researcher sees shuffled Dev results, chooses six examples and receives twelve contact sheets in one review. The evaluator sees individual frames at 2 FPS, up to 15 per clip. Dev and hidden Test can overlap, with four workers per split. Only Dev feedback goes to the next revision. Failed pairs retry after the first pass.

Rerun the same command to resume. Use a larger revision count to extend the experiment. Keep data and outputs on one filesystem for hard links. Use a fresh workspace if you change the instructions, starting Playbook or dataset. The runner locks each workspace to avoid simultaneous writes.

The baseline lives under `baseline/`. Each arm writes version directories, hidden scores, progress and a final `comparison.json` under `clean/` or `all/`. The baseline is billed separately. Do not publish generated logs, credentials, labels or media.

[Back to the project](../README.md)
