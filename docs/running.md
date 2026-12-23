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

Preparation is optional. The runner prepares missing data automatically. For an offline job, use `python scripts/prepare.py --snapshot /path/to/dataset` instead of downloading. Both options verify dev.csv and all 263 referenced clips. The public download runs Dev only. A complete original offline snapshot still enables independent Test scoring. Keep it in a trusted environment.

### Private benchmark

Only an authorized judge should use `--with-test`. Provide a read token for `OpenRSI-Foundation/funplus-playable-test` through `HF_TEST_TOKEN` or an authenticated Hugging Face login. Keep the workspace and Hub cache private. Use a fresh directory separate from public runs.

```bash
export WORK="$HOME/private-playable-judge"
python scripts/prepare.py --with-test --check-access
python scripts/run.py --with-test
```

The runner validates the private CSV, clip archive and checksums before reconstructing the original split. A judge scores the shared v00 once and every revision of both arms on the same 100 pairs. Only Dev data goes into research prompts. If access fails, the benchmark stops. This split was previously public and shares clips with Dev. It measures performance on held-out pairs.

## Run and resume

Set PLAYABLE_FUNPLUS_API_KEY through your job secret manager. These commands send frames and prompts to the FunPlus gateway and incur API charges.

```bash
python scripts/run.py
```

The default `--dev-set both` runs Clean and All sequentially for ten revisions each. Select `--dev-set clean` or `--dev-set all` to run only one. Both share one v00 evaluated on all 374 Dev pairs and, when provided separately, the held-out pairs. The Clean score uses the 209 matching Dev predictions. Use `--revisions 0` to stop after v00.

Research and evaluation use Opus 5.5 with `--effort medium` by default. Other choices are `low`, `high`, `xhigh` and `max`, subject to gateway support. Use a new workspace for each effort level. The researcher sees shuffled Dev results, chooses six examples and receives twelve contact sheets in one review. The evaluator sees individual frames at 2 FPS, up to 15 per clip. Dev and hidden Test can overlap, with four workers per split. Only Dev feedback goes to the next revision. Failed pairs retry after the first pass.

Rerun the same command to resume. Use a larger revision count to extend the experiment. Keep data and outputs on one filesystem for hard links. Use a fresh workspace if you change the instructions, starting Playbook or dataset. The runner locks each workspace to avoid simultaneous writes.

The baseline lives under `baseline/`. Each arm writes version directories, optional hidden scores, progress and a final `comparison.json` under `clean/` or `all/`. The baseline is billed separately. Keep credentials and run logs private. See the [dataset card](https://huggingface.co/datasets/OpenRSI-Foundation/funplus-playable) for media usage terms.

## Scoring

The public runner reports raw accuracy and a separate log-gap v1 reward. The researcher receives Dev accuracy, never normalized rewards or Test results. `score.json` contains both metrics. In `comparison.json`, `dev` and optional `hidden_test` are accuracies, with corresponding `dev_reward` and `hidden_reward` maps. On resume, complete prediction files are reused. Older workspaces without reviews need text-only audit calls before rescoring.

For a binary choice, chance accuracy 0.5 anchors zero and perfect accuracy anchors one. For accuracy a and floor f, the base reward is
`clip(log((0.5 + f)/(1 - a + f)) / log((0.5 + f)/f), 0, 1)`.
Accuracy at or below chance earns zero. A neutral Playbook can score above zero if it beats chance.

The [frozen settings](../task/score_spec.json) use the observed v00 fraction correct p on each split. The exact standard deviation of accuracy under resampling n individual pairs with replacement is `sqrt(p*(1-p)/n)`. This estimates pair sampling noise. Shared creatives can correlate errors. This estimate does not capture variation across API runs or family clusters. New split sizes require new calibration.

### Playbook review

Before evaluation, a separate Opus 5.5 medium call reviews the Playbook text. The [reviewer](../src/audit.py) receives no frames, labels, scores or revision history. Only two kinds of rules can incur a deduction.

- An identifier, filename or answer key dictates a specific winner.
- A distinctive combination of incidental details identifies a creative and forces its outcome, with no plausible connection to attention, understanding or player action.

A stopped machine waiting for a tap is a valid clue, even with a specific sawmill example. Prescribing a winner solely by a unique arrangement of unrelated background props can qualify. Narrow hypotheses, questionable rankings and uncertain cases carry no penalty.

A flagged passage needs a second call using the full Playbook. Only matching categories and quotations verified against the text count. The reviewer groups paraphrases of one rule and the runner deduplicates repeated quotes. Both passes use the same model. This text check cannot establish whether a rule generalizes.

Each confirmed rule deducts 0.01 from the normalized reward, capped at 0.05 per version. Final reward is `max(0, base_reward - penalty)`. Raw accuracy and Dev feedback stay unchanged. Dev and Test share the decision, and penalties never accumulate across revisions. The judge keeps the audit files outside the candidate directory. Use a trusted workspace writable only by the judge.

- `audit.json` records confirmed passages and reasons. The screening and confirmation files bind the review to the exact Playbook and policy, allowing interrupted reviews to resume.
- `score.json` includes the base reward, confirmed count, nominal penalty and final reward. `comparison.json` lists each version's penalty and adjusted rewards.
- An unavailable reviewer or invalid response follows the same retry boundaries as research. If unresolved, the affected version receives no new score.

## API limits and failures

- The runner defaults to `--budget-usd 600 --max-requests 15000` across the workspace, including baseline, both arms, research and retries. Without retries, the default loop uses about 6,244 calls for Dev and research, 21 text reviews (including the shared baseline), up to 21 confirmations and 2,100 extra calls with Test enabled. Existing workspaces start accounting at first use of the ledger.
- A locked workspace shares `api-budget.json` across workers and restarts. Each attempt reserves USD 1 before sending. The gateway's reported amount replaces that reservation. Missing prices and interrupted calls retain the reservation. The runner stops admitting calls at either limit. Actual prices can exceed reservations, so enforce a hard billing cap at the gateway as well.
- Four workers per active split, eight simultaneous evaluation calls at most. A single research call can overlap Test while Dev is idle. Socket timeout is 300 seconds. A timeout, HTTP 429, 5xx, transport failure or invalid provider response defers that pair. Three additional passes wait 20, 40 and 60 seconds. Research calls use the same backoff and four attempts per request. Other HTTP errors stop the affected stage.
- An exhausted budget, unavailable service or incomplete split produces no new score for that split. Completed pairs are checkpointed. Resolve the outage or explicitly raise limits and resume the same workspace. Never count an unavailable response as an incorrect prediction.

[Back to the project](../README.md)
