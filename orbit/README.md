# FunPlus Playable on Orbit

This directory contains the adapter for the merged Knossos task `openrsi/funplus-playable`, revision 1. The [packager](../scripts/prepare_orbit.py) assembles a runnable directory from this template, the repository's shared Python modules and task files, and verified data. Run it again in a new directory after changing the shared code.

## Public calibration

Use Python 3.12 on a Linux host with a configured [Orbit sandbox provider](https://github.com/AgentsLastExam/orbit/blob/main/docs/guides/setup.md) supporting separate verifiers and snapshots. The commands below start in the repository root and assume the Orbit CLI is on your path.

```bash
python -m pip install -r requirements.txt
python scripts/prepare_orbit.py ../playable-calibration
orbit lint ../playable-calibration
```

The default download is pinned to the public Dev snapshot in [task.toml](task.toml). For an existing raw snapshot, pass `--snapshot /path/to/dev` with `dev.csv`, `SHA256SUMS`, `LICENSE` and `clips/`. The packager copies only listed Dev files and verifies their hashes.

In a separate Orbit environment file outside the task directory, set:

```dotenv
PLAYABLE_ARM=clean
PLAYABLE_FUNPLUS_API_KEY=offline-calibration
```

```bash
ORBIT_ENV_FILE=/path/to/calibration.env orbit calibrate ../playable-calibration
```

Repeat with `PLAYABLE_ARM=all` for the other arm. The reference case checks that the image can render twelve contact sheets for six pairs. It reuses the exact neutral Playbook, [Dev correctness flags](environment/baseline-dev.csv) and the published aggregate test baseline. Missing, blank, oversized and executable submissions must fail. These checks require no inference or private data.

## Scoring edits

On an authorized judge, set `HF_TEST_TOKEN` with read access to the test dataset for preparation only. Keep the generated package and run records in restricted storage outside Git.

```bash
python scripts/prepare_orbit.py ../playable-judge --with-test
```

The two verifier stages each receive their own restricted snapshot. The solver and its image build context receive no held-out files. Keep validation visibility disabled. Never commit or redistribute a judge package.

Set `ORBIT_ENV_FILE` to a private file with the arm, a dedicated capped `PLAYABLE_FUNPLUS_API_KEY` and the required researcher credentials. Set `HARNESS` and `MODEL` to your configured image-capable research agent and model. Use a fresh run directory per arm.

```bash
orbit run ../playable-judge --agent "$HARNESS" --model "$MODEL" --runs-dir ../playable-runs/clean
```

Orbit manages the researcher and its session. The [instructions](instruction.md) ask for six Dev examples per turn. The helper enforces six per invocation. The verifier scores the submitted Playbook. Nine validation rounds return raw Dev accuracy and shuffled Dev feedback. Final grading returns the hidden [log-gap reward](../docs/running.md#scoring) after confirmed penalties. The exact baseline replays recorded results. Other submissions incur paid inference.

The fixed evaluator and audit use Opus 5.5 medium. Each verifier allows up to 1,500 requests and $60 in reservations across both splits and the audit. Each split runs up to four workers. Budget and retry state stay within that verifier instance. Researcher usage is separate.
