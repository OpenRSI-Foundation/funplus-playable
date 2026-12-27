<a id="readme-top"></a>

<p align="center">
  <a href="https://index.openrsi.foundation/blog/2026/openrsi-funplus/"><img src="assets/banner.png" width="100%" alt="OpenRSI × FunPlus — How RSI Picks Winning Ads Before Launch"></a>
</p>

<h3 align="center">Learning to predict player interaction from real ad campaigns</h3>

<p align="center">
  <a href="https://index.openrsi.foundation/blog/2026/openrsi-funplus/"><img src="https://img.shields.io/badge/Project_Blog-C84A13?style=for-the-badge&amp;logo=gitbook&amp;logoColor=white" alt="Project blog"></a>
  <a href="https://huggingface.co/datasets/OpenRSI-Foundation/funplus-playable"><img src="https://img.shields.io/badge/Dataset-473A2E?style=for-the-badge&amp;logo=huggingface&amp;logoColor=FFD45A" alt="Dataset"></a>
  <a href="https://github.com/OpenRSI-Foundation/OpenRSI-Index"><img src="https://img.shields.io/badge/OpenRSI_Index-214D70?style=for-the-badge&amp;logo=github&amp;logoColor=white" alt="OpenRSI Index"></a>
  <a href="https://funplus.com/"><img src="https://img.shields.io/badge/FunPlus-EF6500?style=for-the-badge" alt="FunPlus"></a>
</p>

<p align="center">
  <a href="#highlights"><b>Highlights</b></a> ·
  <a href="#results"><b>Results</b></a> ·
  <a href="#task"><b>Task</b></a> ·
  <a href="#quick-start"><b>Quick start</b></a> ·
  <a href="#orbit">Orbit</a> ·
  <a href="#citation"><b>Citation</b></a>
</p>

---

**FunPlus Playable** applies recursive self-improvement (RSI) to ad design. Given two playable ad openings, the model predicts which had the higher interaction rate in comparable FunPlus campaigns.

<a id="highlights"></a>

## ✨ Highlights

- **Ten revisions, fixed model weights.** The agent learns from mistakes by rewriting a Playbook that designers can read and test.
- **44% fewer Dev pairs.** Learning from clearer winners produced the highest hidden test accuracy in our Opus 5.5 runs.

<a id="results"></a>

## 📈 Results

[![Figure 1. Opus 5.5 medium accuracy over ten revisions. All Dev and Clean Dev peaked at 58.3% and 66.5% on their respective development sets, and 70% and 77% on the same hidden test.](assets/figure-1.png)](https://index.openrsi.foundation/blog/2026/openrsi-funplus/#clean-vs-all)

**Figure 1.** From a shared 45% baseline, hidden test accuracy peaked at 70% with All Dev and 77% with Clean Dev. [Interactive results ↗](https://index.openrsi.foundation/blog/2026/openrsi-funplus/#clean-vs-all)

<a id="task"></a>

## 📦 Task

- **All Dev** · 374 labeled pairs.
- **Clean Dev** · 209 of those pairs with an absolute interaction-rate gap of at least 0.10.
- **Hidden Test** · The reported runs used the same 100 held-out pairs. The public dataset includes Dev only.

Each round, the [researcher](src/research.py) selects six pairs from shuffled Dev results, reviews one contact sheet per clip and revises the Playbook. The [evaluator](src/evaluator.py) sees the same frames each round (2 FPS, up to 15 per clip) and chooses `C1` or `C2`. Only Dev results feed back into research.

[Baseline Playbook](task/playbook.md) · [See a revision in the blog](https://index.openrsi.foundation/blog/2026/openrsi-funplus/#lab)

<a id="quick-start"></a>

## 🚀 Quick start

Use the standalone runner below to reproduce the research workflow, or [prepare an Orbit task](#orbit) to bring your own research agent.

On a remote Linux host with Python 3.12, FFmpeg and ffprobe, set `PLAYABLE_FUNPLUS_API_KEY` for paid inference. A fresh two-arm Dev run makes 6,265–6,286 requests before retries, including Playbook reviews. The [dataset](https://huggingface.co/datasets/OpenRSI-Foundation/funplus-playable) is public and requires no Hugging Face login.

```bash
python -m pip install -r requirements.txt
python scripts/prepare.py --check-access
python scripts/run.py
```

By default, both main experiments run sequentially from a shared baseline, each with ten revisions at medium effort. Use `--dev-set clean` or `--dev-set all` for one run. Public runs use Dev only. Authorized judges can opt in to the private test with `--with-test`. [Research instructions](task/instruction.md) · [Run guide](docs/running.md) · [GPT-6.2 Sol comparison](https://index.openrsi.foundation/blog/2026/openrsi-funplus/#models)

Research feedback and Figure 1 use raw accuracy. The [scoring guide](docs/running.md#scoring) explains normalized rewards, penalties for hardcoded answers and API limits.

<a id="orbit"></a>

## Orbit

The [Orbit adapter](orbit/README.md) follows Knossos Revision 1. It packages the same [scorer](src/scoring.py), [reward settings](task/score_spec.json) and [Playbook audit](src/audit.py) as the standalone runner. Each episode runs either Clean or All. The agent gets Dev accuracy and shuffled predictions. Only the final hidden score uses the log-gap reward with audit deductions.

With the Python dependencies above and [Orbit](https://github.com/AgentsLastExam/orbit) installed, prepare a public calibration package outside this checkout.

```bash
python scripts/prepare_orbit.py ../playable-calibration
orbit lint ../playable-calibration
```

Public calibration replays the recorded baseline and checks invalid submissions. Scoring edits requires [authorized judge setup](orbit/README.md#scoring-edits). No hidden clips or answers are distributed here.

<a id="citation"></a>

## 📚 Citation

```bibtex
@misc{openrsi2026funplus,
  title  = {How RSI Picks Winning Ads Before Launch},
  author = {{OpenRSI Foundation} and {FunPlus}},
  year   = {2026},
  month  = dec,
  url    = {https://index.openrsi.foundation/blog/2026/openrsi-funplus/}
}
```

<p align="right"><a href="#readme-top">Back to top ↑</a></p>
