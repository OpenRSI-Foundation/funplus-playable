import shutil
from pathlib import Path
from common import BASE, START, dev_set, overview, reference
from src.protocol import load_json, build_trials, atomic_json

home = Path('/home/user')
dev = dev_set(BASE)
_, picks = reference(dev)
(home / 'dev.csv').write_text(overview(dev, picks, 0))
shutil.copyfile(START, home / 'baseline.md')
# Only the selected arm's public clips and frame reader are made available.
root = Path('/opt/review')
root.mkdir()
shutil.copytree(BASE / 'src', root/'src')
shutil.copytree(BASE / 'task', root/'task')
trials = build_trials(load_json(dev / 'manifest.json'))
atomic_json(root/'trials.json', {t['group_id']: t for t in trials})
for t in trials:
    for item in t['aliases'].values():
        target = root / item['video']
        if not target.exists():
            target.parent.mkdir(exist_ok=True, parents=True)
            shutil.copyfile(dev / item['video'], target)
