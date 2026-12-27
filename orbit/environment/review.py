"""Render the selected pairs using the source researcher's video-sheet function."""
import sys
import tempfile
import shutil
from pathlib import Path

ROOT = Path('/opt/review')
sys.path.insert(0, str(ROOT))
from src.research import uniform_review_sheets
from src.video import VideoObserver
from src.protocol import load_json

pairs = sys.argv[1:]
available = load_json(ROOT/'trials.json')
if len(pairs) != 6 or len(set(pairs)) != 6 or not set(pairs) <= available.keys():
    sys.exit('Supply exactly six distinct pair IDs from dev.csv')
dest = Path('/home/user/review')
dest.mkdir(exist_ok=True)
for pair in pairs:
    with tempfile.TemporaryDirectory() as tmp:
        observer = VideoObserver(available[pair], ROOT, Path(tmp))
        sheets, _ = uniform_review_sheets(observer, 30, 'video')
        for key, sheet in zip(('C1','C2'), sheets, strict=True):
            print(shutil.copyfile(sheet, dest / f'{pair}-{key}.png'))
