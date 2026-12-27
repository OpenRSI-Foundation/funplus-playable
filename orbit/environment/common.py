"""Shared v00 records and Dev feedback. All paths belong to the trusted image."""
import csv
import io
import os
from pathlib import Path
from src.dataset import verify, dev_subset
from src.protocol import build_trials, load_json, sha256_json
from src.scoring import SPEC

BASE = Path('/opt/playable')
START = BASE / 'task/playbook.md'


def dev_set(parent):
    arm = os.environ['PLAYABLE_ARM']
    full = BASE / 'data/dev'
    if arm == 'all':
        return full
    if arm != 'clean':
        raise ValueError('Set PLAYABLE_ARM to clean or all')
    # Some snapshot drivers cannot hard-link across filesystems.
    target = parent / 'clean'
    dev_subset(full, target)
    return target


def reference(dev):
    verify(START, 'c39a8fee69e878fc455040a7bdb099709de8e6b93615b775209c7e36094e739e')
    path = BASE / 'baseline-dev.csv'
    verify(path, '385e209f628f5177f1ddffdd7ab56ab99cab984ab49a9f400f090b1bfef5db7f')
    with path.open() as src:
        hits = dict(csv.reader(src))
    if len(hits) != 374 or set(hits.values()) != {'0','1'}:
        raise ValueError('Invalid recorded baseline')
    records = {}
    with (BASE / 'public/dev.csv').open() as src:
        winners = {r['pair_id']: r['winner'] for r in csv.DictReader(src)}
    for row in load_json(dev / 'manifest.json')['groups']:
        k = row['group_id']
        records[k] = winners[k] if hits[k] == '1' else {'C1':'C2','C2':'C1'}[winners[k]]
    correct = sum(records[k] == winners[k] for k in records)
    if correct != SPEC['baseline_correct_by_size'][str(len(records))]:
        raise ValueError('Dev reference does not match the frozen task')
    return correct, records


def overview(dev, picks, turn):
    manifest = load_json(dev / 'manifest.json')
    digest = sha256_json(manifest)
    trials = {t['group_id']: t['aliases'] for t in build_trials(manifest)}
    labels = load_json(dev / 'answers.json')['groups']
    stats = load_json(dev / 'pair_statistics.json')['groups']
    if trials.keys() != picks.keys():
        raise ValueError('Partial predictions')
    out = io.StringIO()
    writer = csv.writer(out, lineterminator='\n')
    writer.writerow(['pair','pick','winner','gap_pp'])
    for k in sorted(trials, key=lambda x: sha256_json([digest, turn, x])):
        winner, = [a for a,v in trials[k].items() if v['candidate_id'] in labels[k]['winners']]
        writer.writerow([k,picks[k] or 'invalid',winner,round(float(stats[k]['absolute_gap_pp']),2)])
    return out.getvalue()
