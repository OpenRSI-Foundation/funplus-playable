"""Trusted adapter for separate Orbit verifier instances. Never execute a submission."""
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import os
import shutil
import tempfile

from orbit_verify import load_trajectory, write
from common import BASE, START, dev_set, overview, reference
from src.audit import POLICY, audit_candidate
from src.budget import Budget
from src.dataset import prepare_data, verify, FULL_DIGESTS, TEST_DIGESTS, DIGESTS
from src.evaluator import evaluate_with_resume
from src.protocol import (CandidateInvalid, FIXED_FUNPLUS_PROTOCOL, load_candidate,
                          load_json, prediction_document, score_predictions, sha256_json)
from src.provider import FunPlusBackend
from src.scoring import SPEC, reviewed_metrics


def historical(dev, candidate):
    """Replay v00 only. Dev has row-level evidence. Test has a published aggregate."""
    binding = candidate['sha256']
    audit = dict(confirmed=[], candidate_sha256=binding, policy_sha256=POLICY)
    count, picks = reference(dev)
    records = [dict(group_id=k, rotation=0, choice=v) for k,v in picks.items()]
    manifest = load_json(dev/'manifest.json')
    profile = sha256_json(['recorded-v00', binding, records])
    doc = prediction_document(manifest, candidate, records, execution_profile_sha256=profile,
                              fixed_config=FIXED_FUNPLUS_PROTOCOL)
    result = score_predictions(manifest, load_json(dev/'answers.json'), doc, audit=audit,
                               execution_profile_sha256=profile, fixed_config=FIXED_FUNPLUS_PROTOCOL)
    if result['correct'] != count:
        raise RuntimeError('Reference label mapping mismatch')
    test = reviewed_metrics(SPEC['baseline_correct_by_size']['100'], 100, audit, binding)
    return result, test, picks


def asset_source(directory):
    """Reassemble the exact masked snapshot from the separate verifier's own stage."""
    public = BASE / 'public'
    held = Path(os.environ['ORBIT_STAGE_DIR']) / 'assets/heldout'
    for root, digests in ((public, DIGESTS), (held, FULL_DIGESTS)):
        for name, expected in digests.items():
            if root == held and name == 'dev.csv':
                continue
            verify(root/name, expected)
    directory.mkdir()
    (directory/'clips').mkdir()
    for name in FULL_DIGESTS:
        shutil.copyfile((public if name == 'dev.csv' else held)/name, directory/name)
    import hashlib
    selected = hashlib.sha256()
    for line in (held/'SHA256SUMS').read_bytes().splitlines(True):
        name = line.split()[1].decode()
        src = held/name
        if src.is_file():
            selected.update(line)
        else:
            src = public/name
        shutil.copyfile(src, directory/name)
    if selected.hexdigest() != TEST_DIGESTS['SHA256SUMS']:
        raise ValueError('Incorrect held-out clip inventory')
    return directory


def evaluate(dev, folder, directory):
    """Preserve the two independent queues, with one shared audit and admission ledger."""
    if os.environ['PLAYABLE_FUNPLUS_API_KEY'] == 'offline-calibration':
        raise RuntimeError('A new Playbook requires judge credentials')
    data = folder/'joined'
    try:
        prepare_data(data, asset_source(folder/'snapshot'), with_test=True)
    except Exception:
        raise RuntimeError('Private judge dataset inaccessible or failed integrity checks') from None
    FunPlusBackend.budget = Budget(folder/'budget.json', 60, 1500)
    audit = audit_candidate(directory)
    with ThreadPoolExecutor(max_workers=1) as pool:
        future = pool.submit(evaluate_with_resume, data/'test', directory, folder/'hidden',
                             'test', audit=audit, effort='medium')
        _, _, doc, result = evaluate_with_resume(dev, directory, folder/'development',
                                                'dev', audit=audit, effort='medium')
        test = future.result()[3]
    return result, test, {r['group_id']: r['choice'] for r in doc['records']}


def next_order():
    trajectory = load_trajectory()
    if trajectory is None:
        return 1
    return 1 + sum('validation_round' in s.get('extensions',{}).get('orbit:trace',{})
                   for s in trajectory.document['trajectories'][0]['steps']
                   if s['source'] == 'user')


def grade(*, final):
    with tempfile.TemporaryDirectory(dir='/opt/playable') as tmp:
        root = Path(tmp)
        directory = root/'candidate'
        directory.mkdir()
        try:
            submission = load_candidate(Path('/home/user/output'))
        except CandidateInvalid as exc:
            write({'reward':0, 'valid':0, 'reason':str(exc.args[0])},
                  validation_feedback='Check playbook.md path, regular file permissions (chmod 644), encoding and size.')
            return
        (directory/'playbook.md').write_bytes(submission['instruction_text'].encode())
        dev = dev_set(root)
        neutral = (directory/'playbook.md').read_bytes() == START.read_bytes()
        if neutral:
            result, test, picks = historical(dev, submission)
        else:
            result, test, picks = evaluate(dev, root, directory)
        selected = test if final else result
        n = 100 if final else len(picks)
        feedback = None
        if not final:
            feedback = (f"Dev accuracy {result['accuracy']:.2%}. "
                        "Review six pairs using this new table.\n" + overview(dev, picks, next_order()))
        # Orbit returns only reward and feedback.md to the solver. The operator keeps
        # the two aggregate results. Never serialize the test manifest or predictions.
        record = dict(reward=selected['reward'] if final else selected['accuracy'], accuracy=selected['accuracy'],
                      correct=selected['correct'], total=n, valid=1, penalty=selected['penalty'],
                      reference_replay=int(neutral), arm=os.environ['PLAYABLE_ARM'],
                      development=result, hidden=test)
        if not neutral:
            record['budget'] = load_json(root/'budget.json')
            record['audit'] = load_json(root/'audit.json')
            record['screened'] = load_json(root/'audit-screen.json')['findings']
        write(record, validation_feedback=feedback)
