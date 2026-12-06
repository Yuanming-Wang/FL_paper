"""Verify all 21 published Adap-CTA runs against their round records and summary."""
import csv
import json
import subprocess
import sys
from pathlib import Path
import h5py
import numpy as np

root = Path(__file__).resolve().parent
repo = root.parents[2]
audit = repo / 'safe_FL/scripts/audit_h5.py'
with (root / 'experiments.tsv').open() as stream:
    jobs = list(csv.DictReader(stream, delimiter='\t'))
partitions = json.loads((root / 'partition_audit.json').read_text())['partitions']
rows, ablation_clients, sources = [], [], set()
assert len(jobs) == len({j['goal'] for j in jobs}) == 21
for job in jobs:
    goal, dataset, model = (job[k] for k in ('goal', 'dataset', 'model'))
    run = repo / job['result_dir']
    path = run / 'curves.h5'
    log = (run / 'training.log').read_text(encoding='utf-8').splitlines()
    assert log.count('All done!') == 1, goal
    subprocess.run([sys.executable, str(audit), str(path),
                    '--learning-rate', '0.01'], check=True)
    trace = [json.loads(line) for line in (run / 'round_metrics.jsonl').read_text().splitlines()]
    assert [r['round'] for r in trace] == list(range(1, 801)), goal
    ids = np.array([r['client_ids'] for r in trace])
    assert ids.shape == (800, 10) and ((ids >= 0) & (ids < 100)).all(), goal
    assert (np.diff(np.sort(ids, axis=1), axis=1) > 0).all(), goal
    distribution, target, coefficient = (float(job[k]) for k in ('NIID', 'target', 'A'))
    split = 'IID' if distribution > 1 else f'Non-IID-{distribution}'
    with h5py.File(path) as f:
        expected = dict(algorithm='Adap-CTA', dataset=dataset, model=model, seed=0, num_clients=100,
                        join_ratio=.1, local_epochs=5, batch_size=64, local_learning_rate=.01,
                        server_learning_rate=1., target_accuracy=target, communication_coefficient=coefficient,
                        rounds_requested=800, rounds_completed=800, distribution=str(distribution),
                        data_sha256=partitions[f'{dataset}/{split}']['run_npz_sha256'],
                        sc_initialization='zero' if int(job['zero_sc']) else 'mean_initial_client_controls',
                        control_warmup_rounds=int(job['warmup']), balance_control=bool(int(job['balanced'])))
        for key, value in expected.items():
            assert f.attrs[key] == value, (goal, key, f.attrs[key], value)
        sources.add(f.attrs['source_sha256'])
        accuracy = f['rs_test_acc'][:]
        np.testing.assert_allclose(accuracy, [r['accuracy'] for r in trace], rtol=0, atol=1e-12)
        np.testing.assert_allclose(f['rs_test_loss'][:], [r['test_loss'] for r in trace], rtol=0, atol=1e-12)
        np.testing.assert_array_equal(f['eval_rounds'][:], range(800))
        for key in ('energy_cost', 'privacy_cost', 'model_cost', 'total_cost'):
            np.testing.assert_array_equal(f['round_'+key][:], [r[key] for r in trace])
        depths = f['decision_history'][:]
        np.testing.assert_array_equal(depths, [r['suffix_blocks'] for r in trace])
        grid = f['suffix_parameter_fractions'][:]
        coverage = grid[depths]
        fixed = int(job['fixed_suffix'])
        if fixed:
            assert (depths == fixed).all(), goal
        else:
            candidates = grid[6:]
            other = coverage.sum(axis=1, keepdims=True) - coverage
            alternatives = (np.exp(-candidates) + coefficient*(1+candidates)
                            + np.sqrt((other[:, :, None]+candidates)/10))
            chosen = np.exp(-coverage) + coefficient*(1+coverage) + np.sqrt(coverage.mean(axis=1, keepdims=True))
            assert (chosen-alternatives.min(axis=2)).max() < 1e-12, goal
        np.testing.assert_allclose(f['round_model_cost'][:], 10*np.maximum(0, target-accuracy))
        np.testing.assert_allclose(f['round_privacy_cost'][:], np.exp(-coverage).sum(axis=1))
        if goal.startswith('paper_ablation'):
            ablation_clients.append(ids)
            assert (depths == (fixed or 17)).all(), goal
        hit = np.flatnonzero(accuracy >= target)
        rows.append(dict(goal=goal, dataset=dataset, model=model, partition=split, A=coefficient,
                         accuracy_percent=100*float(accuracy[-1]), target=target,
                         first_target_round=int(hit[0]+1) if hit.size else '',
                         mean_selected_parameter_fraction=float(coverage.mean()),
                         mean_modeled_upload=1+float(coverage.mean()),
                         **{k:float(f['round_'+k][:].sum()) for k in
                            ('energy_cost','privacy_cost','model_cost','total_cost')}))
assert sources == {'205a6290a7896c82ad79d3d6a4682d76818b9acee0f0d0a8942e903cdcee771b'}
assert len(ablation_clients) == 3
for ids in ablation_clients[1:]:
    np.testing.assert_array_equal(ids, ablation_clients[0])
with (root / 'training_results.tsv').open(encoding='utf-8', newline='') as stream:
    published = list(csv.DictReader(stream, delimiter='\t'))
assert len(published) == len(rows)
for actual, saved in zip(rows, published):
    assert actual.keys() == saved.keys(), actual['goal']
    for key, value in actual.items():
        if isinstance(value, float):
            np.testing.assert_allclose(float(saved[key]), value, rtol=1e-12, atol=1e-12,
                                       err_msg=f"{actual['goal']}: {key}")
        else:
            assert str(value) == saved[key], (actual['goal'], key)
print('Verified 21 runs, 800 rounds each, with matching clients across the three ablations.')
