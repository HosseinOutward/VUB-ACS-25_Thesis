from pathlib import Path
import ast
import contextlib
import json

import numpy as np
import pandas as pd

from Experiments.Protocol_test.rd_metrics import rd_curve_gap, wmape_to_db
from Experiments.Protocol_test.records import read_completed_case

out = Path('Experiments/Reports/2026-11_history_default')
out.mkdir(parents=True, exist_ok=True)
roots = {'O': 'os_history_default_svhn_20261114', 'S': 'os_history_default_svhn_20261114', 'T': 't_history_default_svhn_20261114'}
data = {}
coverage = []
for method, root in roots.items():
    base = Path('_/data/s_codec') / root
    identity = json.loads((base / 'test_config.json').read_text())['identity']
    frames = []
    for case in identity['cases']:
        if case['codec_id'] != method:
            continue
        path = base / 'cases' / method / case['case_id']
        complete = json.loads((path / 'complete.json').read_text())['identity']
        rows = read_completed_case(path).assign(seed=complete['seed'])
        assert len(rows) == 100 and set(rows.round_id) == set(range(10, 20))
        frames.append(rows)
        coverage.append({'method': method, 'seed': complete['seed'], 'rows': len(rows), 'root': root})
    data[method] = pd.concat(frames).sort_values(['seed', 'round_id', 'client_id']).reset_index(drop=True)
    assert len(data[method]) == 400
keys = ['seed', 'round_id', 'client_id']
assert all(d[keys].equals(data['O'][keys]) for d in data.values())
pd.DataFrame(coverage).to_csv(out / 'coverage.csv', index=False)

def stages(rows, field):
    return np.stack(rows[field].map(ast.literal_eval))

def curve(rows, field):
    return stages(rows, field).cumsum(axis=1).mean(axis=0), wmape_to_db(stages(rows, 'stage_wmapes').mean(axis=0))

def square(frames, mask, field):
    names = list(frames)
    print('            ' + ''.join(f'{n:>10}' for n in names))
    for name in names:
        row = []
        for ref in names:
            if name == ref:
                row.append('—')
            else:
                a, da = curve(frames[name][mask], field)
                b, db = curve(frames[ref][mask], field)
                row.append(f"{rd_curve_gap(a, da, b, db)['rate_gap_percent']:+.2f}")
        print(f'{name:<12}' + ''.join(f'{n:>10}' for n in row))

flags = []
bad = set()
for method, rows in data.items():
    rates = stages(rows, 'oracle_full_si_rans_stage_rates').copy()
    if 'sample_payload_rate' in rows:
        rates[:, 0] -= rows.sample_payload_rate.fillna(0).to_numpy()
    for i, stage in zip(*np.where(rates > 1.05), strict=True):
        r = rows.iloc[i]
        bad.add((int(r.seed), int(r.client_id)))
        flags.append({'method': method, 'seed': int(r.seed), 'client_id': int(r.client_id), 'round_id': int(r.round_id), 'stage': int(stage + 1), 'rans_increment_without_acquisition': rates[i, stage]})
pd.DataFrame(flags, columns=['method', 'seed', 'client_id', 'round_id', 'stage', 'rans_increment_without_acquisition']).to_csv(out / 'failure_flags.csv', index=False)
ref = data['O']
masks = {'all clients': np.ones(len(ref), bool), 'symmetric whole-window exclusions': np.array([(int(r.seed), int(r.client_id)) not in bad for r in ref.itertuples()])}
fields = {
    'joint/pre-finetuning prior': 'quantizer_prior_stage_rates',
    'full-SI fine-tuned prior': 'oracle_full_si_prior_stage_rates',
    'native rANS': 'coder_stage_rates',
    'full-SI rANS': 'oracle_full_si_rans_stage_rates',
}
compact = []
for method, rows in data.items():
    for phase, selection in {'window': np.ones(len(rows), bool), 'trained': rows.round_id.eq(10), 'frozen': rows.round_id.gt(10)}.items():
        for (seed, client), group in rows[selection].groupby(['seed', 'client_id']):
            for s in range(3):
                record = {'method': method, 'seed': seed, 'client_id': client, 'phase': phase, 'stage': s + 1, 'rounds': len(group), 'excluded': (seed, client) in bad,
                          'wmape_percent': stages(group, 'stage_wmapes')[:, s].mean()}
                record.update({field: stages(group, field).cumsum(axis=1)[:, s].mean() for field in fields.values()})
                for field in ('marginal_rate', 'server_si_prior_rate', 'temporal_si_prior_rate'):
                    record[field] = group[field].mean() if s == 2 and field in group else np.nan
                compact.append(record)
pd.DataFrame(compact).to_csv(out / 'window_points.csv', index=False)

with (out / 'REPORT.txt').open('w') as stream, contextlib.redirect_stdout(stream):
    print('WIDE HISTORY DEFAULT: MATCHED O/S/T, PRE-EXCESS-PENALTY RUNS')
    print('SVHN/ResNet18, FL seed 43, codec seeds 43–46, start 10, clients 0–9.')
    print('One trained round 10 plus nine frozen rounds 11–19. Frozen weights reused; no refitting.')
    print('Full-SI rANS is oracle transport; context and target-fitted weights are free grants.')
    print('S acquisition uses the preceding deployed model, paid once in stage zero (first table stage).')
    print('The encoder uses own-client history; full server SI is decoder-side. See S_codec/README.md.')
    print('Rows vs columns: rate change (%) at equal distortion; negative favors row. Reverse entries recomputed.')
    print('Mean cumulative bits/float and mean RAW WMAPE precede dB conversion and piecewise-linear RD gaps.')
    print('Exclusion: any ordinary two-bin full-SI rANS increment >1.05 bits/float in any method removes that seed/client for the entire window from every method.')
    print('Excluded (seed, client):', sorted(bad))
    print('Reasons and affected rounds/stages: failure_flags.csv. Source cases: coverage.csv.')
    for label, keep in masks.items():
        print(f'\n{label.upper()}: {int(keep.sum())}/400 rows per method; {int(keep.sum()) // 10}/40 seed/client windows retained')
        for name, mask in {'pooled window': keep, **{f'seed {s} window': keep & ref.seed.eq(s).to_numpy() for s in sorted(ref.seed.unique())},
                           'trained-only diagnostic': keep & ref.round_id.eq(10).to_numpy(), 'frozen-only diagnostic': keep & ref.round_id.gt(10).to_numpy()}.items():
            print(f'\nPRIMARY FULL-SI RANS — {name}, {int(mask.sum())} rows/method')
            square(data, mask, 'oracle_full_si_rans_stage_rates')
        print('\nNATIVE TRANSPORT: coder_stage_rates is full-SI oracle rANS for these three cases too; no independently measured native-temporal T or native sample-prior S transport exists here.')
        print('Their native-transport comparison is therefore —. The identical operational coder table follows for provenance.')
        square(data, keep, 'coder_stage_rates')
        for phase, selection in {'window': keep, 'trained diagnostic': keep & ref.round_id.eq(10).to_numpy(), 'frozen diagnostic': keep & ref.round_id.gt(10).to_numpy()}.items():
            print(f'\nSTAGE RD — {phase}; cumulative bits/float; scalar totals only at final stage; absent measurements —')
            print('method stage marginal joint_prior server_prior_total temporal_prior_total full_SI_prior native_rANS temporal_rANS full_SI_rANS WMAPE_dB (raw_%)')
            for method, rows in data.items():
                rows = rows[selection]
                wmape = stages(rows, 'stage_wmapes').mean(axis=0)
                for s in range(3):
                    numbers = []
                    for field in ('marginal_rate', 'quantizer_prior_stage_rates', 'server_si_prior_rate', 'temporal_si_prior_rate', 'oracle_full_si_prior_stage_rates'):
                        if field not in rows or (not field.endswith('stage_rates') and s != 2):
                            numbers.append('—')
                        elif field.endswith('stage_rates'):
                            numbers.append(f'{stages(rows, field).cumsum(axis=1).mean(axis=0)[s]:.6f}')
                        else:
                            value = rows[field].mean()
                            numbers.append('—' if pd.isna(value) else f'{value:.6f}')
                    numbers += ['—', '—', f"{stages(rows, 'oracle_full_si_rans_stage_rates').cumsum(axis=1).mean(axis=0)[s]:.6f}"]
                    print(method, s + 1, *numbers, f'{float(wmape_to_db(wmape[s])):.4f} ({wmape[s]:.4f}%)')
    print('\nSYMBOL ERRORS AND STAGE DIAGNOSTICS (all clients)')
    for method, rows in data.items():
        rates = stages(rows, 'oracle_full_si_rans_stage_rates').copy()
        if 'sample_payload_rate' in rows:
            rates[:, 0] -= rows.sample_payload_rate.fillna(0).to_numpy()
        print(method, 'symbol-error rows:', int(rows.symbol_error_rate.fillna(0).ne(0).sum()), 'dead increments <0.01:', (rates < .01).sum(axis=0).tolist(), 'blown increments >1.05:', (rates > 1.05).sum(axis=0).tolist())
print(out)
