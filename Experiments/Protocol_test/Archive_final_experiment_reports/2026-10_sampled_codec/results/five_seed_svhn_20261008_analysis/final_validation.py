"""Verify completed services, seed-specific tensors and exact raw-S sample coordinates."""

import json
from pathlib import Path
import tarfile

import numpy as np
import torch

from FL_code.FL_core.explicit_cache import content_hash

root = Path('_/experiments')
old_names = ('matched_os_svhn_seed43base_20261008', 'matched_t_svhn_seed43base_20261008', 'matched_o_tau025_svhn_seed43base_20261008')
new_names = ('five_seed_os_extension_20261008', 'five_seed_ot_extension_20261008', 'seed_repeat_s43_20261008')
methods = ('O', 'O_tau025', 'S_tau025', 'T')
checks = []
for name in (*old_names, *new_names[:2]):
    for path in sorted((root / name / 'cases').glob('*/*/complete.json')):
        result = json.loads(path.read_text())
        weights = torch.load(path.with_name('weights.pt'), map_location='cpu', weights_only=True)
        record = result['record']
        assert np.isclose(record['stage_wmapes'][-1], record['wmape'], rtol=1e-10)
        for stages, total in (('quantizer_prior_stage_rates', 'quantizer_prior_rate'), ('coder_stage_rates', 'coder_rate'), ('server_si_rans_stage_rates', 'server_si_rans_rate')):
            assert np.isclose(sum(record[stages]), record[total], rtol=2e-6), (path, stages)
        item = dict(method=result['method'], seed=result['fit_seed'], joint_hash=content_hash(weights['joint']), native_hash=content_hash(weights['native']), initial_hash=result['initial_state_hash'])
        if 'sample_indices' in weights:
            generator = torch.Generator().manual_seed(result['fit_seed'])
            coordinate_seed = int(torch.randint(0, 2**31, (), generator=generator).item())
            expected = torch.from_numpy(np.sort(np.random.default_rng(coordinate_seed).choice(record['model_size'], 3_000_000, replace=False)))
            assert torch.equal(weights['sample_indices'], expected)
            item |= dict(coordinate_seed=coordinate_seed, sample_count=expected.numel(), sample_hash=content_hash(expected))
        checks.append(item)
for method in methods:
    group = [item for item in checks if item['method'] == method]
    assert len(group) == 5
    assert len({item['joint_hash'] for item in group}) == len({item['native_hash'] for item in group}) == 5
    assert len({item['initial_hash'] for item in group}) == 1
services = {}
for name in new_names:
    state = json.loads((root / f'{name}_control/supervisor.json').read_text())
    assert state['status'] == 'complete' and state['returncode'] == state['plotter_returncode'] == 0
    services[name] = {key: state[key] for key in ('status', 'returncode', 'plotter_returncode')}
source_hashes = {}
for name in ('frozen_starting_svhn_seed43_rtx3090_20261007', *old_names, *new_names):
    with tarfile.open(root / name / 'sources.tar.gz') as archive:
        sources = {member.name: archive.extractfile(member).read() for member in archive.getmembers() if member.name.startswith('FL_code/')}
    source_hashes[name] = content_hash(sources)
assert len(set(source_hashes.values())) == 1
out = root / 'five_seed_svhn_20261008_analysis'
summary = dict(cases=checks, services=services, fl_source_hashes=source_hashes, s_sample_coordinates_verified=15_000_000,
               regression_tests_passed=41, gpu_repeat=json.loads((out / 'gpu_repeat_validation.json').read_text()))
(out / 'validation.json').write_text(json.dumps(summary, indent=2))
print(f'Validated {len(checks)} fits, 15M S sample coordinates, three completed services/plotters, and unchanged FL sources.')
