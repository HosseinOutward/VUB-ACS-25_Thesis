"""Interpret the selected top ten with controlled configuration pairs and matched seed checks."""
from importlib import import_module
from pathlib import Path
import csv
import json
from typing import Any

from importlib import import_module

_seed_tables = import_module("Experiments.Protocol_test.Archive_final_experiment_reports.2026-10_sampled_codec.code.five_seed_tables")
mean_points, mean_rate = _seed_tables.mean_points, _seed_tables.mean_rate
_grid = import_module("Experiments.Protocol_test.Archive_final_experiment_reports.2026-10_sampled_codec.code.sampled_local_grid")
gap = _grid.gap


def main() -> None:
    """Save trimmed RD comparisons and common-span effects without averaging gap percentages."""
    root = Path('_/experiments/s_local_grid5_20261008/final_analysis')
    with (root/'comparison_with_t/s_vs_o_avg_trimmed.csv').open() as stream:
        configurations = list(csv.DictReader(stream))
    top = sorted(configurations, key=lambda row: float(row['s_avg_vs_o_trimmed']))[:10]
    catalog = {row['label']: row for row in configurations}
    points = json.loads((root/'comparison_with_t/aggregate_points.json').read_text())['best_three']
    runs = json.loads((root/'raw_records.json').read_text())
    low, high = json.loads((root/'selection.json').read_text())['common_distortion_db']
    pairs = [('Batch 5000 → 7500', 'S03', 'S04'), ('Batch 5000 → 7500', 'S31', 'S32'),
             ('Epochs 28 → 42', 'S08', 'S34'), ('Samples 2.4M → 3.6M', 'S32', 'S34'),
             ('Tau .20 → .30', 'S04', 'S08'), ('Tau .20 → .30', 'S28', 'S32'),
             ('LR .8× → 1.2×', 'S28', 'S37'), ('Tau .20 → .25', 'S19', 'S22')]
    effects: list[dict[str, Any]] = []
    fields = ('sample_size', 'train_batch_size', 'train_epochs', 'lr_multiplier', 'tau')
    for change, first, second in pairs:
        assert sum(float(catalog[first][field]) != float(catalog[second][field]) for field in fields) == 1
        rates = {label: mean_rate(points[label], low, high) for label in (first, second)}
        seed_rates = {label: {run['fit_seed']: mean_rate(mean_points([run['record']]), low, high)
                     for run in runs[catalog[label]['name']]} for label in (first, second)}
        deltas = [seed_rates[second][seed]-seed_rates[first][seed] for seed in range(43, 48)]
        effects.append(dict(change=change, first=first, second=second,
            first_trimmed_vs_o_trimmed=gap(points[first], points['O']), second_trimmed_vs_o_trimmed=gap(points[second], points['O']),
            first_common_mean_bpf=rates[first], second_common_mean_bpf=rates[second],
            common_trimmed_rate_change_percent=100*(rates[second]/rates[first]-1),
            improved_paired_seeds=sum(delta<0 for delta in deltas), paired_seed_deltas_bpf=deltas))
    with (root/'top10_controlled_effects.csv').open('w') as stream:
        writer=csv.DictWriter(stream, fieldnames=list(effects[0]));writer.writeheader();writer.writerows(effects)
    (root/'top10_controlled_effects.json').write_text(json.dumps(dict(selection='top ten S avg vs O trimmed, ascending',
        common_distortion_db=[low, high], selected=top, effects=effects), indent=2))
    lines = ['# Configuration effects in the selected top ten S variants', '',
        'The ten variants are selected from the previous S avg vs O trimmed ordering. They are displayed below in S trimmed vs O trimmed order.',
        'Avg means all five seeds; trimmed means each configuration’s independently selected best three. Original O configuration is used. O trimmed retains seeds 43,46,47.',
        'Full-SI equal-distortion rate changes (%); negative favors S trimmed. These are one-client/one-round trained diagnostics.', '',
        '| Variant | Samples | Batch | Epochs | LR × | Tau | S trimmed vs O trimmed % | S retained seeds |',
        '|---|---:|---:|---:|---:|---:|---:|---|']
    for row in sorted(top, key=lambda row: float(row['s_trimmed_vs_o_trimmed'])):
        lines.append(f"| {row['label']} | {int(row['sample_size'])/1e6:g}M | {row['train_batch_size']} | {row['train_epochs']} | {row['lr_multiplier']} | {row['tau']} | {float(row['s_trimmed_vs_o_trimmed']):+.3f} | {row['retained_seeds']} |")
    lines.extend(['', '## Controlled changes', '',
        'Only one parameter changes within each pair. The RD columns use each S curve’s shared range with O trimmed.',
        f'The rate-effect and paired-seed columns use the same WMAPE dB range [{low:.9f}, {high:.9f}], preventing changes in comparison range from being mistaken for parameter effects.',
        'Paired-seed counts use all five same-seed comparisons before trimming. Best-three averages can retain different seeds.', '',
        '| Change | Pair | Before vs O trimmed % | After vs O trimmed % | Common-span trimmed rate change % | Improved paired seeds / 5 |',
        '|---|---|---:|---:|---:|---:|'])
    for row in effects:
        lines.append(f"| {row['change']} | {row['first']} → {row['second']} | {row['first_trimmed_vs_o_trimmed']:+.3f} | {row['second_trimmed_vs_o_trimmed']:+.3f} | {row['common_trimmed_rate_change_percent']:+.3f} | {row['improved_paired_seeds']} |")
    lines.extend(['', '## Interpretation', '',
        '- Batch size: 7500 improves the trimmed comparison in S03→S04 and S31→S32. Only 2/5 same-seed comparisons improve in each pair, so this is a selected-best-three effect rather than a consistent per-seed gain.',
        '- Epochs: at 3.6M samples, batch 7500, LR .8× and tau .30, 42 epochs worsens S08→S34. The common-span trimmed rate rises 1.662%; four of five individual seeds also worsen.',
        '- Sample count: at 42 epochs, batch 7500, LR .8× and tau .30, raising 2.4M to 3.6M worsens S32→S34. Four of five seeds worsen; increasing the sample pool is not universally helpful.',
        '- Tau interacts with the other settings: .20→.30 worsens S04→S08 at 28 epochs/3.6M, but improves S28→S32 at 42 epochs/2.4M. At the center, .20→.25 improves S19→S22 in four of five seeds.',
        '- LR: seven selected variants use .8×, but that frequency comes from selecting top-performing configurations. In the isolated S28→S37 change, .8×→1.2× is nearly tied against O trimmed (+1.706% versus +1.743%); the common-span trimmed rate slightly improves by .300%. There is no consistent preference from that pair.',
        '- Center: S22 is the best setting among the measured one-axis changes about the center. Every individual lower/higher change in epochs, LR, tau, sample count or batch worsens its trimmed gap against O trimmed. S04 improves the reported gap through several simultaneous changes, rather than one universally favorable knob.',
        '- Interpretation limits: changing the selected seeds contributes to the trimmed results. Epochs and batch size also change the optimizer trajectory and the subsequent prior’s continuing RNG stream. These measurements do not isolate a mechanistic explanation such as overfitting.', '',
        'S04 is closest to O trimmed within this selected ten (+0.457%). None of these ten beats O trimmed.',
        '[All 43 variants and cross-cohort comparisons](S_O_AVG_TRIMMED_REPORT.md).'])
    (root/'S_TOP10_CONFIG_EFFECTS.md').write_text('\n'.join(lines)+'\n')
    print('\n'.join(lines[:len(top)+8]))
    print('Verified eight single-parameter pairs; saved paired-seed checks and common-span rates.')


if __name__ == '__main__':
    main()
