"""Extend the completed S grid with matched T controls, excluding tuned O."""
from importlib import import_module
from datetime import datetime
from pathlib import Path
import csv
import json
from typing import Any

import numpy as np

from importlib import import_module

_seed_tables = import_module("Experiments.Protocol_test.Archive_final_experiment_reports.2026-10_sampled_codec.code.five_seed_tables")
mean_points, mean_rate = _seed_tables.mean_points, _seed_tables.mean_rate
_grid = import_module("Experiments.Protocol_test.Archive_final_experiment_reports.2026-10_sampled_codec.code.sampled_local_grid")
gap, load_plan, valid_curve = _grid.gap, _grid.load_plan, _grid.valid_curve
_comparison_tables = import_module("Experiments.Protocol_test.Archive_final_experiment_reports.2026-10_sampled_codec.code.starting_model_tables")
matrix_text = _comparison_tables.matrix_text


def main() -> None:
    """Publish all-five/best-three S/O/T/F comparisons from the completed saved measurements."""
    plan = load_plan(Path('Experiments/Protocol_test/Archive_final_experiment_reports/2026-10_sampled_codec/plans/s_local_grid5_20261008.json'))
    source = plan.output_root / 'final_analysis'
    destination = source / 'comparison_with_t'
    selection = json.loads((source/'selection.json').read_text())
    low, high = selection['common_distortion_db']
    cohorts = json.loads((source/'aggregate_points.json').read_text())
    t_runs = []
    runtime = json.loads((plan.control_roots[0]/'test_config.json').read_text())
    for name in ('matched_t_svhn_seed43base_20261008', 'five_seed_ot_extension_20261008'):
        root = Path('_/experiments')/name
        manifest = json.loads((root/'test_config.json').read_text())
        assert all(manifest[key] == runtime[key] for key in ('reference_manifest', 'baseline_state_hash', 'numerical_runtime'))
        t_runs.extend(json.loads(path.read_text()) for path in (root/'cases').glob('T_seed*/*/complete.json'))
    t_runs.sort(key=lambda run: run['fit_seed'])
    assert [run['fit_seed'] for run in t_runs] == list(plan.seeds)
    assert all(run['record']['symbol_error_rate'] == 0 for run in t_runs)
    ranked = []
    for run in t_runs:
        point = mean_points([run['record']])
        assert valid_curve(point) and min(point['wmape_db']) <= low < high <= max(point['wmape_db'])
        ranked.append((mean_rate(point, low, high), run))
    t_best = [run for _score, run in sorted(ranked, key=lambda pair: (pair[0], pair[1]['fit_seed']))[:3]]
    for cohort, t_group in (('all_five', t_runs), ('best_three', t_best)):
        cohorts[cohort].pop('O_tau025')
        cohorts[cohort]['T'] = mean_points([run['record'] for run in t_group])
        cohorts[cohort] = {name: cohorts[cohort][name] for name in ('O', 'T', 'F*')} | {
            name: point for name, point in cohorts[cohort].items() if name.startswith('S')}
    with (source/'summary.csv').open() as stream:
        configurations = {row['label']: row for row in csv.DictReader(stream)}
    summary = [dict(cohort=cohort, method=name,
        **({key: configurations[name][key] for key in ('sample_size', 'train_batch_size', 'train_epochs', 'lr_multiplier', 'tau')} if name.startswith('S') else {}),
        **{f'rd_gap_vs_{control}': gap(point, points[control]) for control in ('O', 'T', 'F*')},
        retained_seeds=([run['fit_seed'] for run in t_best] if cohort=='best_three' and name=='T' else
                       [row['seed'] for row in selection['runs'] if row['label']==name and row['retained']] if cohort=='best_three' and name!='F*' else
                       list(plan.seeds) if name!='F*' else [43]),
        final_full_si_bpf=point['server_si_rans_stage_rates'][-1], final_raw_wmape_percent=point['stage_wmapes'][-1])
        for cohort, points in cohorts.items() for name, point in points.items()]
    fields = ('quantizer_prior_stage_rates', 'temporal_si_prior_stage_rates', 'server_si_prior_stage_rates',
              'coder_stage_rates', 'temporal_si_rans_stage_rates', 'server_si_rans_stage_rates')
    stage_rows = [dict(cohort=cohort, method=name, stage=i+1, marginal=point['marginal_rate'] if i==2 else None,
        **{field: point[field][i] if point[field] is not None else None for field in fields},
        wmape_db=point['wmape_db'][i], raw_wmape_percent=point['stage_wmapes'][i])
        for cohort, points in cohorts.items() for name, point in points.items() for i in range(3)]
    matrix_rows = [dict(cohort=cohort, rate_source=field, row=name, column=other, rate_change_percent=gap(point, reference, field))
        for cohort, points in cohorts.items() for field in ('server_si_rans_stage_rates', 'coder_stage_rates')
        for name, point in points.items() for other, reference in points.items()]
    for filename, rows in (('summary.csv', summary), ('stage_points.csv', stage_rows), ('comparison_gaps.csv', matrix_rows)):
        with (destination/filename).open('w') as stream:
            writer=csv.DictWriter(stream, fieldnames=list(dict.fromkeys(key for row in rows for key in row)))
            writer.writeheader()
            writer.writerows(rows)
    (destination/'aggregate_points.json').write_text(json.dumps(cohorts, indent=2))
    (destination/'t_selection.json').write_text(json.dumps(dict(common_distortion_db=[low, high], retained_seeds=[run['fit_seed'] for run in t_best],
        runs=[dict(seed=run['fit_seed'], mean_full_si_bpf=score, retained=run in t_best) for score, run in ranked], raw_runs=t_runs), indent=2))

    def cell(value: float | None) -> str:
        """Render missing measurements without substituting other rate sources."""
        return f'{value:+.6f}' if value is not None and np.isfinite(value) else '—'

    lines = ['# Completed S variants versus original O, T and F', '',
        '**Complete: all 43 S configurations have five fit seeds (43–47); 210 new fits plus five reused center fits.**',
        f'Generated: {datetime.now().astimezone().isoformat(timespec="seconds")}.',
        'Original O configuration is used; tuned O is excluded. F* is the fixed seed-43 starting model without quantizer or prior fitting.',
        'Full-SI rANS is primary. T uses a separately measured full-SI prior for this comparison; its native temporal transport has separate tables below.',
        'Best-three retains each method’s lowest mean interpolated full-SI rates over the same selection range, then averages cumulative rates and raw WMAPE before converting to dB. Individual gap percentages are never averaged.',
        f'Selection WMAPE dB range: [{low:.9f}, {high:.9f}]. T retained seeds: {sorted(run["fit_seed"] for run in t_best)}.',
        'RD gaps compare each pair over its shared distortion range. Negative favors the row. Static trained-round diagnostic: one client/round; no client exclusions, retained 1/1 with and without exclusions.',
        'Center S is S22: 3M samples, batch 6250, 35 epochs, LR 1×, tau 0.25. LR center is 0.000850922952939808.',
        'The earlier two-seed snapshot remains historical; the tables here use the completed five-seed study.',
        '[Grid plots and parameter interactions](S_LOCAL_GRID_REPORT.md).', '']
    for cohort, points in cohorts.items():
        lines.extend([f'## {cohort}', '', '| Method | Samples | Batch | Epochs | LR × | Tau | RD vs O % | RD vs T % | RD vs F* % | Final full-SI bpf | Final raw WMAPE % | Retained seeds |',
            '|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|'])
        for row in summary:
            if row['cohort']==cohort:
                lines.append(f"| {row['method']} | " + ' | '.join(str(row.get(field, '—')) for field in ('sample_size', 'train_batch_size', 'train_epochs', 'lr_multiplier', 'tau')) + ' | ' +
                    ' | '.join(cell(row[field]) for field in ('rd_gap_vs_O', 'rd_gap_vs_T', 'rd_gap_vs_F*', 'final_full_si_bpf', 'final_raw_wmape_percent')) + f" | {row['retained_seeds']} |")
        for field in ('server_si_rans_stage_rates', 'coder_stage_rates'):
            lines.extend(['', f'### {field}: full square RD changes (%)', '', 'Row vs column; reverse entries recomputed. With/without client exclusions identical.', '', '```text', matrix_text(points, field), '```'])
        lines.extend(['', '### Cumulative stage measurements (bits/float)', '', 'Marginal scalar totals appear only at the final stage. F* priors are frozen, without refitting. — is unmeasured.', '',
            '| Method | Stage | Marginal | Joint/pre-prior fit | Temporal prior | Full-SI prior | Native rANS | Temporal rANS | Full-SI rANS | WMAPE dB | Raw WMAPE % |',
            '|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|'])
        for row in stage_rows:
            if row['cohort']==cohort:
                lines.append(f"| {row['method']} | {row['stage']} | " + ' | '.join(cell(row[field]) for field in ('marginal', *fields, 'wmape_db', 'raw_wmape_percent')) + ' |')
    diagnostics = [row for row in json.loads((source/'diagnostics.json').read_text()) if row['flags']]
    lines.extend(['', '## Diagnostics', '', 'All native symbol errors are zero; all individual stage RD curves are monotone.',
        *[f"- {row['config']} seed {row['seed']}: {', '.join(row['flags'])}." for row in diagnostics],
        'The flagged small stage rate is retained in the all-five mean; no client exclusion or silent removal is applied. Per-stage marginal entropy was not measured, so symbol death is not inferred.', '',
        f'Raw data, CSV/JSON tables and reproducible report source: `{destination}`.'])
    (destination/'S_LOCAL_GRID_COMPARISON_REPORT.md').write_text('\n'.join(lines)+'\n')
    print(json.dumps(dict(methods_per_cohort={key:len(points) for key,points in cohorts.items()},
        t_best_seeds=sorted(run['fit_seed'] for run in t_best), selected=[row for row in summary if row['method'] in ('S03','S04','S05','S08','S22','S25','S26')]),indent=2))


if __name__ == '__main__':
    main()
