"""Rebuild main/ablation BAcc tables from seed/domain metrics, and audit NTR versions."""
from pathlib import Path
import argparse
import json
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
RUNS = ROOT/'runs'
SEEDS = {7,17,23,42,1337}
TARGETS = ['hmc','isruc','shhs_ahi_lt5','sleepedf']
METHODS = ['Source-only','PSDNorm','CMMN','Tent','EATA','SAR','SF-UIDA','PASF']

def frames_for(backbone):
    prefix = '' if backbone=='usleep' else 'cnn_transformer_'
    baseline = pd.read_csv(RUNS/f'{prefix}lodo4_tta_baselines_multiseed/all_methods_by_seed_domain.csv')
    baseline = baseline[baseline.method.isin(METHODS)]
    if backbone=='usleep':
        extra = pd.read_csv(RUNS/'usleep_missing_baselines_summary/seed_target_metrics.csv')
        extra['method'] = extra.method.replace({'SF-UIDA-style':'SF-UIDA'})
    else:
        rows = []
        for method, folder in [('PSDNorm','psdnorm'),('CMMN','cmmn')]:
            for path in sorted((RUNS/f'cnn_transformer_{folder}_lodo4_multiseed').glob('seed*/*/target_source_only_metrics.json')):
                metrics = json.loads(path.read_text(encoding='utf-8'))['metrics']
                rows.append(dict(seed=int(path.parents[1].name[4:]), target=path.parent.name,
                                 method=method, balanced_accuracy=metrics['balanced_accuracy']))
        extra = pd.DataFrame(rows)
        sf = pd.read_csv(RUNS/'cnn_transformer_sf_uida_sc_multiseed_v1/seed_target_metrics.csv')
        sf = sf[sf.method.eq('sf_uida_sc_v1')].copy()
        sf['method'] = 'SF-UIDA'
        extra = pd.concat([extra,sf],ignore_index=True)
    ablation = pd.read_csv(RUNS/f'{backbone}_pasf_component_ablation_multiseed/component_ablation_by_seed_domain.csv')
    final = ablation[ablation.variant.eq('no_smoothing')].copy()
    final['method'] = 'PASF'
    return pd.concat([baseline,extra,final],ignore_index=True), ablation

def aggregate(frame, group_col):
    if frame.duplicated([group_col,'seed','target']).any():
        raise ValueError('Duplicate seed/domain metric')
    rows = []
    for label, part in frame.groupby(group_col):
        if set(part.seed)!=SEEDS or set(part.target)!=set(TARGETS) or len(part)!=20:
            raise ValueError(f'Incomplete five-seed/four-domain matrix: {label}')
        for target in [*TARGETS,'four_domain_macro']:
            values = (part.groupby('seed').balanced_accuracy.mean() if target=='four_domain_macro'
                      else part.loc[part.target.eq(target),'balanced_accuracy']) * 100
            rows.append({group_col:label, 'scope':target,'mean_percent':values.mean(),
                         'sd_percent':values.std(ddof=1), 'n_seeds':len(values)})
    return pd.DataFrame(rows)

def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--strict-manuscript', action='store_true',
                        help='Exit nonzero on any mismatch with the captured manuscript, including known discrepancies')
    args = parser.parse_args()
    output = ROOT/'output/paper_tables'
    output.mkdir(parents=True,exist_ok=True)
    main_tables, component_tables, ntr_rows = [],[],[]
    for backbone in ['usleep','cnn_transformer']:
        frame, ablation = frames_for(backbone)
        result = aggregate(frame,'method')
        result.insert(0,'backbone',backbone)
        main_tables.append(result)
        ablation = ablation[ablation.variant.ne('pasf')].copy()
        ablation['variant'] = ablation.variant.replace({'no_smoothing':'PASF (direct residual)'})
        result = aggregate(ablation,'variant')
        result.insert(0,'backbone',backbone)
        component_tables.append(result)
        directory = 'normal_subject_negative_transfer' if backbone=='usleep' else 'cnn_transformer_normal_subject_negative_transfer'
        old = pd.read_csv(RUNS/directory/'stable_negative_transfer_summary.csv')
        old = old[old.method.eq('pasf') & old.scope.eq('four_domain_macro')].iloc[0]
        direct_dir = 'usleep_pasf_component_ablation_multiseed' if backbone=='usleep' else directory
        direct = pd.read_csv(RUNS/direct_dir/'no_smoothing_stable_negative_transfer_summary.csv')
        direct = direct[direct.scope.eq('four_domain_macro')].iloc[0]
        for name,row in [('archived_smoothed',old),('final_direct_residual',direct)]:
            ntr_rows.append(dict(backbone=backbone,configuration=name,
                ntr_percent=100*row.stable_negative_transfer_rate,delta_f1_pp=100*row.mean_delta_macro_f1))
    main_table = pd.concat(main_tables,ignore_index=True)
    components = pd.concat(component_tables,ignore_index=True)
    main_table.to_csv(output/'main_balanced_accuracy.csv',index=False)
    components.to_csv(output/'component_balanced_accuracy.csv',index=False)
    pd.DataFrame(ntr_rows).to_csv(output/'negative_transfer_version_audit.csv',index=False)
    expected = json.loads((ROOT/'tests/fixtures/manuscript_expected_main.json').read_text(encoding='utf-8'))
    mismatches = []
    for item in expected['cells']:
        row = main_table[(main_table.backbone==item['backbone']) & (main_table.method==item['method'])
                         & (main_table.scope==item['scope'])].iloc[0]
        if f'{row.mean_percent:.2f}' != item['mean'] or f'{row.sd_percent:.2f}' != item['sd']:
            mismatches.append(dict(expected=item,actual_mean=f'{row.mean_percent:.2f}',actual_sd=f'{row.sd_percent:.2f}'))
    # Compare each component's mean and sample SD against the preserved historical summary.
    for backbone in ['usleep','cnn_transformer']:
        reference = pd.read_csv(RUNS/f'{backbone}_pasf_component_ablation_multiseed/component_ablation_summary.csv')
        for original_name in ['marginal','shared_only','prevalence_weighted','no_smoothing']:
            label = 'PASF (direct residual)' if original_name=='no_smoothing' else original_name
            a = components[(components.backbone==backbone)&(components.variant==label)&(components.scope=='four_domain_macro')].iloc[0]
            b = reference[reference.variant.eq(original_name)].iloc[0]
            assert abs(a.mean_percent-100*b.balanced_accuracy_mean)<1e-10
            assert abs(a.sd_percent-100*b.balanced_accuracy_sd)<1e-10
    report = dict(status='manuscript_discrepancies' if mismatches else 'matched',
        main_table_cells_checked=len(expected['cells']), main_table_mismatches=mismatches,
        component_rows_checked=8, negative_transfer_note='Manuscript PASF NTR uses archived smoothed configuration; main BAcc uses direct residual. See docs/AUDIT.md.',
        negative_transfer=ntr_rows, inference_rerun=False)
    (output/'verification.json').write_text(json.dumps(report,indent=2)+'\n',encoding='utf-8')
    print(main_table[main_table.scope.eq('four_domain_macro')].to_string(index=False))
    print(f'Main table: {len(expected["cells"])} cells checked; {len(mismatches)} mismatches. Eight component rows checked.')
    print('NTR configuration discrepancy is documented; original archives and manuscript were not changed.')
    if mismatches:
        print('WARNING: manuscript mismatches recorded in verification.json; see docs/AUDIT.md.')
    if mismatches and args.strict_manuscript:
        raise SystemExit(1)

if __name__ == '__main__':
    main()
