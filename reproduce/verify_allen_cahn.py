"""Independently verify the added saved-output Allen--Cahn analyses; never train."""
from pathlib import Path, PurePosixPath
import argparse,csv,hashlib,json
import numpy as np

parser=argparse.ArgumentParser(description=__doc__)
parser.add_argument('--evidence-root',type=Path,default=Path(__file__).resolve().parents[1])
parser.add_argument('--output',type=Path,required=True)
args=parser.parse_args();ROOT=args.evidence_root.resolve();A=ROOT/'results/allen_cahn'
CAMPAIGNS={'revision':'controlled','revision_parallel':'followup'}
assessment=json.loads((A/'assessment_receipt.json').read_text())
reference=json.loads((A/'reference_agreement_receipt.json').read_text())
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
assert sha(ROOT/'reproduce/allen_cahn_source/check_favorable_references_20261027.py')==reference['source_sha256']

def public_result_path(archived):
    directory, results, campaign, *relative = PurePosixPath(archived.replace('\\','/')).parts
    assert (directory, results) == ('pikan-dissertation', 'results'), archived
    return PurePosixPath('results', CAMPAIGNS[campaign], *relative).as_posix()

metrics={};largest={k:0. for k in ['relative_l2','linf','mae']}
for row in assessment['prediction_sources']:
    path=public_result_path(row['path'])
    p=ROOT/path;assert sha(p)==row['sha256']
    if path in metrics:continue
    with np.load(p,allow_pickle=False) as z:
        e=(z['pred'].astype('float64')-z['ref'].astype('float64')).reshape(-1)
        target=z['ref'].astype('float64').reshape(-1)
    metrics[path]={'relative_l2':float(np.sqrt(np.sum(e*e)/np.sum(target*target))),
                          'linf':float(np.abs(e).max()),'mae':float(np.abs(e).mean())}
assert len(metrics)==220
csvs=[]
csv_hashes={public_result_path(path):digest for path,digest in assessment['csv_sources'].items()}
for suite,campaign in [('core','controlled'),('extended','followup'),('sensitivity','followup')]:
    p=ROOT/f'results/{campaign}/reports/{suite}/runs.csv'
    assert sha(p)==csv_hashes[p.relative_to(ROOT).as_posix()]
    csvs.append(list(csv.DictReader(p.open(encoding='utf-8'))))
def result_for(r,campaign):
    paths=[f'results/{c}/runs/{r["run_id"]}/predictions.npz' for c in [campaign,'controlled','followup']]
    return metrics[next(p for p in paths if p in metrics)]
default_checks=0
for row in assessment['accuracy']:
    eps=row['epsilon'];campaign='controlled' if eps==.05 else 'followup'
    source=csvs[0 if eps==.05 else 1];metric=row['metric'];values={}
    for schedule in ['fixed','hybrid','uniform']:
        group=[r for r in source if r['benchmark']=='allen_cahn' and float(r['parameter'])==eps and r['model']=='bspline' and r['sampling']=='rar_d' and r['schedule']==schedule]
        assert len(group)==10
        values[schedule]={r['seed']:result_for(r,campaign)[metric] for r in group}
        assert np.isclose(np.median(list(values[schedule].values())),row[schedule+'_median'],rtol=1e-5,atol=1e-8)
        for r in group:largest[metric]=max(largest[metric],abs(result_for(r,campaign)[metric]-float(r[metric])))
    assert sum(v<values['fixed'][k] for k,v in values['hybrid'].items())==row['hybrid_vs_fixed_seed_wins']==10
    default_checks+=1
assert default_checks==6
sens=csvs[2]
for row in assessment['sensitivity']:
    ids=set(row['run_ids']);group=[r for r in sens if r['run_id'] in ids and r['benchmark']=='allen_cahn' and float(r['parameter'])==.05]
    assert len(group)==10
    vals=np.array([result_for(r,'followup')['relative_l2'] for r in group])
    for key,value in [('median',np.median(vals)),('q1',np.quantile(vals,.25)),('q3',np.quantile(vals,.75)),('min',vals.min()),('max',vals.max())]:
        assert np.isclose(value,row[key],rtol=1e-5,atol=1e-8),(row['label'],key)
assert len(assessment['sensitivity'])==16
fine_endpoints=0
for row in reference['settings']:
    eps=row['epsilon'];fields={};pts=None
    for n in [256,513,1025]:
        with np.load(A/f'reference_ac_{eps:g}_{n}.npz',allow_pickle=False) as z:
            if pts is None:pts=z['pts'].copy()
            assert np.array_equal(pts,z['pts']);fields[n]=z['ref'].astype(float).reshape(-1)
    campaign='controlled' if eps==.05 else 'followup';source=csvs[0 if eps==.05 else 1]
    records={r['run_id']:r for r in source}
    fine=fields[1025];calculated=[];stored=None
    for endpoint in row['all_saved_endpoint_metrics']:
        run=records[endpoint['run_id']]
        path=ROOT/f'results/{campaign}/runs/{run["run_id"]}/predictions.npz'
        with np.load(path,allow_pickle=False) as z:
            assert np.array_equal(pts,z['pts'])
            stored=z['ref'].astype(float).reshape(-1);e=z['pred'].astype(float).reshape(-1)-fine
        values={'relative_l2':float(np.sqrt(np.sum(e*e)/np.sum(fine*fine))),'maximum':float(np.abs(e).max())}
        for key,value in values.items():assert np.isclose(value,endpoint[key],rtol=1e-11,atol=1e-13)
        calculated.append({**endpoint,**values});fine_endpoints+=1
    for name,a,b in [('stored_vs_reconstructed_256',stored,fields[256]),('stored_vs_1025',stored,fine),('513_vs_1025',fields[513],fine)]:
        difference=a-b
        assert np.isclose(np.sqrt(np.sum(difference*difference)/np.sum(b*b)),row['agreement'][name]['relative_l2'],rtol=1e-11)
        assert np.isclose(np.abs(difference).max(),row['agreement'][name]['maximum'],rtol=1e-11)
    for metric in ['relative_l2','maximum']:
        for schedule in ['fixed','hybrid','uniform']:
            median=np.median([x[metric] for x in calculated if x['schedule']==schedule])
            assert np.isclose(median,row['finer_reference_medians'][schedule][metric],rtol=1e-11)
        fixed={x['seed']:x[metric] for x in calculated if x['schedule']=='fixed'}
        wins=sum(x[metric]<fixed[x['seed']] for x in calculated if x['schedule']=='hybrid')
        assert wins==row['paired_comparisons'][metric]['hybrid_vs_fixed_wins']==10
assert fine_endpoints==60
table=(A/'reference_validation.tex').read_text(encoding='utf-8')
for eps in reference['settings']:
    for metric in ['relative_l2','maximum']:
        for schedule in ['fixed','hybrid','uniform']:
            mant,exp=f"{eps['finer_reference_medians'][schedule][metric]:.2e}".split('e')
            assert f'{mant}\\times10^{{{int(exp)}}}' in table
result={'passed':True,'prediction_archives_hash_and_metric_checks':len(metrics),'default_group_metric_checks':default_checks,'sensitivity_configurations':16,'finer_reference_endpoints':fine_endpoints,'reference_arrays':6,'table_S17_rounded_metrics_verified':True,'source_snapshot_matches_measured_receipt':True,'largest_primary_metric_discrepancies':largest,'training_launched':False,'primary_results_changed':False}
args.output.parent.mkdir(parents=True,exist_ok=True)
args.output.write_text(json.dumps(result,indent=2),encoding='utf-8')
print(json.dumps(result,indent=2))
