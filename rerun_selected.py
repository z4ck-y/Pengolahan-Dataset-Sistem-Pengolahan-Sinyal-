# Use only to update already existing complete results after changing a loader/algorithm.
import sys,os,pandas as pd
from pathlib import Path
import process_all_datasets as p
from loaders import load
from models import run_models
selected=set(sys.argv[1:]);root=p.ROOT
if not selected:raise SystemExit('Specify dataset IDs')
for rec in load(p.D/'raw/Datasets'):
    if rec.dataset not in selected:continue
    p.process(rec)
    if len(p.inventory)%100==0:print('updated',len(p.inventory),flush=True)
for name,rows in [('inventory',p.inventory),('quality_audit',p.audit),('descriptive_stats',p.stats_rows),('filter_comparison',p.comparison),('processing_manifest',p.manifest)]:
    path=p.P/(name+'.csv');old=pd.read_csv(path,low_memory=False);new=pd.DataFrame(rows);pd.concat([old.loc[~old.dataset.isin(selected)],new],ignore_index=True).to_csv(path,index=False)
for (ds,stage),rows in p.features.items():p.csv(p.D/'features'/ds/(stage+'.csv'),rows)
# remove stale NPZs that are no longer applicable
manifest=pd.read_csv(p.P/'processing_manifest.csv');live=set(manifest.output.dropna())
for stage in ['cleaned','preprocessed','combined','convolved','filtered','frequency']:
    for ds in selected:
        for f in (p.D/stage/ds).glob('*.npz'):
            if str(f.relative_to(root)) not in live:f.unlink()
print('updated all',len(p.inventory),flush=True)
features={(f.parent.name,f.stem):pd.read_csv(f,low_memory=False).to_dict('records') for f in (p.D/'features').glob('*/*.csv') if f.stem in ['raw','cleaned','filtered','cycles','windows']}
run_models(root,features)
print('Done',flush=True)
