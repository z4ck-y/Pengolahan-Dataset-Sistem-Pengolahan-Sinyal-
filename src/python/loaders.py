from pathlib import Path
from dataclasses import dataclass,field
import numpy as np,pandas as pd,h5py
@dataclass
class Record:
    dataset:str; id:str; source:str; x:np.ndarray; axis:np.ndarray; channels:list; axis_unit:str; label:str=''; group:str=''; meta:dict=field(default_factory=dict)

def load(root):
    root=Path(root); path=lambda q: next(root.glob(q)); rel=lambda p:str(p.relative_to(root));
    d=path('Dataset for electronic*'); p=next(d.glob('*.xlsx')); wb=pd.ExcelFile(p)
    for sheet in wb.sheet_names:
        f=pd.read_excel(wb,sheet_name=sheet); c=[i for i in f if str(i).startswith('MQ')]; yield Record('beef',sheet,rel(p),f[c].to_numpy(float),f.Minute.to_numpy(float),c,'min',group=sheet,meta={'TVC':f.TVC.tolist(),'quality':f.Label.tolist()})
    d=path('The dataset for pork*'); c=['MQ2','MQ4','MQ6','MQ9','MQ135','MQ136','MQ137','MQ138','temperature','RH']
    for p in sorted(d.glob('Data_Pork_Adulteration/*.csv')):
        x=pd.read_csv(p,header=None).to_numpy(float); yield Record('pork',p.stem,rel(p),x,np.arange(len(x)),c,'stored_index',p.stem.split('_')[0],p.stem,{'period_source':'module 2 p.2 suggests 2 s for 60 rows only; original archive includes 120-row records; common index used for comparability','nominal_period_s_if_60_rows':2 if len(x)==60 else None,'class_meaning':'conflict retained as codes'})
    d=path('NH3H2*');p=next(d.glob('*.csv')); f=pd.read_csv(p);c=list(f.columns[:10]); run=f[['Gas A','Gas B','Label']].ne(f[['Gas A','Gas B','Label']].shift()).any(axis=1).cumsum()
    for k,g in f.groupby(run,sort=False):
        a,b,l=g[['Gas A','Gas B','Label']].iloc[0]; yield Record('nh3h2',f'condition_{k:02}',rel(p),g[c].to_numpy(float),np.arange(len(g)),c,'stored_index',str(l),f'{a},{b}',{'Gas_A':float(a),'Gas_B':float(b),'label_source':str(l),'concentration_unit':'not stated in original documentation'})
    d=path('Mixed explosives*');p=next(d.rglob('*.h5'));labels=next(d.rglob('*.txt')).read_text().splitlines()
    with h5py.File(p) as h:
        x=h['dataset_1'][:]
    for k,a in enumerate(x):yield Record('explosives',f'row_{k:03}',rel(p),a.T,np.arange(a.shape[1]),['temperature']+[f'MOX{i}' for i in range(1,7)],'s',labels[k],meta={'augmented':True,'parent_id':'unknown'})
    d=path('Multi-Task*');p=next(d.glob('*.xlsx')); x=pd.read_excel(p,header=None).iloc[2:].to_numpy(float);c=[f'IDA{i}-S{j}' for i in range(1,9) for j in range(1,8)];yield Record('polymer','full',rel(p),x,np.arange(len(x))*30,c,'s',group='single_run',meta={'cycle_nominal_samples':80,'cycle_labels':'not in workbook'})
    d=path('Staircase*');p=d/'data.xlsx'; x=pd.read_excel(p,header=None).to_numpy(float);l=pd.read_excel(d/'label.xlsx',header=None).iloc[:,0];
    for k,a in enumerate(x):yield Record('staircase',f'row_{k:03}',rel(p),a.reshape(30,15).T,2.6+0.2*np.arange(15),[f'MOS{i:02}' for i in range(1,31)],'V_heater',str(l.iloc[k]),f'row_{k:03}')
    d=path('Calibration*');
    for p in sorted(d.glob('data/dataset/**/*.txt')):
        # Original Class_test.py selects columns 5:51. Names are positional, not invented sensor identities.
        f=pd.read_csv(p,sep=r'\s+',header=None,usecols=list(range(2,4))+list(range(5,51)),encoding='utf-8',encoding_errors='replace',on_bad_lines='error');x=f.iloc[:,2:].apply(pd.to_numeric,errors='coerce').to_numpy(float); t=pd.to_datetime(f.iloc[:,0].astype(str)+' '+f.iloc[:,1].astype(str),errors='coerce'); axis=(t-t.iloc[0]).dt.total_seconds().to_numpy(); parts=p.stem.split('-');yield Record('calibration',p.stem,rel(p),x,axis,[f'field_{i:02}' for i in range(5,51)],'s',parts[1] if len(parts)>1 else '',p.stem,{'batch':parts[0][:6],'concentration':parts[2] if len(parts)>2 else '', 'nominal_period_s':1,'channel_mapping':'original Class_test.py columns 5:51; exact identities not asserted'})
    d=path('MOS-Based*');
    for p in sorted(d.rglob('*.csv')):
        f=pd.read_csv(p); f['label']=f.get('label',f.get('level',pd.Series('unknown',index=f.index))).fillna('unknown').astype(str).str.strip().str.lower();f[['object','reading']]=f.value.str.split(':',n=1,expand=True); f['timestamp']=pd.to_datetime(f.created_at,utc=True,errors='coerce'); sensor=p.stem.split('-gas-')[0].split('-nir-')[0];nir='nir' in p.stem; c=[f'AS7263_{i+1}' for i in range(6)] if nir else [sensor]
        for obj,g in f.groupby('object'):
            g=g.sort_values('timestamp'); dt=g.timestamp.diff().dt.total_seconds(); sessions=((dt>300)|g.timestamp.dt.date.ne(g.timestamp.dt.date.shift())).cumsum()
            for k,s in g.groupby(sessions):
                a=s.reading.str.split(',',expand=True).apply(pd.to_numeric,errors='coerce').to_numpy(float); t=(s.timestamp-s.timestamp.iloc[0]).dt.total_seconds().to_numpy();yield Record('fruit',f'{p.stem}_{obj}_{k}',rel(p),a,t,c,'s',str(s.label.iloc[0]) if s.label.nunique()==1 else 'ambiguous',str(obj),{'date':str(s.timestamp.iloc[0].date()),'start':str(s.timestamp.iloc[0]),'end':str(s.timestamp.iloc[-1]),'sensor':sensor,'ids':s.id.tolist(),'modality':'NIR' if nir else 'gas','gap_threshold_s':300})
