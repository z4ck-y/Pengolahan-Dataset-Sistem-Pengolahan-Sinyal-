from pathlib import Path
import sys,pandas as pd
r=Path(__file__).resolve().parent;sys.path.insert(0,str(r/'src/python'));from models import run_models
names={'raw','cleaned','filtered','cycles','windows'}
features={(p.parent.name,p.stem):pd.read_csv(p).to_dict('records') for p in (r/'data/features').glob('*/*.csv') if p.stem in names}
run_models(r,features)
