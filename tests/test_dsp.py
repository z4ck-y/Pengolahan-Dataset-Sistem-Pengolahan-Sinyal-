import sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from process_all_datasets import validate,validation

def test_numerical():
    validate()
    assert all(v['status']=='PASS' for v in validation)
