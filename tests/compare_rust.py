import csv,sys,shutil,subprocess,time
from pathlib import Path
import numpy as np
root=Path(__file__).resolve().parents[1];sys.path.insert(0,str(root/'src/python'));import dsp
out=root/'results/benchmark';out.mkdir(parents=True,exist_ok=True);rows=[]
if not shutil.which('cargo'):
    rows=[dict(operation='all',status='NOT RUN',reason='cargo/rustc not available in runtime')]
else:
    crate=root/'src/rust';subprocess.run(['cargo','test','--manifest-path',str(crate/'Cargo.toml')],check=True);subprocess.run(['cargo','build','--release','--manifest-path',str(crate/'Cargo.toml')],check=True);exe=crate/'target/release'/('enose-dsp.exe' if sys.platform=='win32' else 'enose-dsp')
    for op,n in [('conv',4096),('dft',512),('fft',4096),('goertzel',4096),('filter',4096)]:
        x=np.cos(2*np.pi*5*np.arange(n)/n);fn={'conv':lambda:dsp.convolve(x,np.ones(5)/5),'dft':lambda:dsp.dft(x),'fft':lambda:dsp.fft_radix2(x),'goertzel':lambda:np.array([dsp.goertzel(x,5)]),'filter':lambda:dsp.lfilter([.2,.2],[1,-.6],x)}[op];ts=[];rs=[]
        for _ in range(3):
            t=time.perf_counter();y=fn();ts.append(time.perf_counter()-t);r=subprocess.run([str(exe),op,str(n)],capture_output=True,text=True,check=True);rs.append(float(r.stderr.strip()));a=np.array([complex(*map(float,l.split(','))) for l in r.stdout.splitlines()]);
        e=float(np.max(abs(y-a)));rel=e/max(float(np.max(abs(y))),1e-15);rows.append(dict(operation=op,N=n,python_s=np.median(ts),rust_s=np.median(rs),speedup=np.median(ts)/np.median(rs),absolute_error=e,relative_error=rel,status='PASS' if np.allclose(y,a,rtol=1e-9,atol=1e-8) else 'FAIL'))
with (out/'python_rust.csv').open('w',newline='') as f:w=csv.DictWriter(f,fieldnames=sorted(set().union(*(r.keys() for r in rows))));w.writeheader();w.writerows(rows)
print(rows)
