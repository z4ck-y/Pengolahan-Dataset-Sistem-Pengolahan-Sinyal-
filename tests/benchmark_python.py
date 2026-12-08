from pathlib import Path
import sys,time,csv
import numpy as np
from scipy import signal
r=Path(__file__).resolve().parents[1];sys.path.insert(0,str(r/'src/python'));import dsp
rows=[];rng=np.random.default_rng(42)
for n in [512,4096]:
    x=rng.normal(size=n)
    for m in [5,51,501]:
        h=rng.normal(size=m);a=dsp.convolve(x,h);b=dsp.fftconv(x,h);ref=signal.convolve(x,h,method='direct');
        for name,f,v in [('shift_add',lambda:dsp.convolve(x,h),a),('FFT convolution',lambda:dsp.fftconv(x,h),b)]:
            ts=[]
            for _ in range(5):t=time.perf_counter();f();ts.append(time.perf_counter()-t)
            e=float(np.max(abs(v-ref)));rows.append(dict(operation=name,N=n,M=m,median_s=float(np.median(ts)),absolute_error=e,relative_error=e/max(float(np.max(abs(ref))),1e-15),status='PASS' if np.allclose(v,ref,atol=1e-9,rtol=1e-9) else 'FAIL'))
    for name,f in [('radix2',lambda:dsp.fft_radix2(x)),('numpy FFT',lambda:np.fft.fft(x))]+([('direct DFT',lambda:dsp.dft(x))] if n==512 else []):
        ts=[]
        for _ in range(3):t=time.perf_counter();v=f();ts.append(time.perf_counter()-t)
        ref=np.fft.fft(x);e=float(np.max(abs(v-ref)));rows.append(dict(operation=name,N=n,M='',median_s=float(np.median(ts)),absolute_error=e,relative_error=e/max(float(np.max(abs(ref))),1e-15),status='PASS' if np.allclose(v,ref,atol=1e-9,rtol=1e-9) else 'FAIL'))
out=r/'results/benchmark';out.mkdir(exist_ok=True,parents=True)
with (out/'python_benchmark.csv').open('w',newline='') as f:w=csv.DictWriter(f,fieldnames=rows[0]);w.writeheader();w.writerows(rows)
print(len(rows),'benchmark rows')
