import os
os.environ.setdefault('OPENBLAS_NUM_THREADS','1');os.environ.setdefault('OMP_NUM_THREADS','1')
import sys, pathlib, json, hashlib, time, warnings, collections, argparse, shutil
from pathlib import Path
import numpy as np,pandas as pd
from scipy import signal,ndimage,stats
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from sklearn.decomposition import PCA
from sklearn.preprocessing import StandardScaler
from sklearn.impute import SimpleImputer
from sklearn.pipeline import make_pipeline
from sklearn.neighbors import KNeighborsClassifier
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis
from sklearn.linear_model import Ridge
from sklearn.model_selection import LeaveOneGroupOut,StratifiedKFold,GroupKFold,cross_val_predict
from sklearn.metrics import accuracy_score,precision_recall_fscore_support,confusion_matrix,mean_absolute_error,mean_squared_error,r2_score,silhouette_score
ROOT=Path(__file__).resolve().parent;sys.path.insert(0,str(ROOT/'src/python'))
from loaders import load
import dsp
warnings.filterwarnings('ignore',category=RuntimeWarning)
D=ROOT/'data';R=ROOT/'results';F=ROOT/'figures';P=ROOT/'reports';
for p in (R,F,P):p.mkdir(exist_ok=True)
manifest=[];audit=[];features=collections.defaultdict(list);inventory=[];comparison=[];stats_rows=[]; classes=[];special=[];errors=[];plots=set(); validation=[]
def jwrite(p,obj):
    p.parent.mkdir(parents=True,exist_ok=True);p.write_text(json.dumps(obj,indent=2,default=str,ensure_ascii=False),encoding='utf-8')
def csv(p,rows):p.parent.mkdir(parents=True,exist_ok=True);pd.DataFrame(rows).to_csv(p,index=False)
def save(rec,stage,arrays,method,params=None):
    p=D/stage/rec.dataset/(rec.id+'.npz');p.parent.mkdir(parents=True,exist_ok=True)
    if not (os.getenv('REUSE_OUTPUTS')=='1' and p.exists()):np.savez_compressed(p,**{k:(v.astype(np.float32) if isinstance(v,np.ndarray) and v.dtype==np.float64 and k not in ['axis','frequency','stft_time','stft_frequency'] else v) for k,v in arrays.items()})
    manifest.append(dict(dataset=rec.dataset,record=rec.id,source=rec.source,stage=stage,method=method,parameters=json.dumps(params or {},default=str),output=str(p.relative_to(ROOT)),samples=len(rec.x),axis_unit=rec.axis_unit,validation='computed; see tests for algorithm validation',version='1.0'))
def measures(x):
    return dict(mean=np.nanmean(x,axis=0),median=np.nanmedian(x,axis=0),variance=np.nanvar(x,axis=0),std=np.nanstd(x,axis=0),rms=np.sqrt(np.nanmean(x*x,axis=0)),energy=np.nansum(x*x,axis=0),minimum=np.nanmin(x,axis=0),maximum=np.nanmax(x,axis=0))
def plot(p,fn):
    p.parent.mkdir(parents=True,exist_ok=True);fig,ax=plt.subplots(figsize=(8,4));fn(ax);fig.tight_layout();fig.savefig(p,dpi=120);plt.close(fig)
def test(name,actual,expected,tol=1e-9):
    a=np.asarray(actual);b=np.asarray(expected);e=float(np.max(abs(a-b)));validation.append(dict(test=name,expected=str(b.tolist())[:200],actual=str(a.tolist())[:200],max_abs_error=e,max_relative_error=e/max(float(np.max(abs(b))),1e-15),tolerance=tol,status='PASS' if e<=tol else 'FAIL'))
def validate():
    x=np.array([1.,2,3]);h=np.array([1.,-1,2]);test('direct',dsp.direct(x,h),[1,1,3,1,6]);test('shift_add',dsp.convolve(x,h),[1,1,3,1,6]);test('fft_convolution',dsp.fftconv(x,h),[1,1,3,1,6]);test('same',dsp.convolve(x,h,'same'),np.convolve(x,h,'same'));test('valid',dsp.convolve(x,h,'valid'),np.convolve(x,h,'valid'));y=np.cos(2*np.pi*5*np.arange(64)/64);test('DFT',dsp.dft(y),np.fft.fft(y));test('IDFT',dsp.dft(dsp.dft(y),True),y);test('radix2',dsp.fft_radix2(y),np.fft.fft(y));test('Goertzel',dsp.goertzel(y,5),np.fft.fft(y)[5]);test('Parseval',sum(y*y),sum(abs(np.fft.fft(y))**2)/len(y));test('SG',dsp.sg_kernel(9,2),signal.savgol_coeffs(9,2));test('SG derivative',dsp.sg_kernel(9,2,1),signal.savgol_coeffs(9,2,deriv=1));b,a=signal.butter(4,.2);test('difference equation',dsp.lfilter(b,a,y),signal.lfilter(b,a,y));
    for k,c in [('lowpass',.1),('highpass',.1),('bandpass',[.1,.2]),('bandstop',[.1,.2])]:test('FIR '+k,dsp.fir(40,c,k),signal.firwin(41,np.array(c)*2,pass_zero=k))
    csv(R/'validation'/'python_tests.csv',validation)
    if any(v['status']=='FAIL' for v in validation):raise RuntimeError('DSP test failed')

def extract(a,axis,unit,period,ordered=True):
    out={};n,c=a.shape; m=measures(a)
    for j in range(c):
        x=a[:,j];ok=np.isfinite(x);v=x[ok];t=axis[ok];prefix=f'c{j:02}_';
        for key,val in m.items():out[prefix+key]=val[j]
        if len(v):out[prefix+'peak']=np.max(abs(v-v[0]));out[prefix+'tail']=np.mean(v[-max(1,len(v)//10):]);
        if ordered and len(v)>1 and np.all(np.diff(t)>0):out[prefix+'auc']=__import__("scipy").integrate.trapezoid(v,t);out[prefix+'max_slope']=np.max(abs(np.diff(v)/np.diff(t)))
        if period is not None and len(v)==n and n>=8:
            z=np.fft.rfft(x-x.mean());p=abs(z)**2;p[0]=0;total=p.sum();freq=np.fft.rfftfreq(n,period);out[prefix+'spectral_energy']=np.sum(abs(np.fft.fft(x-x.mean()))**2)/n;out[prefix+'centroid']=np.dot(freq,p)/total if total else 0;prob=p/total if total else p;out[prefix+'entropy']=-np.sum(prob[prob>0]*np.log(prob[prob>0]));out[prefix+'dominant']=freq[np.argmax(p)] if total else np.nan
            for k in range(1,min(9,len(z))):out[prefix+f'dft{k}']=abs(z[k])/n
    return out

def process(rec):
    x=rec.x.copy();n,c=x.shape;ds=rec.dataset;axis=rec.axis;meta=rec.meta; dd=np.diff(axis); regular=bool(len(dd) and np.isfinite(dd).all() and np.all(dd>0) and np.allclose(dd,dd[0],rtol=1e-5,atol=1e-9));period=float(dd[0]) if regular and ds!='fruit' else None
    # Calibration repeated timestamps can reflect storage rounding, so do not treat as uniform if irregular.
    invalid=~np.isfinite(x);low_candidate=(x<=-1000) if ds=='calibration' else np.zeros_like(invalid);saturation=(x==-5000) if ds=='calibration' else np.zeros_like(invalid);clean=x.copy();clean[invalid|saturation]=np.nan
    # Only isolated explicitly invalid calibration samples are interpolated; long runs remain masked.
    repaired=0
    if ds=='calibration':
        for j in range(c):
            v=clean[:,j];bad=~np.isfinite(v); starts=np.flatnonzero(bad & ~np.r_[False,bad[:-1]]);ends=np.flatnonzero(bad & ~np.r_[bad[1:],False]);
            for a,b in zip(starts,ends):
                if b-a+1<=2 and a>0 and b<n-1 and np.isfinite(v[a-1]) and np.isfinite(v[b+1]) and np.isfinite(axis[a-1:b+2]).all() and np.all(np.diff(axis[a-1:b+2])>0):v[a:b+1]=np.interp(axis[a:b+1],[axis[a-1],axis[b+1]],[v[a-1],v[b+1]]);repaired+=b-a+1
    # No automatic deletion of duplicated amplitudes or potential physical transitions.
    med=ndimage.median_filter(np.nan_to_num(clean,nan=0),size=(min(5,n if n%2 else max(1,n-1)),1),mode='nearest');dev=abs(clean-med);mad=ndimage.median_filter(np.nan_to_num(dev),size=(min(5,n if n%2 else max(1,n-1)),1),mode='nearest');spike=(dev>6*1.4826*mad)&(mad>0)&np.isfinite(clean)
    valid_channel=np.isfinite(clean).all(axis=0); repeats=int(np.sum((x[1:]==x[:-1])&np.isfinite(x[1:]))); audit.append(dict(dataset=ds,record=rec.id,source=rec.source,rows=n,channels=c,missing=int(np.isnan(x).sum()),infinity=int(np.isinf(x).sum()),saturation_candidates=int(saturation.sum()),low_value_candidates=int(low_candidate.sum()),interpolated=repaired,remaining_invalid=int((~np.isfinite(clean)).sum()),repeated_adjacent_values=repeats,duplicate_value_rows=int(pd.DataFrame(x).duplicated().sum()),spike_candidates=int(spike.sum()),regular_axis=regular,axis_unit=rec.axis_unit,median_step=float(np.nanmedian(dd)) if len(dd) else None,nonpositive_steps=int(np.sum(dd<=0)),label=rec.label,group=rec.group))
    inventory.append(dict(dataset=ds,record=rec.id,source=rec.source,channels=json.dumps(rec.channels),rows=n,axis_unit=rec.axis_unit,step=period,fs_hz=(1/period if period and rec.axis_unit=='s' else (1/(60*period) if period and rec.axis_unit=='min' else None)),label=rec.label,group=rec.group,metadata=json.dumps({k:v for k,v in meta.items() if k not in ['TVC','quality','ids']},default=str)))
    save(rec,'cleaned',dict(axis=axis,x=clean,invalid_mask=invalid|saturation,low_value_candidate=low_candidate,spike_candidate=spike,channels=np.array(rec.channels),**({'quality':np.array(meta['quality']),'TVC':np.array(meta['TVC'])} if ds=='beef' else {})),'mask nonfinite and calibration sentinel -5000; <= -1000 flagged only; interpolate <=2 isolated missing with valid time')
    # Anchor only; not verified clean-air baseline. For fruit and beef preserve levels.
    base=np.nanmedian(clean[:max(1,min(10,n//10))],axis=0);pre=clean-base if ds in ['nh3h2','polymer','calibration','explosives'] else clean.copy();scale=np.nanstd(clean,axis=0);z=(clean-np.nanmean(clean,axis=0))/np.where(scale>0,scale,1);rel=np.divide(clean-base,base,out=np.full_like(clean,np.nan),where=np.abs(base)>1e-12);save(rec,'preprocessed',dict(axis=axis,x=pre,anchor=base,zscore=z,relative=rel),'numerical initial anchor; zscore/relative exploratory only',{'anchor_count':max(1,min(10,n//10)),'primary': 'anchor subtraction' if ds in ['nh3h2','polymer','calibration','explosives'] else 'preserve levels'})
    # Combined dimensionless standardized channels, only synchronous channels; exclude environmental channels by selecting first gas pair.
    if c>=2 and ds!='fruit':
        i,j=(7,8) if ds=='nh3h2' else ((1,2) if ds=='explosives' else (0,1)); a,b=z[:,i],z[:,j];combo=np.column_stack([a+b,a-b,a*b,.7*a+.3*b,(a+b)/2,np.r_[np.nan,np.diff(a)],a*np.hanning(n),a*(np.arange(n)<n//2),np.r_[np.nan,a[:-1]]]);save(rec,'combined',dict(axis=axis,x=combo,names=np.array(['sum','difference','product','weighted','pair_average','index_difference','Hann','first_half_gate','delay_one'])),'dimensionless descriptive pair; no chemical equivalence assumed',{'channels':[rec.channels[i],rec.channels[j]],'weights':[.7,.3]})
    # Do not filter across invalid channels or irregular time. Index-only NH3 and voltage staircase permitted.
    allow=period is not None and n>=9;filt=clean.copy();alt=clean.copy();M=15 if ds=='beef' else (9 if ds in ['polymer','nh3h2','calibration'] else 5);M=min(M,n if n%2 else n-1);kernel=np.ones(M)/M if M>0 else np.ones(1);sg=dsp.sg_kernel(M,min(2,M-1)) if M>0 else np.ones(1)
    if allow and valid_channel.any():
        v=clean[:,valid_channel];ma=ndimage.convolve1d(v,kernel,axis=0,mode='reflect');savg=signal.savgol_filter(v,M,min(2,M-1),axis=0,mode='interp');filt[:,valid_channel]=savg;alt[:,valid_channel]=ma
        if ds=='beef':filt[:,valid_channel]=ma;alt[:,valid_channel]=savg
        if ds=='calibration':filt[:,valid_channel]=ndimage.median_filter(v,size=(5,1),mode='nearest');alt[:,valid_channel]=savg
        if ds=='explosives':filt[:,valid_channel]=savg;alt[:,valid_channel]=ma
        if ds=='polymer':filt[:,valid_channel]=savg
        # Full, same, valid for representative channel, all channels have reflected MA.
        idx=int(np.flatnonzero(valid_channel)[0]);u=clean[:,idx];full=dsp.convolve(u,kernel);save(rec,'convolved',dict(axis=axis,kernel=kernel,sg_kernel=sg,input=u,full=full,same=dsp.convolve(u,kernel,'same'),valid=dsp.convolve(u,kernel,'valid'),fft_full=dsp.fftconv(u,kernel),reflected_ma=ma),'shift-and-add, FFT, reflected MA, SG kernel',{'channel':rec.channels[idx],'M':M,'same_boundary':'zero','MA_boundary':'reflect'})
        # All filters are fixed pedagogic candidate parameters; not optimized or claimed noise truth.
        cut=.08 if ds!='beef' else .03;fir=dsp.fir(6,cut);sos=signal.butter(4,cut*2,output='sos');causal=signal.sosfilt(sos,v,axis=0);zero=signal.sosfiltfilt(sos,v,axis=0,padlen=min(n-1,15));fr,hr=signal.freqz(fir,worN=128);fb,hb=signal.sosfreqz(sos,worN=128);save(rec,'filtered',dict(axis=axis,x=filt,alternative=alt,valid_channel=valid_channel,fir_kernel=fir,iir_sos=sos,iir_causal=causal,iir_zero_phase=zero,response_frequency=fr/(2*np.pi),fir_magnitude=abs(hr),fir_phase=np.unwrap(np.angle(hr)),fir_group_delay=-np.gradient(np.unwrap(np.angle(hr)),fr),iir_magnitude=abs(hb),iir_phase=np.unwrap(np.angle(hb)),iir_group_delay=-np.gradient(np.unwrap(np.angle(hb)),fb)),'two candidate filters and causal/zero phase IIR comparison',{'primary':'MA' if ds=='beef' else ('median' if ds=='calibration' else 'SG'),'alternative':'SG' if ds in ['beef','calibration'] else 'MA','M':M,'cutoff_cycles_per_axis_step':cut,'order_iir':4,'order_fir':6})
        # Axis unit explicit; Hz only seconds, min => cycles/min; index => cycles/index; voltage => cycles/V.
        v=clean[:,valid_channel];center=v-v.mean(axis=0);spec=np.fft.rfft(center,axis=0);freq=np.fft.rfftfreq(n,period);energy=np.sum(abs(np.fft.fft(center,axis=0))**2,axis=0)/n;delta=np.max(abs(energy-np.sum(center**2,axis=0)));ws={};
        for w in ['boxcar','hann','hamming','blackman']:
            win=signal.get_window(w,n);amp=abs(np.fft.rfft(center*win[:,None],axis=0))/win.sum();amp[1:-1 if n%2==0 else None]*=2;ws[w+'_amplitude']=amp
        fw,pw=signal.welch(v,fs=1/period,axis=0,nperseg=min(128,n));fp,pp=signal.periodogram(v,fs=1/period,axis=0);ff,tt,st=signal.stft(v[:,0],fs=1/period,nperseg=min(128,n),noverlap=min(128,n)*7//8,boundary=None,padded=False);save(rec,'frequency',dict(frequency=freq,real=spec.real,imag=spec.imag,phase=np.angle(spec),power=abs(spec)**2/n**2,welch_frequency=fw,welch_psd=pw,periodogram_frequency=fp,periodogram=pp,stft_frequency=ff,stft_time=tt,stft_magnitude=abs(st),valid_channel=valid_channel,**ws),'DFT via FFT, windows, Welch, periodogram, STFT first valid channel',{'frequency_unit':'Hz' if rec.axis_unit=='s' else 'cycles/'+rec.axis_unit,'resolution':1/(n*period),'parseval_absolute_error':float(delta)})
    else:
        for stage in ['convolved','filtered','frequency']:manifest.append(dict(dataset=ds,record=rec.id,source=rec.source,stage=stage,method='Not Applicable for current pipeline',parameters='irregular/short axis or no fully valid channel',output='',samples=n,axis_unit=rec.axis_unit,validation='N/A',version='1.0'))
    for stage,a in [('raw',x),('cleaned',clean),('filtered',filt)]:
        m=measures(a)
        for j,ch in enumerate(rec.channels):stats_rows.append(dict(dataset=ds,record=rec.id,stage=stage,channel=ch,**{k:float(v[j]) for k,v in m.items()}))
        row=dict(record=rec.id,label=rec.label,group=rec.group,source=rec.source,**{k:meta[k] for k in ['batch','concentration','Gas_A','Gas_B','date','sensor','modality'] if k in meta});row.update(extract(a,axis,rec.axis_unit,period,ordered=ds!='fruit' or meta.get('modality')=='gas'));features[(ds,stage)].append(row)
    comparison.append(dict(dataset=ds,record=rec.id,filter_applied=bool(allow and valid_channel.any()),clean_vs_raw_RMSE=float(np.sqrt(np.nanmean((clean-x)**2))),filter_vs_clean_RMSE=float(np.sqrt(np.nanmean((filt-clean)**2))),alternative_vs_clean_RMSE=float(np.sqrt(np.nanmean((alt-clean)**2))),mean_abs_peak_change=float(np.nanmean(abs(np.nanmax(filt,axis=0)-np.nanmax(clean,axis=0))))))
    if ds not in plots and n>8:
        plots.add(ds);p=F/ds;plot(p/'raw_clean_filtered.png',lambda ax:(ax.plot(axis,x[:,0],label='raw',alpha=.7),ax.plot(axis,clean[:,0],label='cleaned'),ax.plot(axis,filt[:,0],label='primary filter'),ax.set(xlabel=rec.axis_unit,ylabel=rec.channels[0],title=rec.id),ax.legend()));plot(p/'distribution.png',lambda ax:(ax.hist(x[np.isfinite(x[:,0]),0],bins=30),ax.set(xlabel=rec.channels[0],ylabel='count')))
        if c>1:plot(p/'correlation.png',lambda ax:(ax.imshow(pd.DataFrame(clean).corr(),vmin=-1,vmax=1,cmap='coolwarm'),ax.set_title('Channel correlation')))
        if allow and valid_channel.any():plot(p/'spectrum_windows.png',lambda ax:([ax.plot(freq,ws[w+'_amplitude'][:,0],label=w) for w in ['boxcar','hann','hamming','blackman']],ax.set(xlabel='Hz' if rec.axis_unit=='s' else 'cycles/'+rec.axis_unit,ylabel='Amplitude'),ax.legend()));plot(p/'filter_response.png',lambda ax:(ax.plot(fr/(2*np.pi),20*np.log10(np.maximum(abs(hr),1e-12)),label='FIR'),ax.plot(fb/(2*np.pi),20*np.log10(np.maximum(abs(hb),1e-12)),label='IIR'),ax.set(xlabel='cycles/sample',ylabel='dB'),ax.legend()));plot(p/'convolution_modes.png',lambda ax:(ax.plot(u,label='input'),ax.plot(full,label='full'),ax.plot(dsp.convolve(u,kernel,'same'),label='same'),ax.plot(np.arange(M-1,n),dsp.convolve(u,kernel,'valid'),label='valid'),ax.legend()))
    if ds=='beef':
        # Non-overlapping 30 minute windows, retain last minute label; split by cut.
        for start in range(0,n-29,30):
            end=start+30;row=dict(record=f'{rec.id}:{start}',group=rec.id,label=str(meta['quality'][end-1]),TVC=meta['TVC'][end-1]);row.update(extract(filt[start:end],axis[start:end],rec.axis_unit,period));features[('beef','windows')].append(row)
    if ds=='polymer':
        # Full run 47 nominal cycles plus remainder; no chemical labels in workbook.
        for start in range(0,n-79,80):
            row=dict(record=f'cycle_{start//80:02}',group='single_run',label='unknown');row.update(extract(filt[start:start+80],axis[start:start+80],'s',30));features[('polymer','cycles')].append(row)
        u=clean[:,0];der=signal.savgol_filter(u,9,2,deriv=1,delta=30);threshold=4*np.median(abs(der-np.median(der)));peaks=signal.find_peaks(der,height=threshold,distance=40)[0];template=u[:80]-np.mean(u[:80]);corr=signal.correlate(u-u.mean(),template,mode='valid')/(np.linalg.norm(u-u.mean())*np.linalg.norm(template));csv(R/'polymer_onsets.csv',[dict(index=int(i),seconds=axis[i],derivative=der[i]) for i in peaks]);csv(R/'polymer_correlation.csv',[dict(index=i,correlation=a) for i,a in enumerate(corr)]);plot(F/ds/'derivative.png',lambda ax:(ax.plot(axis,der),ax.scatter(axis[peaks],der[peaks],s=12),ax.axhline(threshold,ls='--')))

def main():
    validate(); raw=D/'raw'/'Datasets';
    if not raw.exists():raise SystemExit('Extract original ZIP into data/raw (Datasets folder)')
    for p in sorted(raw.rglob('*')):
        if p.is_file():classes.append(dict(source=str(p.relative_to(raw)),bytes=p.stat().st_size,sha256=hashlib.sha256(p.read_bytes()).hexdigest()))
    csv(P/'archive_inventory.csv',classes)
    for i,rec in enumerate(load(raw),1):
        try:process(rec)
        except Exception as e:errors.append(dict(dataset=rec.dataset,record=rec.id,error=repr(e)))
        if i%100==0:print('processed',i,'errors',len(errors),flush=True)
    for (ds,stage),rows in features.items():csv(D/'features'/ds/(stage+'.csv'),rows)
    for name,rows in [('inventory',inventory),('quality_audit',audit),('descriptive_stats',stats_rows),('filter_comparison',comparison),('processing_manifest',manifest),('errors',errors)]:csv(P/(name+'.csv'),rows)
    if not errors:pd.DataFrame(columns=['dataset','record','error']).to_csv(P/'errors.csv',index=False)
    print('records',len(inventory),'errors',len(errors),flush=True)
    from models import run_models
    run_models(ROOT,features)
    import subprocess
    for script in ['tests/benchmark_python.py','tests/compare_rust.py','make_report.py']:
        subprocess.run([sys.executable,str(ROOT/script)],check=True)
    print('Done',flush=True)
if __name__=='__main__':main()
