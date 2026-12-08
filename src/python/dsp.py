import numpy as np
from scipy import signal

def convolve(x,h,mode='full'):
    x,h=np.asarray(x,float),np.asarray(h,float)
    if not len(x) or not len(h):raise ValueError('empty input')
    y=np.zeros(len(x)+len(h)-1)
    for k,v in enumerate(h):y[k:k+len(x)]+=v*x
    if mode=='same':s=(len(h)-1)//2;return y[s:s+len(x)]
    if mode=='valid':return y[len(h)-1:len(x)] if len(x)>=len(h) else np.array([])
    return y

def direct(x,h):
    return np.array([sum(x[i]*h[n-i] for i in range(max(0,n-len(h)+1),min(len(x),n+1))) for n in range(len(x)+len(h)-1)])
def dft(x,inverse=False):
    x=np.asarray(x,complex);n=len(x);k=np.arange(n);return np.exp((1 if inverse else -1)*2j*np.pi*np.outer(k,k)/n)@x/(n if inverse else 1)
def fft_radix2(x):
    x=np.asarray(x,complex);n=len(x)
    if n==1:return x.copy()
    if n<1 or n&(n-1):raise ValueError('power of two required')
    a,b=fft_radix2(x[::2]),fft_radix2(x[1::2]);t=np.exp(-2j*np.pi*np.arange(n//2)/n)*b;return np.r_[a+t,a-t]
def goertzel(x,k):
    n=len(x);w=2*np.pi*k/n;s0=s1=0.
    for v in x:s0,s1=v+2*np.cos(w)*s0-s1,s0
    return (s0-np.exp(-1j*w)*s1)*np.exp(-1j*w*(n-1))
def fftconv(x,h):
    n=len(x)+len(h)-1;return np.fft.irfft(np.fft.rfft(x,n)*np.fft.rfft(h,n),n)
def sg_kernel(m,p,d=0,delta=1):
    import math
    a=np.vander(np.arange(-(m//2),m//2+1,dtype=float),p+1,increasing=True);return (math.factorial(d)*np.linalg.pinv(a)[d]/delta**d)[::-1]
def fir(order,cut,kind='lowpass'):
    # cut in cycles/sample; even order, odd number of taps
    n=np.arange(order+1)-order/2; lp=lambda f:2*f*np.sinc(2*f*n); impulse=(n==0).astype(float)
    if kind=='lowpass':h=lp(cut);ref=0
    elif kind=='highpass':h=impulse-lp(cut);ref=.5
    elif kind=='bandpass':h=lp(cut[1])-lp(cut[0]);ref=np.mean(cut)
    else:h=impulse-(lp(cut[1])-lp(cut[0]));ref=0
    h*=np.hamming(order+1);return h/abs(np.sum(h*np.exp(-2j*np.pi*ref*n)))
def lfilter(b,a,x):
    b=np.asarray(b)/a[0];a=np.asarray(a)/a[0];y=np.zeros(len(x))
    for n in range(len(x)):
        y[n]=sum(b[k]*x[n-k] for k in range(min(n+1,len(b))))-sum(a[k]*y[n-k] for k in range(1,min(n+1,len(a))))
    return y
