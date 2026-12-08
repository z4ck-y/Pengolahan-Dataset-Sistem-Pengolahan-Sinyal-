use std::f64::consts::PI;
#[derive(Clone,Copy,Debug)] pub struct C {pub re:f64,pub im:f64}
impl C {pub fn new(re:f64,im:f64)->Self{Self{re,im}} pub fn cis(t:f64)->Self{Self::new(t.cos(),t.sin())}}
impl std::ops::Add for C {type Output=Self;fn add(self,b:Self)->Self{Self::new(self.re+b.re,self.im+b.im)}}
impl std::ops::Sub for C {type Output=Self;fn sub(self,b:Self)->Self{Self::new(self.re-b.re,self.im-b.im)}}
impl std::ops::Mul for C {type Output=Self;fn mul(self,b:Self)->Self{Self::new(self.re*b.re-self.im*b.im,self.re*b.im+self.im*b.re)}}
pub fn combine(x:&[f64],z:&[f64],a:f64,b:f64)->Vec<f64>{assert_eq!(x.len(),z.len());x.iter().zip(z).map(|(u,v)|a*u+b*v).collect()}
pub fn convolve(x:&[f64],h:&[f64])->Vec<f64>{assert!(!x.is_empty()&&!h.is_empty());let mut y=vec![0.;x.len()+h.len()-1];for (k,v) in h.iter().enumerate(){for(i,u)in x.iter().enumerate(){y[k+i]+=u*v;}}y}
pub fn dft(x:&[C],inverse:bool)->Vec<C>{let n=x.len();assert!(n>0);let sign=if inverse{1.}else{-1.};(0..n).map(|k|{let y=x.iter().enumerate().fold(C::new(0.,0.),|a,(i,v)|a+*v*C::cis(sign*2.*PI*((i*k)%n)as f64/n as f64));if inverse{C::new(y.re/n as f64,y.im/n as f64)}else{y}}).collect()}
pub fn fft(x:&[C])->Vec<C>{let n=x.len();assert!(n.is_power_of_two());if n==1{return x.to_vec()}let a=fft(&x.iter().step_by(2).copied().collect::<Vec<_>>());let b=fft(&x.iter().skip(1).step_by(2).copied().collect::<Vec<_>>());let mut y=vec![C::new(0.,0.);n];for k in 0..n/2{let t=C::cis(-2.*PI*k as f64/n as f64)*b[k];y[k]=a[k]+t;y[k+n/2]=a[k]-t;}y}
pub fn goertzel(x:&[f64],k:usize)->C{let w=2.*PI*k as f64/x.len()as f64;let(mut s0,mut s1)=(0.,0.);for v in x{let s=*v+2.*w.cos()*s0-s1;s1=s0;s0=s;}(C::new(s0,0.)-C::cis(-w)*C::new(s1,0.))*C::cis(-w*(x.len()-1)as f64)}
pub fn lfilter(b:&[f64],a:&[f64],x:&[f64])->Vec<f64>{assert!(!a.is_empty()&&a[0]!=0.);let mut y=vec![0.;x.len()];for n in 0..x.len(){let mut v=0.;for k in 0..b.len().min(n+1){v+=b[k]*x[n-k];}for k in 1..a.len().min(n+1){v-=a[k]*y[n-k];}y[n]=v/a[0];}y}
#[cfg(test)]mod tests{use super::*;#[test]fn convolution(){assert_eq!(convolve(&[1.,2.,3.],&[1.,-1.,2.]),vec![1.,1.,3.,1.,6.]);}#[test]fn spectrum(){let x:Vec<_>=(0..64).map(|i|C::new((2.*PI*5.*i as f64/64.).cos(),0.)).collect();let a=dft(&x,false);let b=fft(&x);for(u,v)in a.iter().zip(b){assert!((u.re-v.re).abs()<1e-9&&(u.im-v.im).abs()<1e-9);}}}
