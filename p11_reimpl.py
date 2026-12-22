"""Re-implementation of the RSRPI evaluation (Sects. 4.1-4.3) with two conflict-inclusive EB baselines.
EB+C partial: full-covariate SPF + speeding share, conflict rate, TTC5
EB+C : full-covariate SPF + speeding share and all four conflict indicators (CR, SCR, TTC5, PET15)
Usage: python3 p11_reimpl.py"""
import sys, numpy as np
from math import erf
from scipy.stats import norm, rankdata
from scipy.special import ndtr
n=200; REPS=1000; SEED=2026
z=lambda x:(x-x.mean())/x.std()
mm=lambda x,s=1:((x-x.min()) if s>0 else (x.max()-x))/max(x.max()-x.min(),1e-12)
def gen(g,rs,T,rng):
    E=8000*np.exp(.5*rng.standard_normal(n)); ped=120*np.exp(.8*rng.standard_normal(n)); L=rng.uniform(8,25,n); v=rng.normal(52,7,n); I=rng.uniform(20,90,n)
    zS=(v-52)/7; zV=((np.log(ped/120)/.8)+(L-16.5)/(17/np.sqrt(12)))/np.sqrt(2); zI=(I-55)/(70/np.sqrt(12))
    h=1.; su=.4; inter=.2; lat=0.; c=np.array([.35,.30,.25])
    if g=='G1': inter=0.
    if g=='G2': c=c/2; inter=.1; su=.55
    if g=='G3': c=np.array([.12,.10,.08]); inter=0.; lat=.45
    lf=rng.standard_normal(n)
    mu=.30*(E/8000)**.6*np.exp(c[0]*zS+c[1]*zV+c[2]*zI+inter*zS*zV+lat*lf+su*rng.standard_normal(n)-.25)
    zc=rs*z(np.log(mu))+np.sqrt(1-rs**2)*rng.standard_normal(n)
    Nc=rng.poisson(.003*E*np.exp(.5*zc-.125)); scr=np.zeros(n); t5=np.full(n,np.nan); p15=np.full(n,np.nan)
    for j in range(n):
        if Nc[j]:
            t=2.2*np.exp(-.25*zc[j]+.45*rng.standard_normal(Nc[j])); p=3.0*np.exp(-.25*zc[j]+.5*rng.standard_normal(Nc[j]))
            scr[j]=((t<1.5)|(p<1.5)).mean(); t5[j]=np.percentile(t,5); p15[j]=np.percentile(p,15)
    t5=np.where(np.isnan(t5),np.nanmax(t5),t5)+.10*rng.standard_normal(n); p15=np.where(np.isnan(p15),np.nanmax(p15),p15)+.15*rng.standard_normal(n)
    vo=v+2*rng.standard_normal(n); sh=np.clip(ndtr((v-60)/7)+.03*rng.standard_normal(n),0,1); po=np.maximum(ped*(1+.25*rng.standard_normal(n)),1.); Io=I+8*rng.standard_normal(n)
    K=rng.poisson(mu*T); F=rng.binomial(K,np.minimum(.08*np.exp(.06*(v-52)),1.)); S=K-F
    sl=3*mu*T*np.exp(.5*rng.standard_normal(n)); 
    if g=='C1': sl=sl*np.exp(-.35*zS)
    return dict(mu=mu,E=E,CR=Nc/E*1000,SCR=scr,t5=t5,p15=p15,v=vo,sh=sh,ped=po,L=L,I=Io,F=F,S=S,Lg=rng.poisson(sl),T=T)
def eb(X,N):
    X=np.column_stack([np.ones(n)]+X); b=np.zeros(X.shape[1]); b[0]=np.log(max(N.mean(),.1))
    for _ in range(60):
        m=np.exp(np.clip(X@b,-20,20)); d=np.linalg.solve(X.T@(X*m[:,None])+1e-9*np.eye(X.shape[1]),X.T@(N-m)); 
        d*=min(1,2/np.abs(d).max()); b=b+d
        if np.abs(d).max()<1e-8: break
    m=np.exp(X@b); k=max(((N-m)**2-m).sum()/(m**2).sum(),1e-6); w=1/(1+k*m); return w*m+(1-w)*N
def scores(d):
    N=(d['F']+d['S']+d['Lg']).astype(float); ep=10*d['F']+3*d['S']+d['Lg']; lE=np.log(d['E']/8000)
    zv,zp,zl,zi=z(d['v']),z(np.log(d['ped'])),z(d['L']),z(d['I']); cov=[lE,zv,zp,zl,zi,zv*zp]
    C=(mm(d['CR'])+mm(d['SCR'])+mm(d['t5'],-1)+mm(d['p15'],-1))/4; Sd=(mm(d['v'])+mm(d['sh']))/2; V=(mm(d['ped'])+mm(d['L']))/2; I=mm(d['I'])
    e0=eb([lE],N); c3=[z(d['sh']),z(d['CR']),z(d['t5'])]
    return {'Crash-only':ep,'EB exposure':e0,'EB covariate':eb(cov,N),'C only':C,'S+V+I':(Sd+V+I)/3,'RSRPI EPDO':(C+Sd+V+I+mm(ep))/5,'RSRPI-EB':(C+Sd+V+I+mm(e0))/5,
            'EB+C partial':eb(cov+c3,N),'EB+C':eb(cov+c3+[z(d['SCR']),z(d['p15'])],N)}
def scenario(g,rs,T,code):
    H={};R={}
    for r in range(REPS):
        rng=np.random.default_rng([SEED,code,r]); d=gen(g,rs,T,rng); top=set(np.argsort(-d['mu'])[:20]); rk=rankdata(d['mu'])
        for k,s in scores(d).items():
            H.setdefault(k,[]).append(len(top&set(np.argsort(-(s+1e-9*rng.standard_normal(n)))[:20]))/20); R.setdefault(k,[]).append(np.corrcoef(rankdata(s),rk)[0,1])
    return {k:np.array(v) for k,v in H.items()},{k:np.mean(v) for k,v in R.items()}
if __name__=='__main__':
    ci=lambda x:1.972*x.std(ddof=1)/np.sqrt(len(x)); code=0
    for g,rss in(('G0',(.3,.6,.8)),('C1',(.6,)),('G1',(.6,)),('G2',(.6,)),('G3',(.6,))):
        for rs in rss:
            for T in(1,3):
                H,R=scenario(g,rs,T,code); code+=1; b=H['RSRPI-EB']
                print(g,rs,T,' | '.join('%s %.3f'%(k,v.mean())+('' if k=='RSRPI-EB' else ' (D%+.3f+-%.3f)'%((b-v).mean(),ci(b-v))) for k,v in H.items())); print('     CI hit EB+C %.3f'%ci(H['EB+C']),'rho',{k:round(v,2) for k,v in R.items()},flush=True)
