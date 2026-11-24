"""Offline portable replay. No compiler, generator, Linux 'want', plan evaluator or HE library."""
import argparse
import hashlib
import json
import math
import platform
import struct
import sys
import zipfile
from decimal import Decimal, localcontext
from fractions import Fraction as F
from pathlib import Path


def sha(b): return hashlib.sha256(b).hexdigest()


def require(ok, message):
    if not ok: raise ValueError(message)


def reference(name,x):
    n=len(x);y=[0.0]*n
    if name=='conv-pool':
        k=(1,-2,3,4,8,-5,-1,2,1); buf={}
        for r in range(3):
            for c in range(5):
                t=5*r+c; data=F(t if t%2 else -t,64)
                # Scatter input pixels to output coordinates; bounds exclude poison padding.
                for v in range(3):
                    for u in range(5):
                        dr,dc=v-r,u-c
                        if abs(dr)<=1 and abs(dc)<=1:data+=F(x[5*v+u])*k[(dr+1)*3+dc+1]/32
                buf[r,c]=(data-F(1,32))*F(3,2)-F(1,64)
        for r in range(3):
            for c in range(5):
                group=[val for (v,u),val in buf.items() if v==r and abs(u-c)<=1]
                y[5*r+c]=float(sum(group)/len(group))
    elif name in ('separable','depthwise'):
        x=list(map(F,x)); b=[[F(0) for j in range(9)] for channel in range(2)]
        for r in range(3):
            for j in range(3):
                for ic in range(2):
                    for c in range(5):
                        delta=c-2*j
                        if -1<=delta<=1:b[ic][3*r+j]+=x[15*ic+5*r+c]*((1,2,-1),(-2,1,2))[ic][delta+1]/8
        for oc in range(2):
            for r in range(3):
                v=[sum(b[i][3*r+j]*((4,-2),(1,3))[oc][i]/8 for i in range(2)) for j in range(3)]
                if name=='depthwise':y[(7,1,19,5,27,9)[oc*3+r]]=float(sum(v))
                else:y[oc*9+3*r:oc*9+3*r+3]=map(float,v)
    elif name=='rectangle':
        for c,s in enumerate((1,4,6,15,17,20,30)):
            for r,d in enumerate((2,7,9,25,31)):y[d]+=x[s]*((c+3*r)%7-3)/16
    elif name.startswith('dense'):
        for r in range(n): y[r]=sum((-v if (r&c).bit_count()&1 else v) for c,v in enumerate(x))/n
    elif name.startswith('strided'):
        # Output physical position q uses physical q-6 and q+3, independent of layout enumeration.
        y=[x[(q-6)%n]*.5-x[(q+3)%n]*.25 for q in range(n)]
    elif name in ('fft-forward','fft-inverse'):
        with localcontext() as ctx:
            ctx.prec=70;h=Decimal(1)/Decimal(2).sqrt();sign=1 if name=='fft-inverse' else -1
            for k,(c,s) in enumerate(((1,0),(h,h),(0,1),(-h,h))):
                a,b,u,v=map(Decimal.from_float,(x[2*k],x[2*k+1],x[2*k+8],x[2*k+9])); re=c*u-sign*s*v;im=c*v+sign*s*u
                y[2*k:2*k+2]=[float(a+re),float(b+im)];y[2*k+8:2*k+10]=[float(a-re),float(b-im)]
    elif name in ('dot','qkt','av'):
        if name=='dot':y[27]=float(sum(F(x[i])*F(x[i+8])/16 for i in range(8)))
        else:
            a=[[F(x[0]),F(x[1])],[F(x[2]),F(x[3])]];b=[[F(x[8]),F(x[9])],[F(x[10]),F(x[11])]]
            if name=='qkt':b=list(zip(*b))
            for d,(row,col) in zip((2,7,18,29),((r,c) for r in a for c in zip(*b))):y[d]=float(sum(u*v for u,v in zip(row,col))/16)
    else:raise ValueError('unknown fixture '+name)
    return y


def replay(package):
    result={}
    with zipfile.ZipFile(package) as z:
        names=z.namelist();require(len(names)==len(set(names)),'duplicate archive path')
        index=json.loads(z.read('index.json'))
        for case,m in index['cases'].items():
            raw=z.read(case+'/slots.jsonl');require(sha(raw)==m['raw_sha256'] and sha(z.read(case+'/source.mlir'))==m['source'],'source/raw digest')
            lines=raw.splitlines();require(len(lines)==64,'trial count');inputs=hashlib.sha256();worst=0.;bad=0;at=None
            for t,line in enumerate(lines):
                a=json.loads(line);n=m['slots'];x=a['x'];re=a['decoded'];im=a['imag']
                require(a['schema']=='snabf.n1-complex-slots.v1' and a['trial']==t and a['source_sha256']==m['source'] and a['emit_sha256']==m['seal'] and
                        a['slots']==n==len(x)==len(re)==len(im) and a['ring']==m['ring'] and a['level']==m['level'] and a['scale']==m['scale'],'observation binding')
                require(all(abs(v)<=1 and math.isfinite(v) for v in x),'input domain');inputs.update(struct.pack('>'+str(n)+'d',*x))
                for i,target in enumerate(reference(case,x)):
                    e=math.hypot(re[i]-target,im[i]);require(math.isfinite(e),'nonfinite complex error');bad+=int(e>=2**-12)
                    if e>worst:worst=e;at=[t,i]
            require(inputs.hexdigest()==m['inputs_sha256'] and bad==0,'input identity or strict threshold')
            result[case]=dict(trials=64,slots=64*m['slots'],exceeded=bad,max_error=worst,worst_trial_slot=at,seal=m['seal'],raw_sha256=m['raw_sha256'])
    return dict(schema='snabf.wave2.c.independent-replay.v1',platform=platform.system(),python=sys.version.split()[0],
                archive_sha256=sha(package.read_bytes()),threshold='strict complex error < 2^-12',cases=result,
                total_slots=sum(c['slots'] for c in result.values()),total_trials=64*len(result))


if __name__=='__main__':
    ap=argparse.ArgumentParser();ap.add_argument('archive',type=Path);ap.add_argument('receipt',type=Path);args=ap.parse_args()
    result=replay(args.archive)
    with args.receipt.open('x',encoding='utf-8') as f:json.dump(result,f,sort_keys=True,indent=2,allow_nan=False);f.write('\n')
    print(result['platform'],len(result['cases']),result['total_slots'],result['archive_sha256'])
