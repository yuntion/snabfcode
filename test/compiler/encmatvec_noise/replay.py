"""Independent exact replay for B's post-extraction test transport; not a planner.

Inputs are physical parameters and instructions, never bounds from the C++ ledger.
The comparison file is consulted only AFTER every edge has been rebuilt.
"""
import argparse
from fractions import Fraction as F
import math
from pathlib import Path

MODEL='lattigo-v6.2.0-standard-fresh-pk-periodic-v1'
FIELDS='index degree level modulus scale ideal error coeff raw_coeff inverse_coeff fresh_pk encoding switch_error rounding left right cross drift'.split()


def require(ok,msg):
    if not ok: raise ValueError(msg)


def read(text):
    it=iter(text.split()); num=lambda:int(next(it)); word=lambda:next(it)
    try:
        n,m,k,s,d=(num() for _ in range(5));bw,bx,tol,failure=(float(word()) for _ in range(4))
        dom,wd,xd,wf,xf,model=(word() for _ in range(6));schedule,sink=num(),num()
        def vec():
            count=num();require(0<=count<=500,'bad vector size');return tuple(num() for _ in range(count))
        q,p,diags=vec(),vec(),vec();count=num();require(1<=count<=500,'bad node count')
        edges=[(word(),num(),num(),num(),word(),vec()) for _ in range(count)]
    except (TypeError,StopIteration,RuntimeError) as err:raise ValueError('incomplete request') from err
    require(next(it,None) is None,'trailing request');return locals()


def nearest128(x):
    e=x.numerator.bit_length()-x.denominator.bit_length();e-=F(2)**e>x
    grid=F(2)**(e-127)
    return round(x/grid)*grid  # Fraction implements ties to even


def is_prime(n):
    if n<3 or n%2==0:return False
    odd=n-1
    while odd%2==0:odd//=2
    for w in (2,325,9375,28178,450775,9780504,1795265022):
        if w%n==0:continue
        t=pow(w,odd,n)
        if t in (1,n-1):continue
        for _ in range(((n-1)//odd).bit_length()-2):
            t=t*t%n
            if t==n-1:break
        else:return False
    return True


def replay(text):
    a=read(text);n,m,k,s,d=(a[z] for z in ('n','m','k','s','d'));q,p,diags=(a[z] for z in ('q','p','diags'))
    require(a['model']==MODEL and len({a['dom'],a['wd'],a['xd']})==1 and a['wf']==a['xf']=='fresh-pk','wrong model/inputs')
    require(1<=m<=64 and 1<=k<=64 and s==1<<(max(m,k)-1).bit_length() and 1024<=n<=65536 and not n&(n-1) and n//2%s==0,'unsupported shape')
    require(all(math.isfinite(a[z]) for z in ('bw','bx','tol','failure')) and min(a['bw'],a['bx'])>=0 and min(a['tol'],a['failure'])>0,'bad domain')
    require(len(q)==2 and len(p)==1 and len(set(q+p))==3 and 1<=d<=53 and a['schedule'] in (0,1),'unsupported basis/schedule')
    require(all(z<2**61 and z%(2*n)==1 and is_prime(z) for z in q+p),'bad prime')
    expect=tuple(sorted({(j-i)%s for i in range(m) for j in range(k)}));require(diags==expect,'wrong diagonal offsets')
    delta=2**d;q0,q1=q;P,=p;scale=nearest128(F(delta**2,q1));lazy=a['schedule']==0
    required=[]
    def edge(op,deg,l,sc,parents=(),shift=-1):
        required.append((op,shift,deg,l,str(sc),parents));return len(required)-1
    x=edge('x',1,1,delta);ws=[edge('w',1,1,delta,shift=h) for h in diags]; acc=None
    def reduced(v): return edge('rescale',1,0,scale,(edge('relin',1,1,delta**2,(v,)),))
    for h,v in zip(diags,ws):
        rhs=edge('rotate',1,1,delta,(x,),h) if h else x
        term=edge('mul',2,1,delta**2,(v,rhs));term=term if lazy else reduced(term)
        acc=term if acc is None else edge('add',2 if lazy else 1,int(lazy),delta**2 if lazy else scale,(acc,term))
    sink=reduced(acc) if lazy else acc
    require(a['edges']==required and sink==a['sink'],'not the same physical SSA')
    h=P//2+(P//2**50+1 if P>=2**50 else 0); pk=(19*(2*n+1)+(n+1)*h)//P;sw=(19*n*sum(q)+(n+1)*h)//P
    cap=F(46341,65536)*n; logn=n.bit_length()-1;require(q1+(3+2*logn)*q0<2**64,'unsafe rescale words')
    # Independent representation: for each physical row of the periodic tile,
    # track how many original (i,j) pairs can possibly contribute, not a scalar
    # gain inferred from the last edge or from the reported coefficient support.
    states=[]; rows=[]
    for i,(op,off,degree,level,sc,parents) in enumerate(a['edges']):
        sc=F(sc);Q=math.prod(q[:level+1]);pkerr=enc=ks=rnd=left=right=cross=drift=F(0)
        if op in ('w','x'):
            w=op=='w';bound=F(a['bw' if w else 'bx']);tile=[bound if (u<m and (u+off)%s<k if w else u<k) else F(0) for u in range(s)]
            ferr=(s.bit_length()-1)*max(bound,F(1,2**300))/2**44 if bound else F(0)
            t=delta*(bound+ferr);require(t<2**60,'unmodelled fixed point');quant=1+(1+t)/2**51 if bound else 0
            plain=int(t+quant);require(all(max(v,plain)+2*v*logn<2**64 for v in q),'unsafe encoder words')
            enc=2*s*(delta*ferr+quant);pkerr=cap*pk;raw=plain+pk;err=enc+pkerr
        else:
            tile,err,coef,sa=states[parents[0]]
            if op in ('rotate','relin'):
                if op=='rotate':tile=tile[off:]+tile[:off]
                ks=cap*sw;raw=coef+sw;err+=ks
            elif op in ('mul','add'):
                other,errb,cb,sb=states[parents[1]]
                if op=='mul':
                    left=max(tile)*sa*errb;right=max(other)*sb*err;cross=err*errb
                    tile=[x*y for x,y in zip(tile,other)];err=left+right+cross;raw=n*coef*cb
                else:tile=[x+y for x,y in zip(tile,other)];err+=errb;raw=coef+cb
            else:
                hq=q1//2;rnd=F(hq,q1)*(cap+F(n*n,2));drift=abs(sa/q1-sc)*max(tile);err=err/q1+rnd+drift;raw=F(coef+(n+1)*hq,q1)
        inv=sc*sum(tile)/s+err;bound=min(raw,inv);c=int(bound)
        row=list(map(str,(i,degree,level,Q,sc,max(tile),err,c,raw,inv,pkerr,enc,ks,rnd,left,right,cross,drift)));rows.append(row)
        if not (2*bound<Q and c<Q//2):return rows,'budget',''
        states.append((tile,err,c,sc))
    normalized=states[-1][1]/scale
    return rows,'accept' if normalized<=F(a['tol']) else 'budget',str(normalized)


def compare(text,report):
    rows,status,norm=replay(text)
    observed=[line.split('\t') for line in report.splitlines()];require(observed and observed[-1][:3]==['RESULT',status,norm],'outcome differs')
    require(observed[:-1]==rows,'exact per-edge receipt differs');return rows,status,norm


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('request',type=Path);p.add_argument('native_ledger',type=Path);args=p.parse_args()
    rows,status,norm=compare(args.request.read_text(),args.native_ledger.read_text());print(status,len(rows),norm)
