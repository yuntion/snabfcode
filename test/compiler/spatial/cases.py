"""Generate structured sources for distinct MB1 layouts and one-port bilinear branches."""
import json
import math
from pathlib import Path
import random
import shutil
import subprocess
import sys
import os

HERE=Path(__file__).resolve().parent
ROOT=HERE.parents[2]


def spec(case):
    n=int(''.join(c for c in case if c.isdigit())) if case.startswith(('dense','strided')) else 32
    vec=f'tensor<{n}xf64>'; steps=[]
    def arr(a): return 'array<i64: '+', '.join(map(str,a))+'>'
    def op(result,kind,x,attrs):
        steps.append(f'    %{result} = "snabf.{kind}"(%{x}, %z) {{'+', '.join(f'{k} = {v}' for k,v in attrs.items())+f'}} : ({vec}, {vec}) -> {vec}')
    def rect(result,x,ins,outs,m):
        mat=json.dumps([[float(c) for c in row] for row in m],separators=(',',':'))
        op(result,'rect_matvec',x,dict(in_slots=arr(ins),out_slots=arr(outs),weights=f'dense<{mat}> : tensor<{len(outs)}x{len(ins)}xf64>'))
    if case in ('depthwise','separable'):
        mid=[3*i%32 for i in range(18)]
        op('d','conv2d','x',dict(shape=arr([2,3,5]),stride=arr([1,2]),padding=arr([0,1,0,1]),in_slots=arr(range(30)),out_slots=arr(mid),groups='2 : i64',kernel='dense<[[[[0.125,0.25,-0.125]]],[[[-0.25,0.125,0.25]]]]> : tensor<2x1x1x3xf64>'))
        op('p' if case=='depthwise' else 'y','conv2d','d',dict(shape=arr([2,3,3]),stride=arr([1,1]),padding=arr([0,0,0,0]),in_slots=arr(mid),out_slots=arr(range(18)),groups='1 : i64',kernel='dense<[[[[0.5]],[[-0.25]]],[[[0.125]],[[0.375]]]]> : tensor<2x2x1x1xf64>'))
        if case=='depthwise':
            op('y','reduce_sum','p',dict(shape=arr([2,3,3]),window=arr([1,3]),stride=arr([1,3]),padding=arr([0,0,0,0]),in_slots=arr(range(18)),out_slots=arr([7,1,19,5,27,9])))
    elif case in ('dot','qkt','av'):
        maps=([i for i in range(8)],[i for i in range(8)]) if case=='dot' else (
              [2*i+k for i in range(2) for j in range(2) for k in range(2)],
              [(2*j+k if case=='qkt' else 2*k+j) for i in range(2) for j in range(2) for k in range(2)])
        for label,base,ids in [('left',0,maps[0]),('right',8,maps[1])]:
            size=max(ids)+1
            rect(label,'x',range(base,base+size),range(8),[[0.25 if c==i else 0 for c in range(size)] for i in ids])
        steps.append(f'    %v = "snabf.bilinear"(%left, %right) : ({vec}, {vec}) -> {vec}')
        width=8 if case=='dot' else 2; dest=[27] if case=='dot' else [2,7,18,29]
        op('y','reduce_sum','v',dict(shape=arr([1,8//width,width]),window=arr([1,width]),stride=arr([1,width]),padding=arr([0,0,0,0]),in_slots=arr(range(8)),out_slots=arr(dest)))
    elif case=='rectangle':
        rect('y','x',[1,4,6,15,17,20,30],[2,7,9,25,31],[[((3*r+c)%7-3)/16 for c in range(7)] for r in range(5)])
    elif case.startswith('fft-'):
        sign=-1 if case=='fft-forward' else 1
        mat=[[0.]*16 for _ in range(16)]
        for k,(co,si) in enumerate([(1.,0.),(math.sqrt(.5),math.sqrt(.5)),(0.,1.),(-math.sqrt(.5),math.sqrt(.5))]):
            for band in range(2):
                r=2*(k+4*band);a=2*k;b=a+8;t=(-1)**band
                mat[r][a]=mat[r+1][a+1]=1.;mat[r][b]=mat[r+1][b+1]=t*co;mat[r][b+1]=-t*sign*si;mat[r+1][b]=t*sign*si
        rect('y','x',range(16),range(16),mat)
    elif case.startswith(('dense','strided')):
        dense=case.startswith('dense')
        def w(r,c):
            if dense: return (1 if (r&c).bit_count()%2==0 else -1)/n
            return 0.5 if c==r else -0.25 if c==(r+3)%n else 0.
        ins=range(n) if dense else [(3*i+1)%n for i in range(n)]
        outs=range(n) if dense else [(3*i+7)%n for i in range(n)]
        rect('y','x',ins,outs,[[w(r,c) for c in range(n)] for r in range(n)])
    else: raise ValueError(case)
    src=f'module {{\n  func.func @spatial(%x: {vec} {{secret.secret}}) -> {vec} {{\n    %z = arith.constant dense<0.0> : {vec}\n'
    return n,src+'\n'.join(steps)+f'\n    return %y : {vec}\n  }}\n}}\n'


def expected(case,x):
    n=len(x); out=[0.]*n
    if case in ('depthwise','separable'):
        for c in range(2):
            for r in range(3):
                for col in range(3):
                    for ic,taps in enumerate([(1,2,-1),(-2,1,2)]):
                        s=sum(x[15*ic+5*r+j]*v/8 for k,v in enumerate(taps) if 0<=(j:=2*col+k-1)<5)
                        dst=[7,1,19,5,27,9][3*c+r] if case=='depthwise' else 9*c+3*r+col
                        out[dst]+=s*((4,-2),(1,3))[c][ic]/8
    elif case=='dot': out[27]=sum(x[k]*x[8+k] for k in range(8))/16
    elif case in ('qkt','av'):
        for i in range(2):
            for j in range(2): out[[2,7,18,29][2*i+j]]=sum(x[2*i+k]*x[8+(2*j+k if case=='qkt' else 2*k+j)] for k in range(2))/16
    elif case=='rectangle':
        for r,d in enumerate((2,7,9,25,31)): out[d]=sum(x[s]*((3*r+c)%7-3)/16 for c,s in enumerate((1,4,6,15,17,20,30)))
    elif case.startswith('fft-'):
        import cmath
        for k in range(4):
            a=complex(*x[2*k:2*k+2]);b=complex(*x[8+2*k:10+2*k])*cmath.exp((1j if case=='fft-inverse' else -1j)*math.pi*k/4)
            for idx,z in [(2*k,a+b),(2*k+8,a-b)]:out[idx:idx+2]=[z.real,z.imag]
    elif case.startswith('dense'):
        out=list(x); step=1
        while step<n:
            for i in range(0,n,2*step):
                for j in range(i,i+step):
                    a,b=out[j],out[j+step];out[j],out[j+step]=a+b,a-b
            step*=2
        out=[y/n for y in out]
    elif case.startswith('strided'):
        for j in range(n): out[(3*j+7)%n]=x[(3*j+1)%n]/2-x[(3*j+10)%n]/4
    return out


def run(case,dest,cache):
    n,text=spec(case); dest.mkdir(mode=0o700); src=dest/'source.mlir';src.write_text(text)
    rng=random.Random(93317+n+sum(map(ord,case))); rows=[]
    for t in range(64):
        x=[rng.randrange(-256,257)/256 for j in range(n)]
        if t<4: x=[float((j%8==t) or j==8+t) for j in range(n)]
        rows.append(dict(input=x,want=expected(case,x)))
    (dest/'vectors.json').write_text(json.dumps(rows,allow_nan=False))
    cmd=[sys.executable,'-B',ROOT/'src/tools/snabf_compile.py','--frontend','native-linalg','--mode','keep-source','--mlir',src,'--input-spec',HERE/'ports.json',
         '--input-bound','1','--log-n','14','--min-slots',str(n),
         '--security-cache',cache,'--emit-go','--out-dir',dest/'package']
    if case in ('qkt','av','dot'): arms=[(5,1),(5,2),(6,1)]
    elif case=='depthwise': arms=[(5,2),(4,2),(6,1)]
    else: arms=[(4,1),(4,2),(5,1)]
    for q,alpha in arms:
        with (dest/f'compile-{q}q{alpha}p.log').open('x') as log:
            r=subprocess.run(cmd+['--q-count',str(q),'--gadget-alpha',str(alpha)],stdout=log,stderr=subprocess.STDOUT,timeout=900)
        if r.returncode==0: break
        logtext=(dest/f'compile-{q}q{alpha}p.log').read_text()
        if not any(t in logtext for t in ('SNABF_INVALID_ESTIMATE','no admitted candidate','Pass 3 infeasible','native schedule within bounded')):
            raise RuntimeError(f'{case}: unexpected compiler failure: {logtext[:200]}')
    else: raise RuntimeError(f'{case}: no admitted arm')
    target=dest/'execute';shutil.copytree(dest/'package/module',target)
    shutil.copyfile(HERE.parent/'native_single_fixture_test.go.in',target/'planned/case_test.go')
    env=dict(os.environ,TEST_VECTORS=str(dest/'vectors.json'),TEST_RESULT=str(dest/'linux.json'),N1_RAW_JSONL=str(dest/'slots.jsonl'),GOMAXPROCS='1')
    with (dest/'go.log').open('x') as log: subprocess.run([Path(env['SNABF_EXTERN'])/'go/bin/go','test','-mod=readonly','-count=1','-run','^TestNativeSingleFixture$','-v','./planned'],cwd=target,stdout=log,stderr=subprocess.STDOUT,env=env,check=True,timeout=900)


if __name__=='__main__': run(sys.argv[1],Path(sys.argv[2]).absolute(),Path(sys.argv[3]).absolute())
