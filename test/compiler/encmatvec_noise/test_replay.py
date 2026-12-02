"""Probe vs independent Fraction oracle on physical requests (not a selector)."""
import argparse
from collections import Counter
from copy import deepcopy
from fractions import Fraction as F
from pathlib import Path
import subprocess

from replay import FIELDS, MODEL, compare, nearest128, replay


def example(schedule=0, bw=1., bx=1., tol=2**-12, *, m=3, k=5, d=45,
            q=(562949952847873, 35184372121601), p=1152921504606994433, n=8192):
    s = 1 << (max(m, k) - 1).bit_length()
    ds = sorted({(j-i) % s for i in range(m) for j in range(k)})
    scales = [2**d, 2**(2*d), nearest128(F(2**(2*d), q[-1]))]
    edges = []

    def emit(op, parents=(), off=-1, phase=0, degree=1):
        edges.append([op, off, degree, int(phase != 2), str(scales[phase]), list(parents)])
        return len(edges)-1

    def reduce(parent):
        return emit('rescale', [emit('relin', [parent], phase=1)], phase=2)

    x = emit('x'); ws = [emit('w', off=h) for h in ds]; acc = None
    for h, w in zip(ds, ws):
        b = emit('rotate', [x], h) if h else x
        t = emit('mul', [w, b], phase=1, degree=2)
        if schedule: t = reduce(t)
        acc = t if acc is None else emit('add', [acc, t], phase=2 if schedule else 1, degree=1 if schedule else 2)
    sink = acc if schedule else reduce(acc)
    return dict(header=[n, m, k, s, d, bw, bx, tol, 40, 'one', 'one', 'one', 'fresh-pk', 'fresh-pk', MODEL, schedule, sink],
                q=list(q), p=[p], ds=ds, edges=edges)


def serialize(a):
    def vec(v): return [len(v), *v]
    h = [*a['header'], *vec(a['q']), *vec(a['p']), *vec(a['ds']), len(a['edges'])]
    lines = [h] + [[*e[:5], *vec(e[-1])] for e in a['edges']]
    return ''.join(' '.join(map(str, line))+'\n' for line in lines)


def exercise(exe, evidence):
    def call(t):return subprocess.run([str(exe)], input=t, capture_output=True, text=True, check=True).stdout
    def check(name, req, expected=None, keep=False):
        text = serialize(req); out = call(text); rows, status, normalized = compare(text, out)
        assert expected in (None, status), (name, status, out.splitlines()[-1])
        if keep and evidence:
            (evidence/(name+'.request')).write_text(text); (evidence/(name+'.ledger')).write_text(out)
        return rows, status, F(normalized) if normalized else None
    subprocess.run([str(exe),'--boundary'], check=True)
    for sched,name in enumerate(('lazy','perterm')):
        a=example(sched); rows,status,z=check(name,a,keep=True)
        counts=Counter(e[0] for e in a['edges']); repeats=7 if sched else 1
        assert counts==dict(x=1,w=7,rotate=6,mul=7,add=6,relin=repeats,rescale=repeats)
        assert len(rows)==(41 if sched else 29) and z is not None
        print(f'{name}: {len(rows)} rows, {dict(counts)}, precision {float(z):.12g}, {status}')
        def field(row,key):return F(row[FIELDS.index(key)])
        for row, (op,*_) in zip(rows,a['edges']):
            assert (field(row,'cross')>0)==(op=='mul') and (field(row,'fresh_pk')>0)==(op in ('w','x'))
            assert (field(row,'switch_error')>0)==(op in ('rotate','relin'))
            assert (field(row,'rounding')>0)==(op=='rescale')
        ex=0
        while F(1,2**(ex+1))>=z:ex+=1
        check(name+'-tolerance-high',example(sched,tol=2.**-ex),'accept')
        check(name+'-tolerance-low',example(sched,tol=2.**(-ex-1)),'budget',keep=True)
        print(f'{name}: tolerance 2^-{ex} accepted, 2^-{ex+1} refused')
    rows,_,_=check('encrypted-zeros',example(bw=0.,bx=0.),keep=True)
    assert field(rows[0],'encoding')==0 and field(rows[0],'fresh_pk')>0 and any(field(r,'cross')>0 for r in rows)
    check('two-rows', example(m=2,k=7,bw=.125,bx=.25,tol=2**-10), 'accept')
    check('single',example(m=1,k=1,bw=2**-310, bx=.5),'accept')
    swapped=example(q=(35184372121601,562949952847873));check('replanned-prime-order',swapped)
    # The input quantizer remains within its word model in both cases. Locate
    # failures at different interior positions, not at output precision.
    found=set()
    for i in range(4,49):
        w=i/2; a=example(bw=w,bx=w,tol=1.); tx=serialize(a);rs,st,normalized=replay(tx)
        if normalized or st!='budget': continue
        op=a['edges'][len(rs)-1][0]
        if op in ('mul','add') and op not in found:
            check('first-wrap-'+op,a,'budget',keep=True); found.add(op)
            print(f'first unsupported center at {op} SSA {len(rs)-1}, absW=absX={w}')
        if len(found)==2:break
    assert found=={'add','mul'},found

    malformed=[]; good=example()
    def bad(label, edit):
        a=deepcopy(good);edit(a);malformed.append((label,a))
    def seth(i,v):return lambda a:a['header'].__setitem__(i,v)
    def edge(i,k,v):return lambda a:a['edges'][i].__setitem__(k,v)
    for label,i,val in [('secret-W',12,'sk'),('missing-x-freshness',13,'unspecified'),('different-W-key',10,'other'),
            ('different-x-key',11,'other'),('unknown-sampler',14,'gaussian-unspecified'),('wrong-sink',16,8),
            ('missing-probability-policy',8,0),('unknown-schedule',15,7),('wrong-period',3,16)]: bad(label,seth(i,val))
    for label,i,k,v in [('swapped-W',8,5,[2,0]),('rotate-another-source',9,5,[1]),('wrong-shift',9,1,2),
            ('degree-1-product',8,2,1),('wrong-prefix-level',11,3,0),('fabricated-scale',-1,4,str(2**45)),
            ('premature-relin',11,0,'relin'),('wrong-add-order',11,5,[10,8])]:bad(label,edge(i,k,v))
    bad('drop-first-rotate',lambda a:a['edges'].pop(9));bad('trailing-op',lambda a:a['edges'].append(a['edges'][-1]))
    bad('duplicate-P',lambda a:a.update(p=a['q'][:1]));bad('composite-Q',lambda a:a['q'].__setitem__(0,16385**2))
    bad('missing-P',lambda a:a.update(p=[]));bad('offset-list',lambda a:a['ds'].reverse());bad('unbound-prime-order',lambda a:a['q'].reverse())
    late=example(bw=20,bx=20);late['edges'][-1][4]='1';malformed.append(('malformed-tail-before-budget',late))
    for label,a in malformed:
        text=serialize(a);out=call(text)
        assert out.startswith('RESULT\tunsupported\t\t'), (label,out[-200:])
        try:replay(text)
        except ValueError:pass
        else:raise AssertionError('Python accepted '+label)
    print(f'{len(malformed)} malformed physical requests refused by C++ AND independent replay')
    text=serialize(good);out=call(text)
    for row,key in [(8,'cross'),(8,'left'),(8,'right'),(11,'error'),(0,'fresh_pk'),(9,'switch_error'),(-2,'rounding'),(8,'coeff')]:
        table=[s.split('\t') for s in out.splitlines()];idx=FIELDS.index(key);assert F(table[row][idx])!=0
        table[row][idx]='0';tampered='\n'.join('\t'.join(x) for x in table)
        try:compare(text,tampered)
        except ValueError:pass
        else:raise AssertionError('missed receipt substitution '+key)
    print('8 forged receipts refused, including cross term and same-x prefix cancellation')


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('probe',type=Path);p.add_argument('--evidence',type=Path)
    opt=p.parse_args();exercise(opt.probe.resolve(),opt.evidence)
