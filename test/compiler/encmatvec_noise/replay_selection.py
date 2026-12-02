"""Read A's published text receipts; compare independent B arithmetic, never select."""
import argparse
from fractions import Fraction as F
import hashlib
import math
from pathlib import Path
import shlex
import subprocess

from replay import FIELDS, compare, require
from test_replay import example, serialize


def check(path, digest, probe, out):
    data=path.read_bytes();require(hashlib.sha256(data).hexdigest()==digest,'wrong selected-candidate log digest')
    plans={};observed={};mods={}
    for line in data.decode().splitlines():
        if not line.startswith(('PLAN ','ROW ','SEC ')):continue
        words=shlex.split(line);tag,label=words[:2]
        if tag=='PLAN':
            require(label not in plans,'duplicate plan');plans[label]=dict(w.split('=',1) for w in words[2:])
        elif tag=='ROW':observed.setdefault(label,[]).append((int(words[2]),words[3],dict(w.split('=',1) for w in words[4:])))
        else:
            vals=dict(w.split('=',1) for w in words[3:]);key=(label,words[2]);require(key not in mods,'duplicate basis');mods[key]=int(vals['modulus'])
    require(set(plans)==set(observed)=={'default','custom','test-forced-per-term'},'incomplete set')
    for label,v in plans.items():
        q=tuple(map(int,v['Q[0,1]'].split(',')));P=int(v['P']);tol=float(v['tol']);lazy=int(v['lazy'])
        require(len(q)==2 and mods[label,'Q']==math.prod(q) and mods[label,'QP']==P*math.prod(q),'wrong active/extended modulus')
        require(lazy in (0,1) and F(tol)==F(2)**-int(v['precision']),'precision or schedule mismatch')
        # A's released matrix-domain test request (NOT contained in the ROW
        # projection). Its application to a product artifact must be checked
        # independently by the registered artifact reader.
        req=example(1-lazy,bw=1.,bx=.5,tol=tol,m=3,k=5,d=int(v['d']),q=q,p=P,n=int(v['N']))
        req['header'][8]=int(v['failure']);text=serialize(req)
        native=subprocess.run([str(probe)],input=text,text=True,check=True,capture_output=True).stdout
        rows,status,norm=compare(text,native);require(status=='accept' and norm==v['normalized_exact'],'incorrect sink')
        require(len(rows)==len(observed[label])==int(v['rows']),'omitted edges')
        last=None;fractions=[]
        for edge,row,(i,name,obs) in zip(req['edges'],rows,observed[label]):
            op,d,_,_,_,parents=edge;expect=op
            if op=='mul':last=req['edges'][parents[0]][1]
            if op in ('w','rotate'):expect=('rot' if op=='rotate' else 'w')+'.'+str(d)
            if op in ('mul','add','rescale','relin'):expect=op+'.'+('sum' if lazy and op in ('relin','rescale') else str(last))
            b=dict(zip(FIELDS,row));require(str(i)==b['index'] and name==expect,'wrong physical operation or diagonal')
            for ak,bk in [('degree','degree'),('L','level'),('scale','scale'),('activeQ','modulus'),('coeff','coeff'),('error','error')]:
                require(obs[ak]==b[bk],'different '+ak+' at '+label+':'+str(i))
            if op in ('mul','add'):fractions.append((F(2*int(b['coeff']),int(b['modulus'])),i))
        share,at=max(fractions);name='a-'+label
        (out/(name+'.request')).write_text(text);(out/(name+'.ledger')).write_text(native)
        print(f'{name}: {len(rows)} matched upstream rows; E/tol={float(F(norm)/F(tol)):.12g}; '
              f'tightest mul/add 2B/Q={share} ({float(share):.12g}) at SSA {at}; exact E/m={norm}')


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('selected_log',type=Path);p.add_argument('expected_sha256');p.add_argument('probe',type=Path);p.add_argument('evidence',type=Path)
    a=p.parse_args();check(a.selected_log,a.expected_sha256,a.probe.resolve(),a.evidence)
