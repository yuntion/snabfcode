"""Reject malformed source contracts rather than silently inferring a different map."""
from fractions import Fraction
from pathlib import Path
import json
import subprocess
import sys
import tempfile

here=Path(__file__).parent;src=(here/'conv_pool.mlir').read_text();opt=Path(sys.argv[1]).resolve()
cases={'layout-alias':('in_slots = array<i64: 0, 1,','in_slots = array<i64: 1, 1,'),
       'outs-is-data':('(%x, %b)','(%x, %x)'), 'bad-groups':('groups = 1','groups = 2'),
       'bad-epsilon':('epsilon = 0.25','epsilon = 0.0'), 'empty-divisor':('padding = array<i64: 0, 1, 0, 1>','padding = array<i64: 0, 3, 0, 1>'),
       'nonzero-tail':('-0.21875, 0.0','-0.21875, 0.25'), 'zero-stride':('stride = array<i64: 1, 1>','stride = array<i64: 1, 0>'),
       'fake-evidence':('window = array','row_masks = 1 : i64, window = array')}
with tempfile.TemporaryDirectory() as td:
    d=Path(td);out=d/'receipt'; path=d/'bad.mlir'
    for name,(before,after) in cases.items():
        assert before in src; changed=src.replace(before,after,1)
        if name=='empty-divisor':
            prefix,sep,tail=changed.rpartition('out_slots = ')
            old=tail[:tail.index('>')+1];changed=prefix+sep+tail.replace(old,'array<i64: '+', '.join(map(str,range(21)))+'>',1)
        path.write_text(changed);r=subprocess.run([opt,path,'--input-spec',here/'ports.json','-o',out],capture_output=True)
        if name=='empty-divisor' and b'no valid divisor' not in r.stderr:raise ValueError('did not reach divisor check')
        if r.returncode!=1 or not (b'SNABF_SPATIAL' in r.stderr or b'SNABF_NATIVE_ATTR' in r.stderr) or out.exists():raise ValueError(name+': '+r.stderr.decode()[:200])
    print(json.dumps(dict(rejected=list(cases))))
    path.write_text(src.replace('variance = dense<0.75>','variance = dense<0.5>'))
    data=json.loads(subprocess.check_output([opt,path,'--input-spec',here/'ports.json']))
    w=next(n['spatial'] for n in data['nodes'] if n.get('op')=='snabf.conv2d')
    lo,hi=map(Fraction,w['bn']['channels'][0]['gain_interval'])
    if not (0<lo<hi and lo**2<3<hi**2 and Fraction(w['weight_rounding_l1'])>0 and Fraction(w['bias_rounding'])>0):
        raise ValueError('irrational BN gain not enclosed, or rounding is uncharged')
