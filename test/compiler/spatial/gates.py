"""Source-derived geometry and resealed physical payload refusals at BOTH product entries."""
import argparse
import copy
import hashlib
import json
import os
import re
from pathlib import Path
import struct
import subprocess
import sys
import tempfile

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
sys.path.insert(0, str(HERE.parent))
from product_native_n1 import Number, canonical, replace_attr, reseal


def need(ok, why):
    if not ok:
        raise ValueError(why)


def digest(data):
    return hashlib.sha256(data).hexdigest()


def change_plain(plain, edits, slots):
    words = plain['bits']
    for j, value in edits:
        words[j] = struct.pack('>d', value).hex()
    plain['sha'] = digest(bytes.fromhex(''.join(words))*(slots//len(words)))


def suite(opt, out, cache):
    src = HERE/'conv_pool.mlir'
    cli = [sys.executable, '-B', ROOT/'src/tools/snabf_compile.py', '--frontend', 'native-linalg', '--mode', 'keep-source',
           '--mlir', src, '--input-spec', HERE/'ports.json', '--input-bound', '1', '--snabf-opt', opt, '--log-n', '14']
    pub = out/'published'
    subprocess.run(cli+['--q-count','4','--gadget-alpha','1','--min-slots','32','--security-cache',cache,'--out-dir',pub],check=True)
    ir = (pub/'checked.mlir').read_text()
    # Mutate the typed MLIR site, not the source string or program JSON.
    # Also keep every physically irrelevant old payload intact: consumers
    # must rederive these fields, not merely check the final seal.
    for key in ('init_bias_bits','row_bits','logical_to_slot'):
        def perturb(m):
            return m.group(1)+str(int(m.group(2)) ^ 1)
        forged,count=re.subn(r'(?<![\w])('+key+r' = array<i64: )(-?\d+)',perturb,ir,count=1)
        need(count==1,key+': missing typed lintrans attribute')
        sub=out/('site-'+key);sub.mkdir();raw=sub/'input.mlir';raw.write_text(forged)
        for entry,flags in [('check',f'--snabf-check-plan=native-security={pub}/security.json'),
                           ('lower',f'--snabf-lower-ckks=native-security={pub}/security.json native-output={sub}/bad-go')]:
            path=sub/(entry+'.mlir');status=subprocess.run([opt,'--mlir-print-op-on-diagnostic=false',flags,raw,'-o',path],capture_output=True)
            need(status.returncode==1 and b'stale source-derived lintrans attributes' in status.stderr
                 and not path.exists() and not (sub/'bad-go').exists(),key+': wrong '+entry+' refusal')
    def lower_args(d):
        return [opt,'--mlir-print-op-on-diagnostic=false',f'--snabf-lower-ckks=native-security={pub}/security.json native-output={d}/emitted']
    subprocess.run(lower_args(out)+[pub/'checked.mlir','-o',out/'lowered.mlir'],check=True)
    raw = (out/'emitted/program.json').read_bytes()
    original = json.loads(raw, parse_float=Number)
    need(reseal(original)==original['emit_sha256'], 'failed to reproduce original seal')
    a,b = original['spatial']['sites']; es=original['edges']; pool=b['site']
    need(b['divisors']==[2,3,3,3,2]*3 and b['valid_read_rows'][4]==[3,4] and
         b['valid_read_rows'][9]==[8,9], 'edge rows or divisors are wrong')
    need(a['bn']['channels'][0]['gain_interval']==['3/2','3/2'] and sum(e['op']=='rescale' for e in es)==2,
         'static BN must fold without an extra level')
    bias = next(e for e in es if e['op']=='add_plain')
    need(len(bias['plain']['bits'])==32 and bias['plain']['bits'][14]!=bias['plain']['bits'][0] and
         all(int(v,16)==0 for v in bias['plain']['bits'][15:]), 'bad real bias encoding')
    gain=next(e['co_slot']['inherited_gain'] for e in es if e['id']==pool)
    need(1 <= float(gain) <= 1+2**-50 and float(es[-1]['co_slot']['ideal_magnitude'])>0,'invalid co-slot bound')
    faults=('right-mask','delete-witness','padded-read','edge-divisor','outs','bn','co-slot')
    receipts=[]
    for fault in faults:
        d=out/fault;d.mkdir();p=copy.deepcopy(original);a,b=p['spatial']['sites'];edges=p['edges']
        if fault=='right-mask':
            # Physical pre-giant mask j addresses source row j-g. Re-enable
            # precisely 5 -> 4 and 10 -> 9, including the coordinated witness.
            e=next(e for e in edges if e['id']==pool+'.d1'); parent=edges[e['inputs'][0]]
            baby=parent['shift'] if parent['op']=='baby' else 0; giant=(1-baby)%32
            m=next(m for m in b['row_masks'] if m['offset']==1)
            edits=[]
            for j in (4,9):
                t=(j+giant)%32
                need(int(e['plain']['bits'][t],16)==0 and j not in m['destinations'],'no physical boundary to falsify')
                edits.append((t,0.5));m['destinations'].append(j); b['valid_read_rows'][j].append(j+1)
            m['destinations'].sort();change_plain(e['plain'],edits,p['slots'])
            # Two impulses in the POOL INPUT: only the corrupted signed +1
            # diagonal changes. Compute the wrong minus right decoded signal.
            leaks=[]
            good=next(f for f in es if f['id']==e['id'])['plain']['bits']
            for j,impulse in [(4,1.),(9,-1.)]:
                t=(j+giant)%32;decode=lambda bits:struct.unpack('>d',bytes.fromhex(bits[t]))[0]
                leaks.append((decode(e['plain']['bits'])-decode(good))*impulse)
            need(leaks==[0.5,-0.5], 'right mask edit has no observable cross-row leak')
        elif fault=='delete-witness':
            del b['row_masks']
        elif fault=='padded-read':
            a['valid_read_rows'][0].append(31)
        elif fault=='edge-divisor':
            b['divisors'][4]=3
        elif fault=='outs':
            e=next(e for e in edges if e['op']=='add_plain'); change_plain(e['plain'],[(14,0.)],p['slots']);a['folded_outs'][14]=0
        elif fault=='bn':
            a['bn']['channels'][0]['gain_interval']=['1','1']
        else:
            edges[-1]['co_slot']['inherited_gain']=0
        p['emit_sha256']=reseal(p); need(p['emit_sha256']!=original['emit_sha256'],'empty mutation')
        edited=replace_attr(replace_attr(ir,'plan',canonical(p).encode()),'seal',p['emit_sha256'].encode())
        (d/'checked.mlir').write_text(edited)
        for entry in ('check-plan','lower-ckks'):
            cmd=lower_args(d) if entry=='lower-ckks' else [opt,'--mlir-print-op-on-diagnostic=false',
                    f'--snabf-check-plan=native-security={pub}/security.json']
            target=d/(entry+'.mlir'); r=subprocess.run(cmd+[d/'checked.mlir','-o',target],capture_output=True)
            (d/(entry+'.log')).write_bytes(r.stderr)
            need(r.returncode==1 and b'stale native ScalePlan' in r.stderr and not target.exists() and not (d/'emitted').exists(),
                 f'{fault}/{entry}: wrong refusal: '+r.stderr.decode()[-500:])
            receipts.append(dict(fault=fault,entry=entry,rc=r.returncode,seal=p['emit_sha256'],stderr_sha256=digest(r.stderr)))
            if fault=='right-mask':receipts[-1]['counterfactual_5_to_4_10_to_9']=leaks
    print(json.dumps(dict(schema='snabf.spatial-gates.v1',original=original['emit_sha256'],refusals=receipts),sort_keys=True))


if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('opt',type=Path);parser.add_argument('--out',type=Path)
    a=parser.parse_args()
    with tempfile.TemporaryDirectory() as temp:
        out=a.out.resolve() if a.out else Path(temp)/'gates';out.mkdir(mode=0o700)
        suite(a.opt.resolve(),out,Path(os.environ.get('SNABF_SPATIAL_CACHE',Path(temp)/'measurements')))
