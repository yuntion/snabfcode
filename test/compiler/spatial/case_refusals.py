"""Replay a bound positive package, then re-seal AND change the physical payload or ordered inputs."""
import argparse
import copy
import hashlib
import json
import os
from pathlib import Path
import struct
import subprocess
import sys
import tempfile
from gates import Number,canonical,change_plain,digest,need,replace_attr,reseal,ROOT,HERE
from cases import spec


def check(opt,pub,area):
    area.mkdir(mode=0o700); raw=(pub/'module/planned/program.json').read_bytes() if (pub/'module').is_dir() else (pub/'emitted/program.json').read_bytes()
    plan=json.loads(raw,parse_float=Number); seal=plan['emit_sha256'];need(reseal(plan)==seal,'original seal')
    src=(pub/'checked.mlir').read_text();proof=pub/'security.json';ans=[]
    for fault in (['mask-word','ordered-mul'] if any(e['op']=='mul' for e in plan['edges']) else ['mask-word']):
        p=copy.deepcopy(plan);es=p['edges']
        if fault=='ordered-mul':
            mul=next(e for e in es if e['op']=='mul');args=mul['inputs'];need(len(set(args))==2,'identical legs');args.reverse()
        else:
            m=next(e['plain'] for e in es if e['op']=='mask');j=next(i for i,x in enumerate(m['bits']) if int(x,16)!=0)
            x=int(m['bits'][j],16)^1;change_plain(m,[(j,struct.unpack('>d',x.to_bytes(8,'big'))[0])],p['slots'])
        p['emit_sha256']=reseal(p);need(seal!=p['emit_sha256'],'trivial reseal');f=area/(fault+'.mlir')
        f.write_text(replace_attr(replace_attr(src,'plan',canonical(p).encode()),'seal',p['emit_sha256'].encode()))
        for entry in ('check-plan','lower-ckks'):
            target=area/(fault+'-'+entry+'.mlir');emit=area/(fault+'-go');flag=f'--snabf-{entry}=native-security={proof}'
            if entry=='lower-ckks':flag+=f' native-output={emit}'
            r=subprocess.run([opt,'--mlir-print-op-on-diagnostic=false',flag,f,'-o',target],capture_output=True,timeout=900)
            need(r.returncode==1 and b'stale native ScalePlan' in r.stderr and not target.exists() and not emit.exists(),f'{fault}/{entry} not refused')
            ans.append(dict(entry=entry,fault=fault,original=seal,resealed=p['emit_sha256'],rc=1,stderr_sha256=digest(r.stderr)))
    return ans


if __name__=='__main__':
    ap=argparse.ArgumentParser();ap.add_argument('opt',type=Path);ap.add_argument('--packages',nargs='+');ap.add_argument('--out',type=Path);a=ap.parse_args();opt=a.opt.resolve()
    with tempfile.TemporaryDirectory() as tmp:
        root=a.out.resolve() if a.out else Path(tmp)/'checks';root.mkdir(mode=0o700);report={}
        if a.packages:
            for item in a.packages:
                label,file=item.split('=',1);report[label]=check(opt,Path(file).resolve(),root/label)
        else:
            src=root/'dot.mlir';src.write_text(spec('dot')[1]);pub=root/'dot-package'
            subprocess.run([sys.executable,'-B',ROOT/'src/tools/snabf_compile.py','--frontend','native-linalg','--mlir',src,'--input-spec',HERE/'ports.json',
              '--input-bound','1','--mode','keep-source','--log-n','14','--q-count','5','--min-slots','32','--gadget-alpha','1','--snabf-opt',opt,
              '--security-cache',os.getenv('SNABF_SPATIAL_CACHE',root/'cache'),'--out-dir',pub],check=True)
            subprocess.run([opt,'--mlir-print-op-on-diagnostic=false',f'--snabf-lower-ckks=native-security={pub}/security.json native-output={pub}/emitted',pub/'checked.mlir','-o',root/'lowered.mlir'],check=True)
            report['dot']=check(opt,pub,root/'dot')
        print(json.dumps(report,sort_keys=True))
