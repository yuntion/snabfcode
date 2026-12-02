"""Linux joint gate: public compiler once, jailed standalone consumer, independent Go oracle."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import re
import shutil
import subprocess
import sys

from smoke import FAULT, exercise, file_sha, stage_loader, test_cases

HERE=Path(__file__).resolve().parent
ROOT=HERE.parents[2]
sys.path.insert(0,str(HERE.parent/'encmatvec_noise'))
from test_replay import serialize
from replay import compare


def execute(argv,cwd,*,env=None,preexec=None,rc=0):
    r=subprocess.run(argv,cwd=cwd,env=env,preexec_fn=preexec,stdin=subprocess.DEVNULL,
                     capture_output=True,close_fds=True,timeout=900)
    if r.returncode!=rc or FAULT.search(r.stderr) or (rc and (not r.stderr.strip() or r.stdout)):
        raise RuntimeError(f'{argv} expected {rc}, got {r.returncode}; stdout={r.stdout[:400]!r} stderr={r.stderr[-4000:]!r}')
    return r


def mutations(text):
    def sub(old,new,src=text):
        if old not in src: raise ValueError('missing fixture-independent fragment: '+old)
        return src.replace(old,new,1)
    def alter_array(key):
        binding=re.search(r'\b'+key+r' = array<i64: [^>]+>',text).group(0)
        return sub(binding,re.sub(r'\d+>$', '0>',binding))
    m=re.search(r'snabf.scale_exact = "(\d+/\d+)"',text)
    assert m, 'no true rational rescale witness'
    fresh='snabf.freshness = "fresh-pk"'; assert text.count(fresh)==2
    last=text.rindex(fresh)
    return {'level':sub('current = 0>', 'current = 1>'),
            'exact-scale':sub(m.group(0),'snabf.scale_exact = "'+str(int(m[1].split('/')[0])+1)+'/'+m[1].split('/')[1]+'"'),
            'galois-keys':alter_array('galois_keys'), 'rotation-list':alter_array('rotations'),
            'actual-rotation':sub('static_shift = 1 : i64','static_shift = 2 : i64'),
            'fresh-sk-w':sub(fresh,'snabf.freshness = "fresh-sk"'),
            'fresh-sk-x':text[:last]+sub(fresh,'snabf.freshness = "fresh-sk"',text[last:]),
            'missing-contract':sub('snabf.enc_matvec =','snabf.forged_contract ='),
            'wrong-layout-type':text.replace('"snabf.periodic_diagonals.v1"','"foreign"'),
            'unbound-security-modulus':re.sub(r'modulus = "[0-9]+"','modulus = "1"',text,count=1),
            'below-target-attack':re.sub(r'dual_hybrid = [^ ,]+ : f64','dual_hybrid = 1.0 : f64',text,count=1),
            'saturated-attack':re.sub(r'dual_hybrid = [^ ,]+ : f64','dual_hybrid = 0x7FEFFFFFFFFFFFFF : f64',text,count=1)}


def run(a):
    out=a.work.resolve();out.mkdir(mode=0o700);opt=a.opt.resolve(strict=True);backend=a.backend.resolve(strict=True)
    env=dict(os.environ,SNABF_NATIVE_OPT=str(opt));source=out/'ordinary.mlir';shutil.copyfile(HERE/'matvec.mlir',source)
    product=out/'product';argv=[sys.executable,'-B',str(ROOT/'src/tools/snabf_compile.py'),'--frontend','native-linalg',
        '--mlir',str(source),'--out-dir',str(product)]
    executed=execute(argv,out,env=env);(out/'public-cli.stderr').write_bytes(executed.stderr)
    print('public compile once:',*argv,flush=True)
    artifact=product/'program.ckks.mlir';abi=product/'client_packing.json';src_sha=file_sha(source);abi_raw=abi.read_bytes()
    text=artifact.read_text();program_sha=file_sha(artifact);data=json.loads(abi_raw)
    execute([opt,'--snabf-check-plan=noise-audit=actual-audit.json',artifact,'-o','audited.mlir'],out,env=env)
    audit=json.loads((out/'actual-audit.json').read_bytes());assert audit['schema']=='snabf.checked-periodic-audit.v1'
    request=serialize(audit['actual']);ledger=''.join('\t'.join(map(str,row))+'\n' for row in audit['rows'])
    ledger+='RESULT\taccept\t'+audit['normalized_error']+'\t'+audit['diagnostic']+'\n'
    (out/'actual.request').write_text(request);(out/'actual.ledger').write_text(ledger)
    rows,verdict,normalized=compare(request,ledger);assert verdict=='accept' and len(rows)==29
    print('Independent Fraction replay:',len(rows),'actual SSA rows; normalized_error=',normalized,flush=True)
    print('source',src_sha,'program',program_sha,'client_abi',file_sha(abi),flush=True)
    for name,count in [('ckks.mul ',7),('ckks.add ',6),('ckks.rotate ',6),('ckks.relinearize ',1),('ckks.rescale ',1)]:
        assert text.count(name)==count,(name,text.count(name),count)
    # Parent rewrites only input bytes. Child receives exactly the same program and
    # never has /proc, an ABI, source, git, planner, shell, Sage, client or Go tools.
    jail=out/'jail';jail.mkdir();shutil.copyfile(backend,jail/'backend');(jail/'backend').chmod(0o555)
    libs=stage_loader(jail,backend,os.environ['LD_LIBRARY_PATH']);assert not any('highs' in k.lower() for k in libs)
    def enter():
        os.chroot(jail);os.chdir('/');os.setgroups([]);os.setgid(65534);os.setuid(65534)
    inp=jail/'program.ckks.mlir';inp.write_text(text);inp.chmod(0o444)
    inside={'LC_ALL':'C','PATH':'/absent','LD_LIBRARY_PATH':'/runtime'}
    for d in (jail,*(p for p in jail.rglob('*') if p.is_dir())):d.chmod(0o555)
    inventory=set(jail.rglob('*'))
    def jailed(rc=0):return execute(['/backend','program.ckks.mlir'],jail,env=inside,preexec=enter,rc=rc)
    variants={};go=jailed().stdout
    def record(label):
        current=jailed().stdout;assert current==go and set(jail.rglob('*'))==inventory
        variants[label]=hashlib.sha256(current).hexdigest();print(label,variants[label],flush=True)
    record('source-and-abi-present');source.unlink();record('source-deleted');abi.unlink();record('abi-deleted')
    abi.write_text('{"schema":"corrupt","diagonals":[5],"q":[1]}');record('abi-tampered');abi.write_bytes(abi_raw)
    # No builder, secret key or client encoder in evaluated server source.
    for forbidden in (b'Encrypt',b'Decrypt',b'SecretKey',b'PublicKey',b'os.',b'json.',b'snabf.local/compiler'):
        assert forbidden not in go,forbidden
    for name,count in [(b'.MulNew(',7),(b'.AddNew(',6),(b'.RotateNew(',6),(b'.RelinearizeNew(',1),(b'.Rescale(',1)]:
        assert go.count(name)==count,(name,count)
    (out/'planned.go').write_bytes(go);neg=out/'negative';neg.mkdir();refusals={}
    for label,bad in mutations(text).items():
        assert bad!=text,label
        probe=neg/(label+'.mlir');probe.write_text(bad);target=neg/(label+'.checked.mlir')
        chk=execute([opt,'--mlir-print-op-on-diagnostic=false','--snabf-check-plan',probe,'-o',target],neg,env=env,rc=1)
        assert not target.exists(),label
        inp.chmod(0o600);inp.write_text(bad);inp.chmod(0o444);back=jailed(rc=1)
        for stage,r in [('checker',chk),('backend',back)]: (neg/(label+'.'+stage+'.stderr')).write_bytes(r.stderr)
        assert set(jail.rglob('*'))==inventory,label
        refusals[label]=[chk.returncode,back.returncode];print('reject',label,refusals[label],flush=True)
    legacy=out/'baseline-jail';legacy.mkdir();shutil.copyfile(backend,legacy/'backend');(legacy/'backend').chmod(0o555)
    stage_loader(legacy,backend,os.environ['LD_LIBRARY_PATH']);pos,bad=test_cases((HERE/'program.ckks.mlir').read_text());assert len(bad)==39
    exercise(backend,legacy,inside,pos,bad,jail=True);print('Step 1 retained:',len(bad),'negative,',sorted(pos),flush=True)
    # Fresh module containing the generated server and the separately imported guarded
    # client only. Use the repo's frozen mod/sum; no transitive package discovery from cwd.
    pkg=out/'module';pkg.mkdir();(pkg/'servereval').mkdir();(pkg/'oracle').mkdir()
    shutil.copyfile(ROOT/'go.mod',pkg/'go.mod');shutil.copyfile(ROOT/'go.sum',pkg/'go.sum');
    shutil.copytree(ROOT/'src/backend',pkg/'src/backend');(pkg/'servereval/eval.go').write_bytes(go)
    shutil.copyfile(HERE/'matvec_client_test.go.in',pkg/'oracle/matvec_test.go');(pkg/'oracle/client_packing.json').write_bytes(abi_raw)
    for cmd in [('go','build','-mod=readonly','./...'),('go','test','-mod=readonly','-count=1','-v','./...')]:
        r=execute(cmd,pkg,env=env);(out/(cmd[1]+'.log')).write_bytes(r.stdout+r.stderr)
    tested=(out/'test.log').read_text();rows=[s.strip() for s in tested.splitlines() if 'max_abs_complex=' in s];assert len(rows)==4 and all('violations=0' in s for s in rows)
    assert 'PASS: TestAsymmetricMatrixCiphertexts/RuntimeMissingGaloisKey' in tested
    for s in rows:print(s)
    assert file_sha(artifact)==program_sha and data['min_classical_bits']>=128
    report=dict(source=src_sha,program=program_sha,binary=file_sha(backend),opt=file_sha(opt),go_variants=variants,
                jail_libraries=libs,refusals=refusals,old_negatives=sorted(bad),layout=data,oracle=rows)
    (out/'report.json').write_text(json.dumps(report,indent=2,sort_keys=True)+'\n');print('PASS',file_sha(out/'report.json'))

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('work',type=Path);p.add_argument('opt',type=Path);p.add_argument('backend',type=Path);run(p.parse_args())
