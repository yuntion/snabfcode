"""Same-source four-cell native product gate. Linux, fresh private output, serial Eval."""
import argparse
import json
import math
import os
from pathlib import Path
import platform
import shutil
import statistics
import subprocess
import sys
import time

from native_import import oracle

ROOT = oracle.ROOT
sys.path.insert(0, str(ROOT/'src/tools'))
from native_package import pinned_go, snapshot, unique_fields
from n2.search import digest, measure, need, sha, store
from n2_product_replay import CellRequest, replay_public, replay_precision
from product_native_n1 import refusals
from verify_n1_equivalence import corpus

CELLS = [(1,'narrow'), (2,'wide'), (1,'wide'), (2,'narrow')]


def read(file):
    return json.loads(file.read_bytes(), object_pairs_hook=unique_fields)


def run(cmd, log, cwd, env=None):
    store(log.with_suffix('.argv.json'), list(map(str,cmd)))
    with log.open('xb') as output:
        subprocess.run(cmd, stdout=output, stderr=subprocess.STDOUT, env=env, cwd=cwd, check=True)


def matrix(out, cache, opt, cpu):
    need(sys.platform=='linux' and cpu in os.sched_getaffinity(0),'expected an available Linux CPU')
    os.sched_setaffinity(0,{cpu}); out.mkdir(mode=0o700,exist_ok=False)
    src=ROOT/'test/compiler/native_import/c1-single.mlir'; spec=src.with_name('c1.inputs.json')
    label='single_gelu'; vec=out/'vectors.json'
    store(vec,[dict(input=r['x'],want=r['truth']) for r in corpus(label,src)])
    git=lambda *args:subprocess.check_output(['git',*args],cwd=ROOT,text=True).strip()
    need(not git('status','--porcelain'), 'benchmark requires a clean source tree')
    go,env=pinned_go(); env['GOMAXPROCS']='1'
    policy=dict(source=sha(src),ports=sha(spec),vectors=sha(vec), cpu=cpu,kernel=platform.release(),
                scheduler_nice=os.getpriority(os.PRIO_PROCESS,0),exclusive_cpu=False, gomaxprocs=1,
                order=[CELLS,list(reversed(CELLS))], inputs_per_block=32,warmups_per_block=3,
                keys='fresh random keys per arm/block; fresh public-key encryption per trial',
                boundary='wall time of bound.Eval only, including live checks and GC; no keygen, encoding, encryption, decryption or I/O',
                head=git('rev-parse','HEAD'),tree=git('rev-parse','HEAD^{tree}'),compiler=sha(opt))
    store(out/'protocol.json',policy)
    cells={}; dags=set(); ring_caps=set(); requests={}
    for a,m in CELLS:
        tag=f'a{a}-{m}'; d=out/tag; d.mkdir(); pub=d/'public'
        cfg=requests[tag]=CellRequest(a,m)
        space=d/'requested-space.json'; store(space,cfg.space())
        run([sys.executable,'-B',ROOT/'src/tools/snabf_compile.py','--frontend','native-linalg','--emit-go',
             '--mode','keep-source','--snabf-opt',opt,'--mlir',src,'--input-spec',spec,'--input-bound','1',
             '--crypto-parameter-space',space,'--q-count',str(cfg.q_count),'--min-slots',str(cfg.slots),
             '--aux-prime-margin-bits',str(cfg.margin_bits),'--scale-mode',cfg.mode,'--out-dir',pub,
             '--security-cache',cache],d/'public.log',d)
        p,graph,cap,proof,security=replay_public(pub,cfg,src,spec,lambda rows:measure(rows,cache,None))
        dags.add(graph); ring_caps.add((p['ring'],cap))
        pkg=pub/'module'; planfile=pkg/'planned/program.json'
        work=d/'test-module'; shutil.copytree(pkg,work)
        for f in ('native_single_fixture','n2_eval'):
            shutil.copyfile(Path(__file__).with_name(f+'_test.go.in'),work/'planned'/(f+'_test.go'))
        before=snapshot(work)
        run([go,'test','-mod=readonly','-c','-o',d/'eval.test','./planned'],d/'build.log',work,env)
        need(before==snapshot(work),'build mutated the checked package')
        cells[tag]=dict(q=p['q'],p=p['p'],scale=p['scale'],nonbase_spread_bits=math.log2(max(p['q'][1:])/min(p['q'][1:])),
            ring=p['ring'],scale_window=list(cfg.scale_window),requested_space_sha256=sha(space),
            parameter_space_sha256=p['parameter_space_sha256'],q_word_bits=[v.bit_length() for v in p['q']],
            p_word_bits=[v.bit_length() for v in p['p']],
            q_log2=math.log2(math.prod(p['q'])),qp_log2=math.log2(math.prod(p['p'])*math.prod(p['q'])),
            concrete_security=security,engineering_upper=p['engineering_upper'],ordered_basis_sha256=digest([p['q'],p['p']]),
            plan_sha256=sha(planfile), seal=p['emit_sha256'],dag=graph,binary=sha(d/'eval.test'))
        if (a,m)==(2,'wide'):
            cells[tag]['native_refusals']=refusals(d,opt,os.environ,planfile.read_bytes(),proof,(pub/'checked.mlir').read_text())
        print('published',tag,flush=True)
    need(len(dags)==1 and len(ring_caps)==1,'different arithmetic, public coefficients, routes, levels or ring envelope')
    _,cap=next(iter(ring_caps))
    store(out/'public-cells.json',cells)
    for start,order in [(0,CELLS),(32,reversed(CELLS))]:
        for a,m in order:
            tag=f'a{a}-{m}'; d=out/tag; block=d/f'block-{start}'; block.mkdir()
            def load(): return dict(monotonic_ns=time.monotonic_ns(),loadavg=os.getloadavg(),
                cpu_stat=next(row for row in Path('/proc/stat').read_text().splitlines() if row.startswith(f'cpu{cpu} ')))
            store(block/'before.json',load())
            run([d/'eval.test','-test.run=^TestN2EvalBlock$','-test.v','-test.count=1'],block/'eval.log',block,
                dict(env,N2_START=str(start),TEST_VECTORS=str(vec),N2_SLOTS=str(block/'slots.jsonl'),N2_TIMES=str(block/'times.jsonl')))
            store(block/'after.json',load()); print('measured',tag,start,flush=True)
    for tag,c in cells.items():
        d=out/tag; planfile=d/'public/module/planned/program.json'; times=[]
        need(sha(planfile)==c['plan_sha256'],'plan changed after public verification')
        p=read(planfile)
        with (d/'slots.jsonl').open('xb') as dest:
            for start in (0,32):
                block=d/f'block-{start}'
                with (block/'slots.jsonl').open('rb') as srcfile: shutil.copyfileobj(srcfile,dest)
                rows=[json.loads(line) for line in (block/'times.jsonl').read_bytes().splitlines()]
                need([r['trial'] for r in rows]==list(range(start,start+32)) and all(r['emit_sha256']==c['seal'] and
                     type(r['eval_ns']) is int and r['eval_ns']>0 for r in rows), 'incomplete or foreign timings')
                times.extend(r['eval_ns'] for r in rows)
        c['precision']=replay_precision(p,requests[tag],src,d/'slots.jsonl')
        c.update(slots_sha256=sha(d/'slots.jsonl'),n_eval=64,p50_ms=statistics.median(times)/1e6,
                 p95_ms=sorted(times)[math.ceil(len(times)*.95)-1]/1e6,eval_ns=times)
    store(out/'gate.json',dict(schema='snabf.n2-product-eval.v1',protocol_sha256=sha(out/'protocol.json'),
          cells=cells,common_cap=cap,identical_dag=True,probabilistic_cert_issued=False))


if __name__=='__main__':
    ap=argparse.ArgumentParser(description=__doc__)
    for name in ('out','cache','opt'):ap.add_argument('--'+name,type=Path,required=True)
    ap.add_argument('--cpu',type=int,required=True); a=ap.parse_args()
    matrix(a.out.absolute(),a.cache.absolute(),a.opt.resolve(strict=True),a.cpu)
