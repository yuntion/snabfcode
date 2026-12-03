"""Closed-world Linux process-tree receipt for a product CLI or Go invocation."""
import hashlib
import json
import os
from pathlib import Path
import re
import shutil
import subprocess


def check(ok, reason):
    if not ok:
        raise ValueError('process tree not verified: '+reason)


def sha(data):
    return hashlib.sha256(data).hexdigest()


def parse_tree(folder, root, returncode):
    tasks = {}; parent = {}; attempts = []; successful = []
    for f in sorted(Path(folder).glob('task.*')):
        check(re.fullmatch(r'task\.[1-9]\d*',f.name) and not f.is_symlink(),'invalid task log')
        pid = int(f.suffix[1:]); raw = f.read_bytes(); records = raw.decode('ascii').splitlines()
        row = tasks[pid] = dict(raw_sha256=sha(raw),children=[],execs=[],exit=None)
        for line in records:
            check(row['exit'] is None,'record after task exit')
            end = re.fullmatch(r'\+\+\+ (exited with (\d+)|killed by (SIG[A-Z0-9]+)(?: \(core dumped\))?) \+\+\+',line)
            if end:
                row['exit'] = int(end[2]) if end[2] else end[3]; continue
            spawn = re.fullmatch(r'(?:clone3?|v?fork)\(.*\)\s+=\s+(-?\d+)(?: [A-Z][A-Z0-9_]+ \(.*\))?',line)
            if spawn:
                child = int(spawn[1]); check(child != 0,'unexpected child-side return')
                if child > 0:
                    check(child not in parent,'duplicate child PID'); parent[child]=pid; row['children'].append(child)
                continue
            ex = re.fullmatch(r'execve\("((?:\\x[0-9a-f]{2})+)", .*\)\s+=\s+(-?\d+)(?: [A-Z][A-Z0-9_]+ \(.*\))?', line)
            check(ex, f'{f.name}: unresolved exec/lifecycle record: '+line[:120])
            name = os.fsdecode(bytes.fromhex(ex[1].replace('\\x',''))); path = Path(name); rc=int(ex[2]); attempts.append(name)
            check(path.name not in ('heir-opt','heir-translate') and (not path.is_absolute() or path.resolve().name not in ('heir-opt','heir-translate')), 'forbidden HEIR subprocess: '+name)
            # Relative attempts cannot prove their symlink target after arbitrary chdir.
            check(path.is_absolute(),'unresolved relative exec: '+name)
            check(rc in (0,-1),'unexpected exec result'); row['execs'].append([name,rc])
            if rc==0:
                successful.append(str(path.resolve()))
        check(row['exit'] is not None,f'{f.name}: missing terminal event')
    roots = set(tasks)-set(parent)
    check(len(roots)==1 and set(parent)<=set(tasks),'missing child or disconnected roots')
    pid, = roots; seen=set(); todo=[pid]
    while todo:
        n=todo.pop(); check(n not in seen,'reused/cyclic task ID'); seen.add(n); todo.extend(tasks[n]['children'])
    check(seen==set(tasks) and tasks[pid]['execs'] and tasks[pid]['execs'][0]==[str(root),0]
          and tasks[pid]['exit']==returncode, 'incomplete root identity/exit or unrooted task')
    return dict(schema='snabf.exec-tree.v2',root_pid=pid,trace_files=len(tasks),attempts=len(attempts),
                executables=sorted(set(attempts)),successful=sorted(set(successful)),forbidden_execs=0,tasks=tasks)


def audit_exec(argv,cwd,env,*,trace_dir):
    tracer=shutil.which('strace'); check(tracer and os.path.isdir('/proc/self/task'),'Linux strace required')
    root=Path(argv[0]).resolve(strict=True); d=Path(trace_dir); d.mkdir(mode=0o700)
    # Keep tracer and all tracees on one CPU to reduce exit-group/register-read
    # races. Do not filter by return status or use seccomp filtering: even failed
    # execs matter. The parser still rejects *every* ambiguous or detached row.
    cpu=min(os.sched_getaffinity(0)); runner=['/usr/bin/taskset','-c',str(cpu),tracer,'-ff','-q','-xx','-s','4096',
        '--kill-on-exit','-e','signal=none','-e','trace=clone,clone3,fork,vfork,execve,execveat','-o',str(d/'task'),'--',str(root),*map(str,argv[1:])]
    p=subprocess.run(runner,cwd=cwd,env=env,capture_output=True,text=True,errors='replace')
    (d/'command.json').write_text(json.dumps({'argv':runner,'cwd':str(cwd),'cpu':cpu,'rc':p.returncode},indent=2)+'\n')
    (d/'stdout').write_text(p.stdout); (d/'stderr').write_text(p.stderr)
    report=parse_tree(d,root,p.returncode); report.update(command_sha256=sha((d/'command.json').read_bytes()),cpu=cpu)
    return p,report


def matrix(out, labels, opt, go, repo):
    result={}
    for graph in labels:
        for stage in ('cli','build','test'):
            d=out/graph/(stage+'-trace'); saved=json.loads((d/'exec.json').read_bytes()); cmd=json.loads((d/'command.json').read_bytes())
            argv=cmd['argv']; actual=argv[argv.index('--')+1:]; root=Path(actual[0]); graph_dir=out/graph
            check(argv[argv.index('-o')+1]==str(d/'task'),'trace output bound to another stage')
            if stage=='cli':
                check(cmd['cwd']==str(graph_dir) and Path(actual[2])==repo/'src/tools/snabf_compile.py'
                      and actual[actual.index('--mlir')+1]==str(graph_dir/'input.mlir')
                      and actual[actual.index('--out-dir')+1]==str(graph_dir/'public')
                      and actual[actual.index('--snabf-opt')+1]==str(opt)
                      and str(opt) in saved['successful'],'CLI tree not bound to graph/optimizer')
            else:
                flags=[] if stage=='build' else ['-count=1','-v']
                check(actual==[str(go),stage,'-mod=readonly',*flags,'./...'] and cmd['cwd']==str(graph_dir/'cipher-module'),
                      'Go tree not bound to graph/stage')
            rebuilt=parse_tree(d,root,cmd['rc'])
            rebuilt.update(command_sha256=sha((d/'command.json').read_bytes()),cpu=cmd['cpu'])
            check(cmd['rc']==0 and json.loads(json.dumps(rebuilt))==saved,'raw trace disagrees with '+str(d))
            result[graph+'/'+stage]=dict(receipt=str(d.relative_to(out)/'exec.json'),sha256=sha((d/'exec.json').read_bytes()),tasks=saved['trace_files'],attempts=saved['attempts'])
    check(len(result)==12,'N1 requires 4 distinct graphs x 3 traced stages')
    return result
