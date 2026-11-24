"""Package only fresh per-slot observations, source and identity bindings. No target values or keys."""
import hashlib
import json
from pathlib import Path
import struct
import sys
import zipfile

root=Path(sys.argv[1]); dest=Path(sys.argv[2]); cases={}; here=Path(__file__).resolve().parent
def sha(b):return hashlib.sha256(b).hexdigest()
with zipfile.ZipFile(dest,'x',compression=zipfile.ZIP_DEFLATED,compresslevel=4) as z:
    for item in sys.argv[3:]:
        name,sep,folder=item.partition('=')
        if name=='conv-pool':
            pub=root/'c1-final';raw=root/'c1-slots.jsonl';src=here/'conv_pool.mlir';vectors=root/'vectors.json';stats=root/'c1-linux.json'
        else:
            d=root/(folder if sep else (name if name in ('dot','av','qkt') else 'run-'+name))
            pub=d/'package';raw=d/'slots.jsonl';src=d/'source.mlir';vectors=d/'vectors.json';stats=d/'linux.json'
        p=json.loads((pub/'module/planned/program.json').read_bytes());cli=json.loads((pub/'compile.json').read_bytes());rows=json.loads(vectors.read_bytes());s=json.loads(stats.read_bytes())
        assert s['trials']==64==len(rows) and s['slots']==64*p['slots'] and s['exceeded']==0 and cli['emit_sha256']==p['emit_sha256'] and sha(src.read_bytes())==p['source']
        h=hashlib.sha256();n=p['slots']
        for r in rows:h.update(struct.pack('>'+str(n)+'d',*r['input']))
        sink=p['edges'][p['sink']];security=json.loads((pub/'security.json').read_bytes());assert security['q']==p['q'] and security['p']==p['p']
        cases[name]=dict(source=p['source'],seal=p['emit_sha256'],raw_sha256=sha(raw.read_bytes()),inputs_sha256=h.hexdigest(),
                         ring=p['ring'],slots=n,level=sink['level'],scale=sink['meta'],engineering_upper=p['engineering_upper'],linux=s,
                         estimator=security['estimator'],q=p['q'],p=p['p'],security_sha256=sha((pub/'security.json').read_bytes()),
                         security_minima={k:min(v['attacks'].values()) for k,v in security['instances'].items()})
        z.write(src,name+'/source.mlir');z.write(raw,name+'/slots.jsonl')
    z.writestr('index.json',json.dumps(dict(schema='snabf.wave2.c.replay-bundle.v1',cases=cases),sort_keys=True))
