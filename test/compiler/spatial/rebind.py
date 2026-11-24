"""Check and re-lower an actually executed package; do not re-count ciphertexts."""
import hashlib
import json
from pathlib import Path
import subprocess
import sys
import tempfile


def sha(path):return hashlib.sha256(path.read_bytes()).hexdigest()


def check(opt,pub):
    ir=pub/'checked.mlir';proof=pub/'security.json';old=pub/'module/planned'
    with tempfile.TemporaryDirectory() as temp:
        d=Path(temp);base=[opt,'--mlir-print-op-on-diagnostic=false'];target=d/'emitted';checked=d/'checked.mlir'
        subprocess.run(base+[f'--snabf-check-plan=native-security={proof}',ir,'-o',checked],check=True,timeout=900)
        subprocess.run(base+[f'--snabf-lower-ckks=native-security={proof} native-output={target}',checked,'-o',d/'lowered.mlir'],check=True,timeout=900)
        files={k:sha(target/k) for k in ('program.json','model.go','native_runtime.go')}
        if any(files[k]!=sha(old/k) for k in files):raise ValueError('emitted bytes differ from executed package: '+str(pub))
    return dict(security_sha256=sha(proof),emit_sha256=json.loads((pub/'compile.json').read_bytes())['emit_sha256'],files=files)


if __name__=='__main__':
    opt=Path(sys.argv[1]).resolve();result={}
    for value in sys.argv[2:]:
        name,folder=value.split('=',1);result[name]=check(opt,Path(folder).resolve())
    print(json.dumps(dict(binary=sha(opt),packages=result),sort_keys=True))
