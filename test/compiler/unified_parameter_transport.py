"""Parameter wire format and both real native consumers; no estimator/cipher claims."""
import hashlib
import json
from pathlib import Path
import struct
import subprocess
import sys
import tempfile
from types import SimpleNamespace

ROOT=Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT/'src/tools'))
from native_product import carrier, parameter_request
from security_cache import digest

def check(ok,msg):
    if not ok: raise AssertionError(msg)

def main():
    binary=Path(sys.argv[1]).resolve(strict=True)
    with tempfile.TemporaryDirectory() as td:
        base=Path(td); config=base/'space.json'
        args=SimpleNamespace(crypto_parameter_space=config,q_count=4,min_slots=16,aux_prime_margin_bits=2,scale_mode='narrow')
        policy=dict(candidate_rings=[8192,16384],alpha_min=1,alpha_max=4,max_gadget_trunc_k=8,prime_bits_min=31.5,
                    prime_bits_max=57,target_precision_bits=13.25,security_target_bits=130,failure_budget_bits=47,
                    secret_dist=dict(kind='UniformTernary',hamming_weight=0,gaussian_sigma=0),fresh_error_sigma=3.2,attack_model='ClassicalRough')
        config.write_text(json.dumps(policy));seen=[]
        def fixture(rows):
            seen.extend(rows)
            return {digest(x):dict(usvp=160.,dual_hybrid=150.) for x in rows}
        raw,env=parameter_request(args,fixture);wire=json.loads(raw); digest_before=hashlib.sha256(raw).digest()
        check(set(env)=={'8192','16384'} and {q['ring'] for q in seen}==set(policy['candidate_rings']),'ring domain lost')
        check(wire['space']['max_gadget_trunc_k']==8 and wire['space']['alpha_max']==4,'user bounds replaced by backend capabilities')
        check(wire['space']['target_precision_bits']==struct.pack('>d',13.25).hex(),'precision rounded')
        check(all(min(p['attacks'].values())>=130 for e in env.values() for p in e['probes']),'grid not bound to oracle')
        policy['failure_budget_bits']+=1;config.write_text(json.dumps(policy));new,_=parameter_request(args,fixture)
        check(hashlib.sha256(new).digest()!=digest_before,'unused probability coordinate not bound')
        for field,bad in [('attack_model','QuantumRough'),('fresh_error_sigma',3.1),('alpha_min',False),('candidate_rings',[8192,8192])]:
            config.write_text(json.dumps({**policy,field:bad}));count=len(seen)
            try: parameter_request(args,fixture)
            except ValueError: pass
            else: raise AssertionError('silently accepted '+field)
            check(len(seen)==count,'unsupported policy reached oracle')
        # Deliberately bypass Python. Both consumers must reject the same policy
        # before inspecting the dummy plan, checking security, or creating Go.
        wire['space']['attack_model']='QuantumRough'
        denied=json.dumps(wire,sort_keys=True,separators=(',',':')).encode('ascii')
        mod=base/'bad.mlir';mod.write_text(carrier(dict(source=b'module {}',ports=b'{}',stage=b'checked',
                                      parameter_space=denied,plan=b'{}',seal=b'0')).replace('} {}',', snabf.lintrans_sites = []} {}'))
        for flag in ('--snabf-check-plan=native-security=unread','--snabf-lower-ckks=native-security=unread native-output=bad-go'):
            r=subprocess.run([binary,'--mlir-print-op-on-diagnostic=false',flag,mod,'-o','out.mlir'],cwd=base,capture_output=True)
            check(r.returncode==1 and b'no matching current security estimator for this attack model' in r.stderr,r.stderr[:1600])
            check(not (base/'out.mlir').exists() and not (base/'bad-go').exists(),'artifact on rejection')

if __name__=='__main__': main()
