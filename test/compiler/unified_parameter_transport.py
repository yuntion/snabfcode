"""Parameter wire format and both real native consumers; no estimator/cipher claims."""
import hashlib
import json
import math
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

def nonlinear_parameters(base,binary,policy):
    from test_native_relu import fixture
    from native_relu_slot_replay import SOURCES,PORTS
    def plan(label,raw,ports,n,qs,alpha,cap,bits=12,why=None):
        # This is a planning-unit envelope, not an estimator or security claim.
        policy['candidate_rings']=[n];policy['alpha_min']=policy['alpha_max']=alpha
        policy.update(prime_bits_min=24,prime_bits_max=59,target_precision_bits=bits,
                      security_target_bits=128,failure_budget_bits=40,max_gadget_trunc_k=0)
        config=base/'policy.json';config.write_text(json.dumps(policy))
        args=SimpleNamespace(crypto_parameter_space=config,q_count=qs,min_slots=4096,aux_prime_margin_bits=2,scale_mode='narrow')
        wire,_=parameter_request(args,lambda rows:{digest(z):{'usvp':170.,'dual_hybrid':170.} for z in rows})
        request=json.loads(wire);request['caps']={str(n):cap}
        wire=json.dumps(request,sort_keys=True,separators=(',',':')).encode('ascii')
        d=base/label;d.mkdir();src=d/'input.mlir';src.write_text(carrier(dict(source=raw,ports=ports,parameter_space=wire,stage=b'source')))
        z=subprocess.run([binary,'--mlir-print-op-on-diagnostic=false','--snabf-native-plan=proposal=proposal.json',src,'-o','planned.mlir'],cwd=d,capture_output=True)
        if why:
            check(z.returncode==1 and why in z.stderr and not (d/'proposal.json').exists(),z.stderr[:500]);return
        check(z.returncode==0,z.stderr[:500]);p=json.loads((d/'proposal.json').read_bytes())['plan']
        check(p['parameter_space_sha256']==hashlib.sha256(wire).hexdigest() and p['source']==hashlib.sha256(raw).hexdigest() and
              p['input_spec']==hashlib.sha256(ports).hexdigest() and p['ring']==n and 0<p['engineering_upper']<=2**-bits and
              len(p['q'])==qs and len(p['p'])==alpha and math.prod(p['q']+p['p'])<1<<cap and
              not p['probabilistic_cert_issued'],'unbound physical proposal')
        return p
    for pair in ('single','mixed'):
        source,ports=fixture(pair)
        check(hashlib.sha256(source).hexdigest()==SOURCES[pair] and hashlib.sha256(ports).hexdigest()==PORTS[pair],'fixture changed')
        p=plan(pair,source,ports,65536,29,2,1408)
        w,=p['relu_jacobian'];check(w['cells']>0 and w['sources'] and w['join_intermediates'],'missing physical proof')
    source,ports=fixture('single')
    plan('precision-refused',source,ports,65536,29,2,1408,20,b'no certified polynomial')
    plan('qp-refused',source,ports,65536,29,2,700,why=b'no admitted native candidate')
    corpus=Path(__file__).parent/'native_import'
    p=plan('other-operation',(corpus/'c1-single.mlir').read_bytes(),(corpus/'c1.inputs.json').read_bytes(),16384,8,1,350)
    check(not p.get('relu_jacobian') and not p.get('relu_witness'),'unwitnessed activation')

def main():
    binary=Path(sys.argv[1]).resolve(strict=True)
    subprocess.run([sys.executable,'-B','-m','unittest','test_n2_search','test_n2_product_replay'],
                   cwd=Path(__file__).resolve().parent,check=True)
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
        nonlinear_parameters(base,binary,dict(policy))

if __name__=='__main__': main()
