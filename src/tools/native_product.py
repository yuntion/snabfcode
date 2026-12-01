"""Public native single-ring product path. No HEIR search or fallback."""
import hashlib
import json
import math
import os
from pathlib import Path
import struct
import subprocess
import tempfile

from native_package import publish_native_package, unique_fields
from security_cache import ERROR, MODEL, PIN, SECRET, digest, measure, request

ROOT = Path(__file__).resolve().parents[2]


def mlir_string(raw):
    # MLIR byte escapes preserve CR/LF, quotes and non-ASCII source bytes.
    return '"'+''.join(chr(b) if 32 <= b < 127 and b not in (34, 92) else f'\\{b:02X}' for b in raw)+'"'


def carrier(fields):
    return 'module attributes {'+', '.join(f'snabf.n1_{k} = {mlir_string(v)}' for k, v in fields.items())+'} {}\n'


def screen(proposal, cache, estimator):
    p = proposal['plan']
    n, q, aux = p['ring'], p['q'], p['p']
    exact = math.prod(q)
    instances = {k: request('source.'+k, n, q, aux, m) for k, m in
                 [('Q', exact), ('QP', exact*math.prod(aux)), ('envelope', 1 << math.ceil(proposal['security_cap']))]}
    measured = measure(instances.values(), cache, estimator)
    return dict(schema='snabf.native-single-security.v1', source=p['source'], input_spec=p['input_spec'],
                estimator=PIN, model=MODEL, secret=SECRET, error=ERROR, samples='unbounded', ring=n, q=q, p=aux,
                instances={k:dict(modulus=v['modulus'], attacks=measured[digest(v)]) for k, v in instances.items()})


def parameter_request(a, oracle):
    def check(test, what):
        if not test:
            raise ValueError('[SNABF_NATIVE_PARAMETERS] '+what)
    def word(x):
        check(type(x) in (int, float) and math.isfinite(x) and x == float(x), 'expected finite binary64')
        return struct.pack('>d', x).hex()
    def uint(x):
        check(type(x) is int and 0 <= x < 2**32, 'expected uint32')
        return x
    def keys(obj, names):
        check(isinstance(obj,dict) and set(obj)==set(names), 'unknown or missing parameter fields')
    from n2.search import search_envelope
    float_keys=('prime_bits_min','prime_bits_max','target_precision_bits','security_target_bits','failure_budget_bits','fresh_error_sigma')
    if a.crypto_parameter_space is None:
        check(4 <= a.log_n <= 20, 'outside pinned Go backend ring capability')
        alpha=a.gadget_alpha if a.gadget_alpha is not None else 1
        s=dict(candidate_rings=[1<<a.log_n],alpha_min=alpha or 1,alpha_max=alpha or 2,
               max_gadget_trunc_k=0 if a.max_k is None else a.max_k,prime_bits_min=a.prime_bw_min,prime_bits_max=a.prime_bw_max,
               target_precision_bits=a.precision_bits,security_target_bits=a.security_bits,failure_budget_bits=40,
               fresh_error_sigma=3.2,secret_dist=dict(kind='UniformTernary',hamming_weight=0,gaussian_sigma=0),attack_model='ClassicalRough')
    else:
        s=json.loads(a.crypto_parameter_space.read_bytes(),object_pairs_hook=unique_fields)
    keys(s,('candidate_rings','alpha_min','alpha_max','max_gadget_trunc_k','secret_dist','attack_model',*float_keys))
    sd=s['secret_dist'];keys(sd,('kind','hamming_weight','gaussian_sigma'))
    check(sd['kind']=='UniformTernary' and uint(sd['hamming_weight'])==0 and word(sd['gaussian_sigma'])==word(0.) and
          s['attack_model']=='ClassicalRough' and word(s['fresh_error_sigma'])==word(3.2),'unsupported sampler/estimator pair')
    rings=s['candidate_rings'];check(isinstance(rings,list) and rings and all(16<=uint(n)<=1<<20 and n&(n-1)==0 for n in rings)
          and len(set(rings))==len(rings),'invalid/unsupported backend rings')
    for k in ('alpha_min','alpha_max','max_gadget_trunc_k'): uint(s[k])
    check(0<s['alpha_min']<=s['alpha_max'] and s['alpha_min']<=2 and s['max_gadget_trunc_k']==0,'unsupported native P/truncation domain')
    w={**s,**{k:word(s[k]) for k in float_keys},'secret_dist':{**sd,'gaussian_sigma':word(sd['gaussian_sigma'])}}
    check(0<s['prime_bits_min']<=s['prime_bits_max']<=60 and min(s['security_target_bits'],s['target_precision_bits'],s['failure_budget_bits'])>0,'invalid positive budgets')
    check(0<a.q_count<=64 and 0<uint(a.min_slots) and not a.min_slots&(a.min_slots-1),'invalid Q depth/slot packing')
    # The search-envelope evidence is a property of (N, law, attack model),
    # not of the program's Q count or prime-width interval.
    envs={str(n):search_envelope(n,s['security_target_bits'],oracle) for n in rings}
    obj=dict(schema='snabf.native-parameters.v1',space=w,slots=a.min_slots,q_count=a.q_count,
             aux_margin_bits=uint(a.aux_prime_margin_bits),scale_mode=a.scale_mode or 'narrow',caps={n:v['cap_bits'] for n,v in envs.items()})
    return json.dumps(obj,sort_keys=True,separators=(',',':'),allow_nan=False).encode('ascii'),envs


def native_compile(a):
    if (a.input_spec is None or not math.isfinite(a.input_bound) or a.input_bound <= 0 or
            a.interval_mode not in (None,'affine')
            or a.mode not in ('adaptive','keep-source') or a.cut_profile != 'single-live-v1' or
            a.cost_profile or a.cost_hardware_id or a.heterogeneous_scales or
            a.scale_mode not in (None,'narrow','wide') or a.source_arithmetic_fraction is not None or
            a.certify_failure_bits is not None or a.certify_failure_prob is not None):
        raise ValueError('[SNABF_NATIVE_PROFILE] unsupported native pipeline/certification request')
    source, spec = a.mlir.read_bytes(), a.input_spec.read_bytes()
    ports = json.loads(spec, object_pairs_hook=unique_fields)
    inputs = ports.get('inputs') if isinstance(ports, dict) else None
    d = inputs[0].get('domain') if isinstance(inputs, list) and len(inputs) == 1 and isinstance(inputs[0], dict) else None
    if d != [-a.input_bound, a.input_bound] or not all(type(x) in (int,float) for x in d):
        raise ValueError('[SNABF_NATIVE_PROFILE] original port domain must match --input-bound')
    out = a.out_dir.absolute()
    if out.exists() or out.is_symlink():
        raise ValueError('[SNABF_OUTPUT_EXISTS] use a new output directory')
    out.parent.mkdir(parents=True, exist_ok=True)
    ext = Path(os.getenv('SNABF_EXTERN', ROOT/'extern')).resolve()
    sdk = Path(os.getenv('SNABF_MLIR_ROOT', ext/'mlir24/usr/lib/llvm-24')).resolve()
    path = a.snabf_opt or os.getenv('SNABF_NATIVE_OPT') or Path(os.getenv('SNABF_OPT',ROOT/'build/native/ir/snabf-opt')).with_name('snabf-native-opt')
    binary = Path(path).absolute()
    if binary.name == 'snabf-opt':
        binary = binary.with_name('snabf-native-opt')  # never load the HEIR dialect to run a native program
    binary = binary.resolve(strict=True)
    env = dict(os.environ, LD_LIBRARY_PATH=os.pathsep.join(map(str,(sdk/'lib', sdk.parent/'x86_64-linux-gnu',
                         ext/'highs-install/lib', os.environ.get('LD_LIBRARY_PATH','')))))
    with tempfile.TemporaryDirectory(dir=out.parent, prefix='.snabf-n1-') as td:
        tmp = Path(td); publish = tmp/'publish'; publish.mkdir()
        def run(*args):
            subprocess.run([binary, '--mlir-print-op-on-diagnostic=false', *args], cwd=publish, env=env, check=True)
        fields = dict(source=source, ports=spec, stage=b'source')
        estimator = Path(os.getenv('LATTICE_ESTIMATOR',ext/'lattice-estimator'))
        raw, envelopes = parameter_request(a,lambda rows: measure(rows,a.security_cache,estimator))
        fields['parameter_space']=raw
        (publish/'search-envelope.json').write_text(json.dumps(envelopes,sort_keys=True,allow_nan=False)+'\n')
        (publish/'source.mlir').write_text(carrier(fields),encoding='ascii')
        run('--snabf-native-plan=proposal=../proposal.json','source.mlir','-o','planned.mlir')
        proposal = json.loads((tmp/'proposal.json').read_bytes(), object_pairs_hook=unique_fields)
        plan = proposal['plan']
        if (plan.get('parameter_space_sha256')!=hashlib.sha256(raw).hexdigest() or str(plan['ring']) not in envelopes or
                proposal['security_cap']!=envelopes[str(plan['ring'])]['cap_bits'] or
                plan['slots']!=a.min_slots or len(plan['q'])!=a.q_count):
            raise ValueError('[SNABF_NATIVE_PARAMETERS] unbound parameter space or selected basis')
        if (plan['source'] != hashlib.sha256(source).hexdigest() or plan['input_spec'] != hashlib.sha256(spec).hexdigest()
                or plan['input_domain'] != d or plan['probabilistic_cert_issued'] is not False):
            raise ValueError('[SNABF_NATIVE_PROFILE] proposal not bound to requested original bytes/domain')
        security = screen(proposal, a.security_cache, Path(os.getenv('LATTICE_ESTIMATOR',ext/'lattice-estimator')))
        (publish/'security.json').write_text(json.dumps(security, sort_keys=True, allow_nan=False)+'\n')
        run('--snabf-check-plan=native-security=security.json','planned.mlir','-o','checked.mlir')
        if a.emit_go:
            run('--snabf-lower-ckks=native-security=security.json native-output=../emitted','checked.mlir','-o','lowered.mlir')
            publish_native_package(tmp/'emitted', publish/'module', plan['emit_sha256'])
        receipt = dict(schema='snabf.native-compile.v1', frontend='native-linalg', mode=a.mode, selected_mode='keep-source',
                       emit_sha256=plan['emit_sha256'], source_sha256=plan['source'], input_spec_sha256=plan['input_spec'],
                       engineering_upper=plan['engineering_upper'], probabilistic_cert_issued=False, emitted_go=a.emit_go)
        (publish/'compile.json').write_text(json.dumps(receipt, sort_keys=True, allow_nan=False)+'\n')
        publish.rename(out)
