"""Independent admission checks for the public single-ring N2 product matrix."""
from dataclasses import dataclass
from decimal import Decimal, ROUND_CEILING, ROUND_FLOOR, localcontext
from fractions import Fraction
from pathlib import Path
import hashlib
import json
import math
import struct
import sys

from product_native_n1 import Number, canonical, replace_attr, reseal
from native_package import unique_fields
from n2.search import need, ntt_prime, sha
from security_cache import ERROR, MODEL, PIN, SECRET, checked_attacks, digest, request
from verify_n1_equivalence import replay_slots


def loads(raw, **kwargs):
    def nonfinite(value):
        raise ValueError('nonfinite JSON token: '+value)
    return json.loads(raw, object_pairs_hook=unique_fields, parse_constant=nonfinite, **kwargs)


@dataclass(frozen=True)
class CellRequest:
    """Operator inputs; never populated from a plan, envelope or security receipt."""
    alpha: int
    mode: str
    rings: tuple = (1 << 15,)
    slots: int = 4096
    q_count: int = 8
    width_min: float = 24
    width_max: float = 59
    security_bits: int = 128
    precision_bits: int = 12
    margin_bits: int = 2

    def __post_init__(self):
        need(type(self.alpha) is int and self.alpha in (1,2) and self.mode in ('narrow','wide'), 'invalid N2 cell')
        need(self.rings and len(set(self.rings)) == len(self.rings) and
             all(type(n) is int and 16 <= n <= 1 << 20 and n & (n-1) == 0 for n in self.rings), 'invalid requested rings')
        need(type(self.q_count) is int and 2 <= self.q_count <= 64 and type(self.slots) is int and
             self.slots > 0 and self.slots & (self.slots-1) == 0, 'invalid packing/depth')
        need(20 <= self.width_min < self.width_max <= 60 and self.scale_window[0] <= self.scale_window[1] and
             type(self.margin_bits) is int and 2 <= self.margin_bits < 60, 'invalid width/margin')
        need(type(self.security_bits) is int and self.security_bits >= 128 and
             type(self.precision_bits) is int and 12 <= self.precision_bits <= 52, 'weakened N2 target')

    @property
    def scale_window(self):
        return math.ceil(self.width_min), min(sys.float_info.mant_dig-1, math.floor(self.width_max))

    def space(self):
        return dict(candidate_rings=list(self.rings), alpha_min=self.alpha, alpha_max=self.alpha,
                    prime_bits_min=self.width_min, prime_bits_max=self.width_max, max_gadget_trunc_k=0,
                    security_target_bits=self.security_bits, target_precision_bits=self.precision_bits,
                    failure_budget_bits=40, fresh_error_sigma=3.2, attack_model='ClassicalRough',
                    secret_dist=dict(kind='UniformTernary', hamming_weight=0, gaussian_sigma=0))

    def wire(self, caps):
        # The sealed request encodes binary64 coordinates as big-endian words.
        space = self.space()
        def word(x): return struct.pack('>d', x).hex()
        for key in ('prime_bits_min','prime_bits_max','security_target_bits','target_precision_bits',
                    'failure_budget_bits','fresh_error_sigma'):
            space[key] = word(space[key])
        space['secret_dist']['gaussian_sigma'] = word(0)
        return canonical(dict(schema='snabf.native-parameters.v1', space=space, caps=caps, slots=self.slots,
                              q_count=self.q_count, aux_margin_bits=self.margin_bits, scale_mode=self.mode)).encode()


def measured(reqs, oracle):
    values = oracle(list(reqs.values()))
    need(set(values) == {digest(r) for r in reqs.values()}, 'wrong private estimator request keys')
    return {k:checked_attacks(values[digest(r)], r) for k,r in reqs.items()}


def replay_envelopes(cfg, published, oracle):
    """Rewalk the bounded bisection; its directly measured cap is not a proof of maximality."""
    need(type(published) is dict and set(published) == {str(n) for n in cfg.rings}, 'wrong ring-indexed envelope set')
    caps = {}
    for n in cfg.rings:
        step = max(1, n//512)
        lo, hi, cap, probes = 4, 16, None, []
        while lo <= hi:
            mid = (lo+hi)//2
            bits = mid*step
            r = request('n2.search-envelope', n, [], [], 1 << bits)
            attacks = measured({'probe':r}, oracle)['probe']
            probes.append(dict(bits=bits, request=r, attacks=attacks))
            if min(attacks.values()) >= cfg.security_bits:
                cap, lo = bits, mid+1
            else:
                hi = mid-1
        expected = dict(schema='snabf.n2.search-envelope.v1', ring=n, target_bits=cfg.security_bits,
                        cap_bits=cap, min_grid=4*step, max_grid=16*step, grid_step=step, probes=probes)
        need(cap is not None and digest(published[str(n)]) == digest(expected), 'unreplayable envelope for ring '+str(n))
        caps[str(n)] = cap
    return caps


def prime_in_window(v, lo, hi):
    if lo == int(lo) and hi == int(hi):
        return (1 << int(lo)) <= v <= (1 << int(hi))
    # Decimal.ln is correctly rounded. Enclose both logs then divide outwards;
    # float(log2(v)) can admit an out-of-range near-boundary word.
    with localcontext() as c:
        c.prec = 80
        x, two = c.ln(Decimal(v)), c.ln(Decimal(2))
        c.rounding = ROUND_FLOOR
        lower = c.next_minus(x) / c.next_plus(two)
        c.rounding = ROUND_CEILING
        upper = c.next_plus(x) / c.next_minus(two)
        return Decimal(lo) <= lower and upper <= Decimal(hi)


def verify_plan(p, cfg, cap):
    n, q, aux = p['ring'], p['q'], p['p']
    need(p['schema'] == 'snabf.native-single-physical.v1' and type(n) is int and n in cfg.rings and
         type(p['slots']) is int and p['slots'] == cfg.slots <= n//2 and p['probabilistic_cert_issued'] is False,
         'changed physical product profile')
    err = p['engineering_upper']
    need(type(err) in (float,int) and math.isfinite(err) and 0 <= err <= 2**-cfg.precision_bits,
         'failed engineering precision')
    low, high = cfg.scale_window
    profile = dict(alpha=cfg.alpha, scale_mode=cfg.mode, min_scale=low, max_scale=high, max_k=0, cap_bits=cap,
                   heir_scale_anchor=False, prime_bw=[cfg.width_min,cfg.width_max], aux_margin_bits=cfg.margin_bits,
                   linear_entry_policy='co-slot-v1')
    # LLVM renders integral doubles as JSON integers. Keep the other coordinates (including booleans) typed.
    profile['prime_bw'] = [int(w) if w == int(w) else w for w in profile['prime_bw']]
    need(digest(p['n2_search']) == digest(profile), 'search profile differs from independent request')
    need(type(p['scale']) is int and low <= p['scale'] <= high, 'selected scale outside requested window')
    need(type(q) is list and type(aux) is list and len(q) == cfg.q_count and len(aux) == cfg.alpha and
         all(ntt_prime(v,n) and prime_in_window(v,cfg.width_min,cfg.width_max) for v in q+aux) and
         len(set(q+aux)) == len(q)+len(aux), 'invalid concrete prime, width, depth or alpha')
    P = math.prod(aux)
    need(math.prod(q)*P <= 1 << cap and
         all(P >= (1 << cfg.margin_bits)*math.prod(q[k:k+cfg.alpha]) for k in range(0,len(q),cfg.alpha)),
         'concrete QP cap or ordered digit margin failed')
    es = p['edges']; operations = []; sources = switches = 0
    for i,e in enumerate(es):
        level = e['level']
        need(type(level) is int and 0 <= level < len(q), 'invalid active Q level')
        operations.append([e[k] for k in ('id','op','inputs','level','shift')]+[e.get('plain',{}).get('bits')])
        if e['op'] == 'source':
            unit = str(1 << p['scale'])
            need(e['meta'] == e['effective_reference'] == unit and
                 all(e['plain'][k] == unit for k in ('requested','effective','meta')), 'source scale disagrees with selection')
            sources += 1
        elif e['op'] == 'rescale':
            parents = e['inputs']
            need(len(parents) == 1 and type(parents[0]) is int and 0 <= parents[0] < i and
                 es[parents[0]]['level'] == level+1 < len(q) and digest(e['dropped_q']) == digest([q[level+1]]),
                 'wrong ordered rescale limb')
        elif e['op'] in ('baby','giant','relin'):
            digits = [math.prod(q[k:min(k+cfg.alpha,level+1)]) for k in range(0,level+1,cfg.alpha)]
            need(Fraction(e['ks_before_round']) == Fraction(10*n*n*sum(x+1 for x in digits),P),
                 'wrong exact physical key-switch allowance')
            switches += 1
    need(sources == 1 and switches > 0, 'missing source or key-switch witness')
    return digest(operations)


def concrete_security(p, cfg, cap, published, oracle):
    n, q, aux = p['ring'], p['q'], p['p']
    Q = math.prod(q)
    reqs = {k:request('source.'+k,n,q,aux,m) for k,m in
            [('Q',Q),('QP',Q*math.prod(aux)),('envelope',1 << cap)]}
    attacks = measured(reqs, oracle)
    minima = {k:min(a.values()) for k,a in attacks.items()}
    need(min(minima.values()) >= cfg.security_bits, 'concrete estimate below requested target')
    proof = dict(schema='snabf.native-single-security.v1', source=p['source'], input_spec=p['input_spec'],
                 estimator=PIN, model=MODEL, secret=SECRET, error=ERROR, samples='unbounded', ring=n, q=q, p=aux,
                 instances={k:dict(modulus=r['modulus'],attacks=attacks[k]) for k,r in reqs.items()})
    need(digest(proof) == digest(published), 'concrete ordered security receipt mismatch')
    return minima


def replay_public(pub, cfg, source, spec, oracle):
    def read(name): return loads((pub/name).read_bytes())
    caps = replay_envelopes(cfg, read('search-envelope.json'), oracle)
    wire = cfg.wire(caps)
    raw = (pub/'module/planned/program.json').read_bytes()
    words = loads(raw, parse_float=Number)  # LLVM decimal spellings are part of the seal preimage.
    p = loads(raw)
    seal = reseal(words)
    need(p['emit_sha256'] == seal and p['parameter_space_sha256'] == hashlib.sha256(wire).hexdigest() and
         p['source'] == sha(source) and p['input_spec'] == sha(spec), 'unbound plan, parameters, source or ports')
    # Compare the package with the checked MLIR carrier, independently of compile.json.
    header = (pub/'checked.mlir').read_text(encoding='utf-8').split('\n',1)[0]
    need(header.startswith('module attributes {') and header.endswith('} {'), 'missing checked module header')
    for key,value in [('stage',b'checked'),('source',source.read_bytes()),('ports',spec.read_bytes()),
                      ('parameter_space',wire),('plan',canonical(words).encode()),('seal',seal.encode())]:
        need(replace_attr(header,key,value) == header, 'checked carrier mismatch: '+key)
    release = read('compile.json')
    expected = dict(schema='snabf.native-compile.v1', frontend='native-linalg', mode='keep-source',
                    selected_mode='keep-source', emit_sha256=seal, source_sha256=p['source'], input_spec_sha256=p['input_spec'],
                    engineering_upper=p['engineering_upper'], probabilistic_cert_issued=False, emitted_go=True)
    need(digest(release) == digest(expected), 'unbound compile receipt')
    need(type(p['ring']) is int and p['ring'] in cfg.rings, 'selected ring outside request')
    cap = caps[str(p['ring'])]
    dag = verify_plan(p, cfg, cap)
    proof = read('security.json')
    minima = concrete_security(p, cfg, cap, proof, oracle)
    return p, dag, cap, proof, minima


def replay_precision(p, cfg, source, slots_file):
    sink = p['edges'][p['sink']]
    result = replay_slots('single_gelu',source,slots_file,seal=p['emit_sha256'],ring=p['ring'],
                          level=sink['level'],slots=p['slots'],scale=sink['meta'])
    need(result['inputs'] == 64 and result['slots_checked'] == 64*cfg.slots and
         0 <= result['linf'] < 2**-cfg.precision_bits, 'failed requested physical-slot precision')
    return result


if __name__ == '__main__':
    import argparse
    from security_cache import measure
    ap = argparse.ArgumentParser(description='Cache-only independent replay of a production N2 cell; no admission from a summary.')
    for key in ('public','cache','slots-jsonl'):
        ap.add_argument('--'+key, type=Path, required=True)
    ap.add_argument('--alpha', type=int, choices=(1,2), required=True)
    ap.add_argument('--mode', choices=('narrow','wide'), required=True)
    args = ap.parse_args()
    cfg = CellRequest(args.alpha, args.mode)
    src = Path(__file__).with_name('native_import')/'c1-single.mlir'
    p, dag, cap, _, minima = replay_public(args.public,cfg,src,src.with_name('c1.inputs.json'),
                                          lambda rows:measure(rows,args.cache,None))
    print(json.dumps(dict(ring=p['ring'], cap_bits=cap, scale=p['scale'], scale_window=cfg.scale_window,
                          ordered_basis_sha256=digest([p['q'],p['p']]), dag=dag, concrete_security=minima,
                          engineering_upper=p['engineering_upper'], precision=replay_precision(p,cfg,src,args.slots_jsonl),
                          probabilistic_cert_issued=False), sort_keys=True, allow_nan=False))
