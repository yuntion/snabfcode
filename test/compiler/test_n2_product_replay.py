"""Adversarial replay of a two-ring, non-default request. Mock costs are not security evidence."""
import copy
from dataclasses import replace
from fractions import Fraction
import hashlib
import json
import math
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import n2_product_replay as v
from native_product import carrier, parameter_request, screen


class ProductReplay(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory(); self.addCleanup(temp.cleanup)
        self.pub = Path(temp.name)
        (self.pub/'module/planned').mkdir(parents=True)
        self.src = self.pub/'source'; self.src.write_bytes(b'original source\n')
        self.spec = self.pub/'ports'; self.spec.write_bytes(b'original ports\n')
        self.cfg = c = v.CellRequest(2,'wide', rings=(16384,32768), q_count=2, width_min=24.25,
                                      width_max=48.75, precision_bits=15, security_bits=144)
        self.seen = []
        self.n = n = c.rings[1]  # deliberate: selected ring is not the first
        self.costs = {}
        def prime(bits):
            x = (1 << bits)+1
            while not v.ntt_prime(x,n): x += 2*n
            return x
        self.q = q = [prime(32),prime(35)]; self.p = p = [prime(41),prime(43)]
        self.cap = 704
        for role,m in [('Q',math.prod(q)),('QP',math.prod(q+p)),('envelope',1 << self.cap)]:
            r = v.request('source.'+role,n,q,p,m)
            self.costs[v.digest(r)] = {'usvp':145.,'dual_hybrid':144.}
        config = self.pub/'operator.json'; config.write_text(json.dumps(c.space()))
        args = SimpleNamespace(crypto_parameter_space=config,q_count=c.q_count,min_slots=c.slots,
                               aux_prime_margin_bits=c.margin_bits,scale_mode=c.mode)
        self.wire, self.envelopes = parameter_request(args,self.oracle)
        def edge(id,op,level,inputs,**fields):
            return dict(id=id,op=op,level=level,inputs=inputs,shift=0,**fields)
        unit = str(1 << 38)
        self.plan = dict(schema='snabf.native-single-physical.v1',source=v.sha(self.src),input_spec=v.sha(self.spec),
            parameter_space_sha256=hashlib.sha256(self.wire).hexdigest(),probabilistic_cert_issued=False,
            engineering_upper=2**-15,ring=n,slots=c.slots,q=q,p=p,scale=38,sink=2,
            n2_search=dict(alpha=2,scale_mode='wide',min_scale=25,max_scale=48,max_k=0,cap_bits=self.cap,
                           heir_scale_anchor=False,prime_bw=[24.25,48.75],aux_margin_bits=2,linear_entry_policy='co-slot-v1'),
            edges=[edge('x','source',1,[],meta=unit,effective_reference=unit,plain={'requested':unit,'meta':unit,'effective':unit}),
                   edge('k','relin',1,[0],ks_before_round=str(Fraction(10*n*n*(math.prod(q)+1),math.prod(p)))),
                   edge('r','rescale',0,[1],meta='32',dropped_q=[q[1]])])
        with patch('native_product.measure',side_effect=lambda rs,*_:self.oracle(rs)):
            self.proof = screen(dict(plan=self.plan,security_cap=self.cap),None,None)

    def oracle(self, rows):
        result = {}
        for r in rows:
            self.seen.append(r)
            k = v.digest(r)
            if r['role'] == 'n2.search-envelope':
                score = 144. if int(r['modulus']).bit_length()-1 <= 11*(r['ring']//512) else 143.
                result[k] = {'usvp':score+1,'dual_hybrid':score}
            else:
                if k not in self.costs: raise ValueError('unmeasured ordered request')
                result[k] = self.costs[k]
        return result

    def write(self, name, value):
        (self.pub/name).write_text(json.dumps(value))

    def publish(self, plan=None, wire=None, proof=None):
        # Also refresh BOTH checked-carrier copies and the public compile receipt, like a coordinated edit.
        p = copy.deepcopy(self.plan if plan is None else plan)
        wire = self.wire if wire is None else wire
        p['parameter_space_sha256'] = hashlib.sha256(wire).hexdigest()
        p['emit_sha256'] = v.reseal(p)
        raw = v.canonical(p).encode()
        (self.pub/'module/planned/program.json').write_bytes(raw+b'\n')
        fields = dict(source=self.src.read_bytes(),ports=self.spec.read_bytes(),stage=b'checked',
                      parameter_space=wire,plan=raw,seal=p['emit_sha256'].encode())
        (self.pub/'checked.mlir').write_text(carrier(fields).removesuffix('{}\n')+'{\n}\n')
        self.write('compile.json',dict(schema='snabf.native-compile.v1',frontend='native-linalg',mode='keep-source',
                   selected_mode='keep-source',emit_sha256=p['emit_sha256'],source_sha256=p['source'],
                   input_spec_sha256=p['input_spec'],engineering_upper=p['engineering_upper'],probabilistic_cert_issued=False,emitted_go=True))
        self.write('search-envelope.json',self.envelopes)
        self.write('security.json',self.proof if proof is None else proof)

    def replay(self):
        return v.replay_public(self.pub,self.cfg,self.src,self.spec,self.oracle)

    def test_valid_fractional_second_ring_at_targets(self):
        self.publish(); p,_,cap,_,minima = self.replay()
        self.assertEqual((p['ring'],cap,self.cfg.scale_window),(32768,704,(25,48)))
        self.assertEqual(minima,dict(Q=144.,QP=144.,envelope=144.))
        self.assertEqual([r['modulus'] for r in self.seen[-3:]],list(map(str,(math.prod(self.q),math.prod(self.q+self.p),1<<704))))
        self.assertTrue(all(r['q']==self.q and r['p']==self.p for r in self.seen[-3:]))
        self.assertFalse(v.prime_in_window((1<<59)+1,24.25,59.0))
        self.assertFalse(v.prime_in_window((1<<55)-1,55.0,59.5))

    def test_ring_map_and_probe_transcript(self):
        for fault in ('flat','missing','extra','foreign','probe','cap','target','model','order'):
            with self.subTest(fault=fault):
                env = copy.deepcopy(self.envelopes); row = env[str(self.n)]
                if fault == 'flat': env = row
                elif fault == 'missing': del env['16384']
                elif fault == 'extra': env['65536'] = row
                elif fault == 'foreign': env[str(self.n)] = env['16384']
                elif fault == 'probe': row['probes'][0]['attacks']['usvp'] += 1
                elif fault == 'cap': row['cap_bits'] += 64
                elif fault == 'target': row['target_bits'] = 128
                elif fault == 'model': row['probes'][0]['request']['samples'] = 1
                else: row['probes'].reverse()
                self.publish(); self.write('search-envelope.json',env)
                with self.assertRaisesRegex(ValueError,'envelope'): self.replay()

    def test_resealed_request_and_physical_faults(self):
        cases = [('legacy-scale','search profile'),('input-scale','source scale'),('out-scale','selected scale'),
                 ('wrong-wire','unbound plan'),('cap-for-first-ring','search profile'),('Q-width','concrete prime'),
                 ('P-width','concrete prime'),('error','engineering precision'),('type','engineering precision'),
                 ('round','key-switch allowance'),('drop','rescale limb'),('alpha','search profile'),('policy','search profile')]
        for fault,reason in cases:
            with self.subTest(fault=fault):
                p = copy.deepcopy(self.plan); wire = self.wire
                if fault == 'legacy-scale': p['n2_search'].update(min_scale=42,max_scale=49)
                elif fault == 'input-scale': p['scale'] += 1
                elif fault == 'out-scale': p['scale'] = 49
                elif fault == 'wrong-wire': wire = wire.replace(b'ClassicalRough',b'ClassicalMatzov')
                elif fault == 'cap-for-first-ring': p['n2_search']['cap_bits'] = 352
                elif fault == 'Q-width': p['q'][0] = 65537  # valid NTT prime, below requested width
                elif fault == 'P-width': p['p'][0] = 1125899908022273  # valid NTT prime above requested width
                elif fault == 'error': p['engineering_upper'] = math.nextafter(2**-15,1.)
                elif fault == 'type': p['engineering_upper'] = False
                elif fault == 'round': p['edges'][1]['ks_before_round'] = '1'
                elif fault == 'drop': p['edges'][2]['dropped_q'] = [p['q'][0]]
                elif fault == 'alpha': p['n2_search']['alpha'] = 1
                else: del p['n2_search']['linear_entry_policy']
                self.publish(p,wire)
                with self.assertRaisesRegex(ValueError,reason): self.replay()

    def test_coordinated_order_changes_require_new_measurement(self):
        # Products, widths, margin and full-level digit allowance do not distinguish these permutations.
        for basis in ('q','p'):
            with self.subTest(basis=basis):
                p,proof = copy.deepcopy(self.plan),copy.deepcopy(self.proof)
                p[basis].reverse(); proof[basis].reverse()
                p['edges'][2]['dropped_q'] = [p['q'][1]]
                self.publish(p,proof=proof)
                with self.assertRaisesRegex(ValueError,'unmeasured ordered request'): self.replay()

    def test_all_roles_need_exact_modulus_costs_and_model(self):
        for key in ('estimator','model','secret','error','samples','ring','source','q','p'):
            with self.subTest(header=key):
                proof = copy.deepcopy(self.proof); del proof[key]
                self.publish(proof=proof)
                with self.assertRaisesRegex(ValueError,'security receipt'): self.replay()
        for role in ('Q','QP','envelope'):
            for fault in ('missing','modulus','cost','infinite','subtarget','missing-attack'):
                with self.subTest(role=role,fault=fault):
                    proof = copy.deepcopy(self.proof); row = proof['instances'][role]
                    key = v.digest(v.request('source.'+role,self.n,self.q,self.p,int(row['modulus'])))
                    costs = copy.deepcopy(self.costs)
                    if fault == 'missing': del proof['instances'][role]
                    elif fault == 'modulus': row['modulus'] = str(int(row['modulus'])+1)
                    elif fault == 'cost': row['attacks']['usvp'] += 0.01
                    elif fault == 'infinite': row['attacks']['usvp'] = costs[key]['usvp'] = 'inf'
                    elif fault == 'subtarget': row['attacks']['dual_hybrid'] = costs[key]['dual_hybrid'] = math.nextafter(144.,0.)
                    else: del row['attacks']['dual_hybrid'], costs[key]['dual_hybrid']
                    self.publish(proof=proof)
                    with patch.object(self,'costs',costs), self.assertRaises(ValueError): self.replay()

    def test_duplicate_seal_checked_carrier_and_compile_receipt(self):
        for fault in ('raw-seal','checked-parameters','checked-plan','checked-seal','compile-seal','duplicate','nonfinite'):
            with self.subTest(fault=fault):
                self.publish()
                if fault == 'raw-seal':
                    path = self.pub/'module/planned/program.json'; p = json.loads(path.read_bytes()); p['emit_sha256'] = '0'*64
                    path.write_text(json.dumps(p))
                elif fault.startswith('checked-'):
                    key = {'checked-parameters':'parameter_space','checked-plan':'plan','checked-seal':'seal'}[fault]
                    path = self.pub/'checked.mlir'; path.write_text(v.replace_attr(path.read_text(),key,b'stale'))
                elif fault == 'compile-seal':
                    path = self.pub/'compile.json'; p = json.loads(path.read_bytes()); p['emit_sha256'] = '0'*64
                    path.write_text(json.dumps(p))
                elif fault == 'duplicate':
                    path = self.pub/'security.json'; path.write_text('{"ring":32768,'+path.read_text()[1:])
                else:
                    proof = copy.deepcopy(self.proof); proof['instances']['Q']['attacks']['usvp'] = math.nan
                    self.write('security.json',proof)
                with self.assertRaises(ValueError): self.replay()

    def test_raw_slots_must_beat_operator_target(self):
        self.publish(); p,*_ = self.replay()
        result = dict(inputs=64, slots_checked=64*self.cfg.slots,linf=2**-15)
        for peak,ok in [(2**-15,False),(math.nextafter(2**-15,0),True),(math.nan,False)]:
            with self.subTest(peak=peak), patch.object(v,'replay_slots',return_value=dict(result,linf=peak)):
                if ok: self.assertEqual(v.replay_precision(p,self.cfg,self.src,None)['linf'],peak)
                else:
                    with self.assertRaisesRegex(ValueError,'physical-slot precision'): v.replay_precision(p,self.cfg,self.src,None)
        for change in [dict(precision_bits=11),dict(security_bits=127)]:
            with self.assertRaisesRegex(ValueError,'weakened'): replace(self.cfg,**change)


if __name__ == '__main__':
    unittest.main()
