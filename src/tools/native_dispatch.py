"""Transport source bytes and crypto policy; only registered C++ IR selects a rule."""
import json
import math
import os
from pathlib import Path
import struct
import subprocess
import tempfile

from native_package import unique_fields
from native_product import ROOT, mlir_string


def policy_attr(a):
    alpha = a.gadget_alpha if a.gadget_alpha is not None else 1
    s = (json.loads(a.crypto_parameter_space.read_bytes(), object_pairs_hook=unique_fields)
         if a.crypto_parameter_space else dict(candidate_rings=[1 << a.log_n] if 4 <= a.log_n <= 20 else [],
             alpha_min=alpha or 1, alpha_max=alpha or 2, max_gadget_trunc_k=a.max_k or 0,
             prime_bits_min=a.prime_bw_min, prime_bits_max=a.prime_bw_max, target_precision_bits=a.precision_bits,
             security_target_bits=a.security_bits, failure_budget_bits=40, fresh_error_sigma=3.2,
             secret_dist=dict(kind='UniformTernary', hamming_weight=0, gaussian_sigma=0), attack_model='ClassicalRough'))
    def integer(x):
        if type(x) is not int or not 0 <= x <= 2**32-1:
            raise ValueError('crypto parameter space: expected uint32')
        return str(x)

    def number(x):
        if type(x) not in (int,float) or not math.isfinite(x) or x != float(x):
            raise ValueError('crypto parameter space: expected finite binary64')
        return '0x'+struct.pack('>d', x).hex()+' : f64'

    def fields(obj, types):
        if not isinstance(obj,dict) or set(obj) != set(types):
            raise ValueError('crypto parameter space: unknown or missing field')
        return '{'+', '.join(k+' = '+encode(obj[k],t) for k,t in types.items())+'}'

    def encode(x,t):
        if isinstance(t,dict): return fields(x,t)
        if t == 'i': return integer(x)+' : i64'
        if t == 'f': return number(x)
        if t == 's' and isinstance(x,str): return mlir_string(x.encode())
        if t == 'a' and isinstance(x,list): return 'array<i64'+(': '+', '.join(map(integer,x)) if x else '')+'>'
        raise ValueError('crypto parameter space: invalid attribute')

    types=dict(candidate_rings='a',alpha_min='i',alpha_max='i',max_gadget_trunc_k='i',
        prime_bits_min='f',prime_bits_max='f',target_precision_bits='f',security_target_bits='f',
        failure_budget_bits='f',fresh_error_sigma='f',attack_model='s',
        secret_dist=dict(kind='s',hamming_weight='i',gaussian_sigma='f'))
    if a.crypto_parameter_space is None and '--log-n' not in a.explicit:
        # No requested ring: let the registered compiler profile supply its
        # full physical capability. The old single-input planner is unchanged.
        s.pop('candidate_rings');types.pop('candidate_rings')
    return fields(s,types)


def compile_registered(a):
    """False is an explicit C++ handoff; verification/planning failure never falls back."""
    try:
        source = a.mlir.read_bytes()
    except FileNotFoundError as exc:
        raise ValueError('[SNABF_NATIVE_PROFILE] native compilation requires an existing MLIR source') from exc
    out = a.out_dir.absolute()
    if out.exists() or out.is_symlink(): raise ValueError('[SNABF_OUTPUT_EXISTS] use a new output directory')
    out.parent.mkdir(parents=True,exist_ok=True)
    ext=Path(os.getenv('SNABF_EXTERN',ROOT/'extern')).resolve()
    sdk=Path(os.getenv('SNABF_MLIR_ROOT',ext/'mlir24/usr/lib/llvm-24')).resolve()
    binary=Path(a.snabf_opt or os.getenv('SNABF_NATIVE_OPT') or
                Path(os.getenv('SNABF_OPT',ROOT/'build/native/ir/snabf-opt')).with_name('snabf-native-opt')).resolve(strict=True)
    env={**os.environ,'LD_LIBRARY_PATH':os.pathsep.join(map(str,(sdk/'lib',sdk.parent/'x86_64-linux-gnu',
            ext/'highs-install/lib',os.getenv('LD_LIBRARY_PATH','')))),
         'LATTICE_ESTIMATOR':str(Path(os.getenv('LATTICE_ESTIMATOR',ext/'lattice-estimator')).resolve())}
    with tempfile.TemporaryDirectory(prefix='.snabf-source-',dir=out.parent) as work:
        tmp=Path(work);publish=tmp/'product';publish.mkdir()
        (tmp/'raw.mlir').write_text('module attributes {snabf.native_source = '+mlir_string(source)+'} {}\n',encoding='ascii')
        (tmp/'policy').write_text(policy_attr(a),encoding='ascii')
        def run(*args):
            subprocess.run([binary,'--mlir-print-op-on-diagnostic=false',*args],cwd=tmp,env=env,check=True)
        run('--snabf-native-plan=policy=policy client-abi=product/client_packing.json source-handoff=handoff',
            'raw.mlir','-o','program.mlir')
        if (tmp/'handoff').exists():
            if (tmp/'handoff').read_bytes()!=b'native-single\n' or list(publish.iterdir()):
                raise ValueError('invalid native source handoff')
            return False
        abi=json.loads((publish/'client_packing.json').read_bytes(),object_pairs_hook=unique_fields)
        if (a.input_spec or (a.input_bound is not None and (a.input_bound!=abi['abs_w'] or a.input_bound!=abi['abs_x']))
                or a.mode=='force-down' or a.cut_profile!='single-live-v1' or a.interval_mode or a.cost_profile or a.cost_hardware_id
                or a.heterogeneous_scales or a.scale_mode or a.source_arithmetic_fraction is not None
                or a.certify_failure_bits is not None or a.certify_failure_prob is not None or a.aux_prime_margin_bits!=2
                or ('--q-count' in a.explicit and len(abi['q'])!=a.q_count)
                or ('--min-slots' in a.explicit and abi['slots']<a.min_slots)):
            raise ValueError('options conflict with the matched source and physical CKKS program')
        run('--snabf-check-plan','program.mlir','-o','product/program.ckks.mlir')
        if a.emit_go:
            backend=Path(os.getenv('SNABF_CKKS_CODEGEN',binary.parent.parent/'HeirEmbedded/snabf-ckks-codegen')).resolve(strict=True)
            code=subprocess.run([backend,'program.ckks.mlir'],cwd=publish,env=env,stdout=subprocess.PIPE,check=True).stdout
            (publish/'planned.go').write_bytes(code)
        publish.rename(out)
        return True
