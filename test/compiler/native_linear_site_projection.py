"""Source-bound projection test. Fixed security rows are a transport fixture, not an estimate."""

import ast
import json
import re
import subprocess
import sys
import tempfile
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / 'src/tools'))
import native_product as product
from security_cache import digest


def check(ok, message):
    if not ok:
        raise AssertionError(message)


def run(tool, path, *flags, reject=False):
    result = subprocess.run([str(tool), str(path), '--mlir-print-op-on-diagnostic=false', *flags],
                            capture_output=True, text=True, cwd=path.parent)
    if reject:
        check(result.returncode != 0 and '[SNABF_NATIVE_SITE_PROJECTION]' in result.stderr,
              'wrong rejection: ' + result.stderr[:500])
    else:
        check(result.returncode == 0, result.stderr[:500])
    return result.stdout


def fixture(rows, *_):
    return {digest(row): dict(usvp=160., dual_hybrid=150.) for row in rows}


def request(d):
    space = d / 'parameters.json'
    space.write_text(json.dumps(dict(candidate_rings=[16384], alpha_min=1, alpha_max=2,
        max_gadget_trunc_k=0, prime_bits_min=31.5, prime_bits_max=57,
        target_precision_bits=13.25, security_target_bits=130, failure_budget_bits=47,
        secret_dist=dict(kind='UniformTernary', hamming_weight=0, gaussian_sigma=0),
        fresh_error_sigma=3.2, attack_model='ClassicalRough')))
    args = SimpleNamespace(crypto_parameter_space=space, q_count=4, min_slots=16,
                           aux_prime_margin_bits=2, scale_mode='narrow')
    return product.parameter_request(args, fixture)[0]


ENTRIES = [(0, 3, 2.), (1, 0, 3.), (2, 2, 4.), (3, 1, 5.)]


def source(zero):
    rows = [[0.] * 4 for _ in range(4)]
    for i, j, v in ENTRIES:
        rows[i][j] = v
    table = '0.0' if zero else repr(rows)
    return ('''module { func.func @project(%x: tensor<4xf32>) -> tensor<4xf32> {
  %w = arith.constant dense<TABLE> : tensor<4x4xf32>
  %z = arith.constant 0.0 : f32
  %e = tensor.empty() : tensor<4xf32>
  %o = linalg.fill ins(%z : f32) outs(%e : tensor<4xf32>) -> tensor<4xf32>
  %r = linalg.matvec ins(%w, %x : tensor<4x4xf32>, tensor<4xf32>) outs(%o : tensor<4xf32>) -> tensor<4xf32>
  return %r : tensor<4xf32> } }''').replace('TABLE', table).encode()


def one(lines, token):
    hits = [i for i, line in enumerate(lines) if token in line]
    check(len(hits) == 1, f'expected exactly one {token}, got {len(hits)}')
    return hits[0]


def find_role(lines, role):
    return one(lines, f'snabf.site_role = "{role}"')


def verify_table(lines, zero):
    table = lines[find_role(lines, 'derived-normalized-diagonal-table')]
    op = lines[one(lines, '"snabf.lintrans"(')]
    check('snabf.site_input = "arg0"' in op and 'snabf.site_outs = "n3"' in op and
          'snabf.source_weight = "n0"' in op and 'snabf.site_site = "n4"' in op,
          'wrong site/source identities')
    check(('snabf.exact_zero_support' in op) == zero, 'unjustified or missing zero opt-in')
    if zero:
        check('diagonals = array<i64>' in op and 'dense<0.000000e+00>' in table,
              'zero support must have an actual all-zero table and no diagonals')
        return
    matched = re.search(r'sparse<(\[\[.*?\]\]),\s*(\[.*?\])>', table)
    check(matched is not None, 'expected a sparse normalized constant')
    coords, values = [ast.literal_eval(s) for s in matched.groups()]
    check([(i, j, v) for (i, j), v in zip(coords, values, strict=True)] == ENTRIES,
          'logical sparse entries do not equal the independently specified source matrix')
    check('diagonals = array<i64: 0, 14, 15>' in op, 'expected modulo-16 physical rotations')


def mutate(text, fault):
    # Modify only a nested operation, never the module-level receipt or sealed source.
    lines = text.splitlines()
    pos = one(lines, '"snabf.lintrans"(')
    if fault == 'rewire-outs':
        raw = lines[find_role(lines, 'raw-source-outs-storage')].split('=', 1)[0].strip()
        args = re.search(r'"snabf.lintrans"\(([^)]*)\)', lines[pos]); operands = args[1].split(', ')
        check(raw != operands[2], 'no distinct raw/effective SSA values')
        operands[2] = raw
        lines[pos] = lines[pos][:args.start(1)] + ', '.join(operands) + lines[pos][args.end(1):]
    elif fault == 'source-edge':
        pos = one(lines, 'snabf.source_edge = "arg0"')
        lines[pos] = lines[pos].replace('snabf.source_edge = "arg0"', 'snabf.source_edge = "n0"', 1)
    elif fault == 'coefficient':
        pos = find_role(lines, 'derived-normalized-diagonal-table')
        pattern = r'(sparse<\[\[.*?\]\],\s*\[)2\.0+e\+00'
        lines[pos], n = re.subn(pattern, r'\g<1>6.000000e+00', lines[pos], count=1)
        check(n == 1, 'coefficient mutation was not applied')
    else:
        raise ValueError(fault)
    altered = '\n'.join(lines) + '\n'
    check(altered != text, 'mutation was a no-op')
    return altered


def case(tool, d, params, ports, zero):
    d.mkdir()
    src, plan, checked = (d / name for name in ('source.mlir', 'plan.mlir', 'checked.mlir'))
    src.write_text(product.carrier(dict(source=source(zero), ports=ports, stage=b'source',
                                        parameter_space=params)))
    run(tool, src, '--snabf-native-plan=proposal=proposal.json', '-o', str(plan))
    generic = run(tool, plan, '--mlir-print-op-generic')
    verify_table(generic.splitlines(), zero)
    # Supply fixture measurements to the Python adapter only. Both C++ gates below
    # run unmodified, including their source/ports/parameter replay and sealing.
    with patch.object(product, 'measure', fixture):
        evidence = product.screen(json.loads((d / 'proposal.json').read_bytes()), None, None)
    (d / 'security.json').write_text(json.dumps(evidence))
    check_flag = '--snabf-check-plan=native-security=security.json'
    lower_flag = '--snabf-lower-ckks=native-security=security.json native-output='
    run(tool, plan, check_flag, '-o', str(checked))
    run(tool, checked, lower_flag + 'good', '-o', str(d / 'lowered.mlir'))
    check((d / 'good').is_dir(), 'positive lower produced no package')
    sealed = run(tool, checked, '--mlir-print-op-generic')
    for fault in (('rewire-outs',) if zero else ('rewire-outs', 'source-edge', 'coefficient')):
        for stage, text, flag in [('check', generic, check_flag), ('lower', sealed, lower_flag + 'bad-out')]:
            bad = d / f'{fault}-{stage}.mlir'
            bad.write_text(mutate(text, fault))
            run(tool, bad, '-o', '/dev/null')  # Same types; ordinary verifier still accepts.
            run(tool, bad, flag, '-o', '/dev/null', reject=True)
            check(not (d / 'bad-out').exists(), 'rejected lower published output')


def main():
    tool = Path(sys.argv[1]).resolve()
    ports = json.loads((ROOT / 'test/compiler/native_import/c1.inputs.json').read_bytes())
    ports['inputs'][0]['func_symbol'] = 'project'
    with tempfile.TemporaryDirectory() as tmp:
        d = Path(tmp)
        params = request(d)
        for zero in (False, True):
            case(tool, d / ('zero' if zero else 'linear'), params, json.dumps(ports).encode(), zero)


if __name__ == '__main__':
    main()
