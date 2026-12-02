"""Step 1, Linux: verify a jailed single-input emitter and test its actual Go stdout.

smoke.py RELEASE PRIVATE_ROOT --program FIXTURE --abi-test TEST_GO \
    --asan-binary SANITIZED --module-dir LOCKED_GO_MODULE [--go GO]

The parent supplies built executables. The release process chroots, changes
directory to / and, if root, drops all supplementary groups and becomes
65534:65534. No name service, /proc, mounts, shell or Go tools in the jail.
"""

import argparse
import hashlib
import json
import mmap
import os
from pathlib import Path
import re
import shutil
import stat
import struct
import subprocess
import tempfile
from urllib.parse import urlsplit


INPUT = 'program.ckks.mlir'
MODULE = 'github.com/tuneinsight/lattigo/v6'
VERSION = 'v6.2.0'
MODULE_SUM = 'h1:HZrksD5u87bOr/4hWHI1Jhps14Tafdvb84Fxmi3dou0='
GOMOD_SUM = 'h1:GggYhNDBTIsKOB5AVOdt6qdmqhZqXu7uDyiXQYQANlY='
FAULT = re.compile(rb'Sanitizer|runtime error:|LLVM ERROR:|Assertion .* failed', re.I)


def sha(data):
    return hashlib.sha256(data).hexdigest()


def file_sha(path):
    h = hashlib.sha256()
    with path.open('rb') as f:
        for chunk in iter(lambda: f.read(1 << 20), b''):
            h.update(chunk)
    return h.hexdigest()


def elf_interp(binary):
    """The kernel opens PT_INTERP by absolute pathname, ignoring LD_LIBRARY_PATH."""
    with binary.open('rb') as f:
        ident = f.read(16)
        if ident[:4] != b'\x7fELF' or ident[4] not in (1, 2) or ident[5] not in (1, 2):
            raise ValueError(f'not a supported ELF: {binary}')
        end = '<' if ident[5] == 1 else '>'
        is64 = ident[4] == 2
        eh = struct.Struct(end + ('HHIQQQIHHHHHH' if is64 else 'HHIIIIIHHHHHH'))
        ph = struct.Struct(end + ('IIQQQQQQ' if is64 else 'IIIIIIII'))
        e = eh.unpack(f.read(eh.size))
        offset, size, count = e[4], e[8], e[9]
        if size < ph.size or count == 0xffff:
            raise ValueError(f'unsupported ELF program header table: {binary}')
        for i in range(count):
            f.seek(offset + i * size)
            p = ph.unpack(f.read(ph.size))
            if p[0] == 3:  # PT_INTERP
                f.seek(p[2] if is64 else p[1])
                name = f.read(p[5] if is64 else p[4])
                if not name.endswith(b'\0') or b'\0' in name[:-1]:
                    raise ValueError('malformed ELF interpreter')
                return Path(os.fsdecode(name[:-1]))
    return None


def instrumented(binary):
    with binary.open('rb') as f, mmap.mmap(f.fileno(), 0, access=mmap.ACCESS_READ) as image:
        return image.find(b'__asan_init\0') >= 0 and image.find(b'__asan_report_') >= 0


def stage_loader(root, binary, ldpath):
    interp = elf_interp(binary)
    staged = {}

    def install(virtual, source):
        v = Path(virtual)
        if not v.is_absolute() or '..' in v.parts or v == Path('/'):
            raise ValueError(f'unsafe ELF dependency name {v}')
        src = Path(source).resolve(strict=True)
        if v in staged:
            if src != staged[v]:
                raise ValueError(f'ambiguous dependency {v}: {staged[v]} vs {src}')
            return
        dst = root / v.relative_to('/')
        dst.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(src, dst)
        dst.chmod(0o555)
        staged[v] = src

    if interp:
        install(interp, interp)
        # ldd uses the build host's loader search path. The child uses only the
        # in-jail SONAME directory, including libraries found in a private SDK.
        r = subprocess.run(['ldd', str(binary)], env={'LC_ALL': 'C', 'PATH': os.defpath,
                           'LD_LIBRARY_PATH': ldpath}, capture_output=True, text=True,
                           check=True, timeout=60)
        for line in r.stdout.splitlines():
            entry = line.strip()
            if not entry:
                continue
            loc = re.fullmatch(r'(.*?)\s+\(0x[0-9a-fA-F]+\)', entry)
            if not loc:
                raise ValueError(f'ldd failed to resolve: {entry}')
            name, sep, path = loc[1].partition(' => ')
            if not sep and (name.startswith('linux-vdso') or name.startswith('linux-gate')):
                continue
            source = Path(path if sep else name)
            if not source.is_absolute():
                raise ValueError(f'unsupported ldd entry: {entry}')
            if Path(name).is_absolute():
                install(name, source)  # interpreter or absolute DT_NEEDED
            elif '/' in name:
                raise ValueError(f'unsupported relative DT_NEEDED {name}')
            install(Path('/runtime') / Path(name).name, source)
    return {str(k): str(v) for k, v in sorted(staged.items())}


def one(text, old, new):
    if text.count(old) != 1:
        raise ValueError(f'expected exactly one fixture fragment {old!r}')
    return text.replace(old, new, 1)


def test_cases(text):
    def change(old, new):
        return one(text, old, new)

    bound = 'snabf.abs_bound = 1.0 : f64'
    exact = 'snabf.scale_exact'
    hi = str(1 << 45)
    product = str(1 << 90)
    quotient = product + '/35184372121601'
    arg = 'snabf.freshness = "fresh-pk", ' + bound
    mul = '%t0 = ckks.mul %w0, %x'
    rel = '%r0 = ckks.relinearize %t0 <from_basis = [0, 1, 2], to_basis = [0, 1]>'
    rs = '%out = ckks.rescale %sum <to_ring = #lo>'
    ret = 'return %out : !out'
    if text.count(arg) != 2:
        raise ValueError('fixture must have exactly two fresh-pk contracts')
    audited = text.replace(arg, arg + f', {exact} = "{hi}"')
    for op, value in [(mul, product), (rel, product), (rs, quotient)]:
        audited = one(audited, op + ' :', op + f' {{{exact} = "{value}"}} :')
    audited = one(audited, '}) -> !out {', f'}}) -> (!out {{{exact} = "{quotient}"}}) {{')

    # Genuine HEIR i32 limbs. round(log2(97))=7, not the default exponent 8.
    small = text.replace('562949952847873', '65537').replace('35184372121601', '97')
    small = small.replace('1152921504606994433', '257').replace(' : i64', ' : i32')
    small = small.replace('x**8192', 'x**16').replace('logN = 13', 'logN = 4')
    small = small.replace(' = 45', ' = 8').replace(' = 90', ' = 16')
    small = one(small, '!out = !lwe.lwe_ciphertext<encoding = #s,',
                '#after = #lwe.inverse_canonical_encoding<scaling_factor = 9>\n'
                '!out = !lwe.lwe_ciphertext<encoding = #after,')

    # Equal result type and HEIR annotation (level 0, log=90), but the values
    # at the final add carry (2^90/q1)^2 and 2^135/q1 respectively.
    types = '''#s135 = #lwe.inverse_canonical_encoding<scaling_factor = 135>
#low3 = #lwe.ciphertext_space<ring = #lo, encryption_type = mix, size = 3>
!lowMul = !lwe.lwe_ciphertext<encoding = #ss, ciphertext_space = #low3, key = #k, modulus_chain = #c0>
!lowRel = !lwe.lwe_ciphertext<encoding = #ss, ciphertext_space = #res, key = #k, modulus_chain = #c0>
!hiMul = !lwe.lwe_ciphertext<encoding = #s135, ciphertext_space = #abc, key = #k, modulus_chain = #c1>
!hiRel = !lwe.lwe_ciphertext<encoding = #s135, ciphertext_space = #ab, key = #k, modulus_chain = #c1>
'''
    fork = change('module attributes', types + 'module attributes')
    fork = one(fork, '}) -> !out {', '}) -> !lowRel {')
    fork = one(fork, ret, '''%square = ckks.mul %out, %out : (!out,!out) -> !lowMul
    %left = ckks.relinearize %square <from_basis = [0, 1, 2], to_basis = [0, 1]> : (!lowMul) -> !lowRel
    %cube = ckks.mul %sum, %x : (!rel,!ct) -> !hiMul
    %high = ckks.relinearize %cube <from_basis = [0, 1, 2], to_basis = [0, 1]> : (!hiMul) -> !hiRel
    %right = ckks.rescale %high <to_ring = #lo> : !hiRel -> !lowRel
    %joined = ckks.add %left, %right : (!lowRel,!lowRel) -> !lowRel
    return %joined : !lowRel''')
    lowchain = '#c0 = #lwe.modulus_chain<elements = <562949952847873 : i64, 35184372121601 : i64>'
    highout = change('ciphertext_space = #res, key = #k, modulus_chain = #c0>',
                     'ciphertext_space = #ab, key = #k, modulus_chain = #c1>')
    intermediate = '!rel = !lwe.lwe_ciphertext<encoding = #ss, ciphertext_space = #ab, key = #k, modulus_chain = #c1>'
    positives = {'add': text, 'sub': change('%sum = ckks.add', '%sum = ckks.sub'),
                 'audited': audited, 'i32': small}
    bad = {
        'fresh-weight': change(arg + '},', arg.replace('fresh-pk', 'fresh-sk') + '},'),
        'fresh-x': change(arg + '})', arg.replace('fresh-pk', 'fresh-sk') + '})'),
        'key-domain': change('%x: !ct {snabf.key_domain = "domain0"', '%x: !ct {snabf.key_domain = "other"'),
        'bound-missing': change(', ' + bound + '},', '},'),
        'bound-nan': change(bound + '})', 'snabf.abs_bound = 0x7FF8000000000000 : f64})'),
        'binder-marker-on-input': change('}) -> !out {', '}) -> !out attributes {snabf.server_abi} {'),
        'unknown-arg-audit': change(bound + '})', bound + ', snabf.unchecked})'),
        'unknown-result-audit': change('}) -> !out {', '}) -> (!out {snabf.unchecked}) {'),
        'unknown-module-audit': change('{scheme.ckks,', '{scheme.ckks, snabf.unchecked,'),
        'unknown-op-audit': change(mul + ' :', mul + ' {snabf.unchecked} :'),
        'extra-argument': change('}) -> !out {', '}, %extra: !ct) -> !out {'),
        'wrong-input-order': change('func.func @eval(%w: tensor<2x!ct> {' + 'snabf.key_domain = "domain0", ' + arg + '},\n                  %x: !ct',
                                    'func.func @eval(%x: !ct {snabf.key_domain = "domain0", ' + arg + '},\n                  %w: tensor<2x!ct>'),
        'slice-index': change('%j = arith.constant 1', '%j = arith.constant 2'),
        'slice-write': change('%w1 = tensor.extract %w[%j]',
                              '%altered = tensor.insert %x into %w[%i] : tensor<2x!ct>\n    %w1 = tensor.extract %altered[%j]'),
        'ordered-Q': change('Q = [562949952847873, 35184372121601]', 'Q = [35184372121601, 562949952847873]'),
        'switch-Q-only': change('snabf.ks_rns = !qp', 'snabf.ks_rns = !q'),
        'switch-order': change('!qp = !rns.rns<!q0,!q1,!p0>', '!qp = !rns.rns<!q0,!p0,!q1>'),
        'repeated-QP': text.replace('1152921504606994433', '35184372121601'),
        'nonprime-NTT-residue': text.replace('1152921504606994433', '16385'),
        'non-NTT-prime': text.replace('1152921504606994433', '65539'),
        'wrong-ring-degree': text.replace('x**8192', 'x**4096'),
        'wrong-ring-polynomial': text.replace('1 + x**8192', '3 + x**8192'),
        'prime-prefix': change('!base = !rns.rns<!q0>', '!base = !rns.rns<!q1>'),
        'prime-prefix-too-long': change('coefficientType = !base,', 'coefficientType = !q,'),
        'inactive-chain-prime': change(lowchain, lowchain.replace('35184372121601 : i64', '1152921504606994433 : i64')),
        'chain-storage-width': change(lowchain, lowchain.replace(' : i64', ' : i63')),
        'level': change('current = 0>', 'current = 1>'),
        'coherent-wrong-final-level': one(highout, 'to_ring = #lo', 'to_ring = #hi'),
        'intermediate-level': change(intermediate, intermediate.replace('#ab,', '#res,').replace('#c1>', '#c0>')),
        'exhausted-level': change(ret, '%extra = ckks.rescale %out <to_ring = #lo> : !out -> !out\n    return %extra : !out'),
        'intermediate-scale': change(intermediate, intermediate.replace('#ss,', '#s,')),
        'mul-scale': change('scaling_factor = 90>', 'scaling_factor = 89>'),
        'fresh-scale': change('logDefaultScale = 45', 'logDefaultScale = 46'),
        'relin-basis': change(rel, rel.replace('[0, 1, 2]', '[0, 2, 1]')),
        'exact-input': one(audited, f'{exact} = "{hi}"}},', f'{exact} = "{int(hi)+1}"}},'),
        'exact-intermediate': one(audited, rel + f' {{{exact} = "{product}"}}', rel + f' {{{exact} = "{int(product)+1}"}}'),
        'exact-rescale': one(audited, rs + f' {{{exact} = "{quotient}"}}', rs + f' {{{exact} = "{hi}"}}'),
        'exact-result': one(audited, f'(!out {{{exact} = "{quotient}"}})', f'(!out {{{exact} = "{hi}"}})'),
        'equal-log-unequal-exact-add': fork,
    }
    return positives, bad


def exercise(binary, cwd, env, positives, bad, *, jail=False):
    artifact = cwd / INPUT
    if jail:
        # Stage first, then seal *every* directory (including / and the ELF
        # interpreter's parents), independent of the host umask. Only the
        # outside owner rewrites the existing input between subprocesses.
        artifact.touch(exist_ok=False)
        for d in [cwd, *(p for p in cwd.rglob('*') if p.is_dir())]:
            d.chmod(0o555)
    else:
        artifact.touch(exist_ok=False)
    inventory = set(cwd.rglob('*'))

    def enter():
        os.chroot(cwd)
        os.chdir('/')
        if os.geteuid() == 0:
            os.setgroups([])
            os.setgid(65534)
            os.setuid(65534)
            if (os.getresuid() != (65534, 65534, 65534) or
                    os.getresgid() != (65534, 65534, 65534) or os.getgroups()):
                raise PermissionError('could not permanently drop root identity')

    def call(label, ir, rc, args=(INPUT,)):
        raw = ir.encode('utf-8')
        artifact.chmod(0o600)
        artifact.write_bytes(raw)
        artifact.chmod(0o444)
        try:
            r = subprocess.run(['/backend' if jail else str(binary), *args], cwd=cwd,
                               env=env, preexec_fn=enter if jail else None,
                               close_fds=True, stdin=subprocess.DEVNULL, capture_output=True, timeout=90)
        except (OSError, subprocess.SubprocessError) as exc:
            raise RuntimeError(f'{label}: cannot run {binary} (jail={jail}); check the ELF interpreter, '
                               'chroot permission and (when root) group/uid drop permissions') from exc
        if (r.returncode != rc or FAULT.search(r.stderr) or
                (rc != 0 and (r.stdout or not r.stderr.strip())) or
                (rc == 0 and not r.stdout.startswith(b'package planned\n'))):
            raise RuntimeError(f'{label} (jail={jail}): expected exit={rc}, got {r.returncode}, '
                               f'stdout bytes={len(r.stdout)}\n{r.stderr.decode(errors="replace")}')
        if set(cwd.rglob('*')) != inventory or artifact.read_bytes() != raw:
            raise RuntimeError(f'{label}: compiler wrote a sidecar or changed its input')
        if label == 'equal-log-unequal-exact-add' and b'add/sub requires equal' not in r.stderr:
            raise RuntimeError(f'{label}: failed before the exact-scale join: {r.stderr!r}')
        return r.stdout

    emitted = {k: call(k, ir, 0) for k, ir in positives.items()}
    if emitted['add'] != emitted['audited']:
        raise ValueError('checked audit dictionaries changed generated arithmetic')
    if emitted['sub'] == emitted['add'] or b'.SubNew(' not in emitted['sub']:
        raise ValueError('subtract mutation did not change the generated server')
    if b'65537' not in emitted['i32'] or b'562949952847873' in emitted['i32']:
        raise ValueError('i32 parameters did not reach the emitter')
    for name, ir in bad.items():
        call(name, ir, 1)
    for args in [(), ('other.mlir',), (INPUT, 'manifest.json')]:
        call('CLI rejects ' + repr(args), positives['add'], 2, args)
    return emitted


def go_accept(go, module_dir, abi, pkg, compiled, opts):
    pkg.mkdir()
    for f in ('go.mod', 'go.sum'):
        shutil.copyfile(module_dir / f, pkg / f)
    locks = {f: file_sha(pkg / f) for f in ('go.mod', 'go.sum')}
    sums = (pkg / 'go.sum').read_text().splitlines()
    for suffix, value in [('', MODULE_SUM), ('/go.mod', GOMOD_SUM)]:
        if f'{MODULE} {VERSION}{suffix} {value}' not in sums:
            raise ValueError(f'go.sum does not pin the official {MODULE}@{VERSION}{suffix}')
    shutil.copyfile(abi, pkg / 'abi_test.go')
    proxy = opts.go_proxy or os.getenv('GOPROXY', 'off')
    if os.path.isabs(proxy):
        proxy = Path(proxy).resolve(strict=True).as_uri()
    if proxy != 'off' and (urlsplit(proxy).scheme != 'file' or urlsplit(proxy).netloc
                           or ',' in proxy or '|' in proxy):
        if opts.go_proxy:
            raise ValueError('use an offline file proxy, a local directory, or off')
        proxy = 'off'
    env = dict(os.environ, LC_ALL='C', GOWORK='off', GOTOOLCHAIN='local', GOENV='off',
               GOFLAGS='', GO111MODULE='on', GOPROXY=proxy, GOPRIVATE='', GONOPROXY='none',
               GOSUMDB='off', GOVCS='*:off', CGO_ENABLED='0')
    if opts.go_mod_cache:
        env['GOMODCACHE'] = str(opts.go_mod_cache.resolve(strict=True))

    def run(*args):
        r = subprocess.run([go, *args], cwd=pkg, env=env, stdin=subprocess.DEVNULL,
                           capture_output=True, text=True, timeout=600)
        if r.returncode:
            raise RuntimeError(f'go {" ".join(args)}: exit {r.returncode}\n{r.stdout}\n{r.stderr}')
        return r.stdout

    selected = json.loads(run('list', '-mod=readonly', '-m', '-json', MODULE))
    if selected.get('Path') != MODULE or selected.get('Version') != VERSION or 'Replace' in selected:
        raise ValueError(f'unexpected Lattigo module selection: {selected}')
    downloaded = json.loads(run('mod', 'download', '-json', f'{MODULE}@{VERSION}'))
    want = {'Path': MODULE, 'Version': VERSION, 'Sum': MODULE_SUM, 'GoModSum': GOMOD_SUM}
    if any(downloaded.get(k) != v for k, v in want.items()):
        raise ValueError(f'wrong module payload: {downloaded}')
    run('mod', 'verify')  # also rejects a modified extracted module cache
    observations = {}
    for kind in ('add', 'sub'):
        (pkg / 'planned.go').write_bytes(compiled[kind])
        env['STEP1_COMBINE'] = kind
        run('build', '-mod=readonly', '.')  # production build ignores *_test.go
        records = [json.loads(l) for l in run('test', '-mod=readonly', '-count=1', '-json', '.').splitlines()]
        passed = {x.get('Test') for x in records if x['Action'] == 'pass' and 'Test' in x}
        if passed != {'TestSingleFileBackend', 'TestGeneratedEvalCiphertexts'}:
            raise ValueError(f'{kind}: did not execute the ABI and encrypted tests: {passed}')
        observations[kind] = [x['Output'].strip() for x in records if x.get('Test') == 'TestGeneratedEvalCiphertexts'
                              and 'max_abs_error=' in x.get('Output', '')]
        if len(observations[kind]) != 2:
            raise ValueError(f'{kind}: missing encrypted-trial measurements')
    if any(file_sha(pkg / f) != h for f, h in locks.items()):
        raise ValueError('Go tool changed the locked module files')
    return {'toolchain': run('version').strip(), 'module': want, 'locks': locks,
            'test_sha256': file_sha(abi), 'ciphertext_trials': observations}


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('binary', type=Path, help='normal, unsanitized executable')
    p.add_argument('private_root', type=Path, help='private workspace for this run')
    p.add_argument('fixture_arg', type=Path, nargs='?')
    p.add_argument('test_arg', type=Path, nargs='?')
    p.add_argument('--program', '--fixture', type=Path, help='path to the baseline MLIR test input')
    p.add_argument('--abi-test', '--go-test', type=Path, help='path to the Go acceptance test')
    p.add_argument('--test-dir', type=Path, default=Path(__file__).resolve().parent)
    p.add_argument('--module-dir', type=Path, help='directory containing locked go.mod and go.sum')
    p.add_argument('--go', default=os.getenv('STEP1_GO', 'go'))
    p.add_argument('--go-proxy', '--goproxy', help='offline module proxy directory or file URI')
    p.add_argument('--go-mod-cache', type=Path, help='existing offline extracted/download cache')
    p.add_argument('--ld-library-path', default=os.getenv('LD_LIBRARY_PATH', ''),
                   help='host search path for ldd and the out-of-jail sanitizer')
    p.add_argument('--asan-binary', type=Path, default=os.getenv('STEP1_ASAN_BINARY'),
                   help='instrumented build for the required independent out-of-chroot replay')
    opts = p.parse_args()
    if not hasattr(os, 'chroot') or not opts.asan_binary:
        p.error('full Step 1 acceptance requires Linux chroot and --asan-binary')
    if (opts.fixture_arg and opts.program) or (opts.test_arg and opts.abi_test):
        p.error('choose either positional or named test-file arguments for each file')
    base = opts.private_root.resolve(strict=True)
    binary = opts.binary.resolve(strict=True)
    asan = opts.asan_binary.resolve(strict=True)
    fixture = (opts.program or opts.fixture_arg or opts.test_dir / INPUT).resolve(strict=True)
    abi = (opts.abi_test or opts.test_arg or opts.test_dir / 'abi_test.go.in').resolve(strict=True)
    if binary.samefile(asan) or instrumented(binary) or not instrumented(asan):
        p.error('provide distinct normal and address-instrumented ELF builds')
    if not Path('/proc/self/maps').is_file():
        p.error('out-of-chroot ASan/LSan replay requires a real /proc')
    module_dir = opts.module_dir or next((d for d in (*fixture.parents, base / 'src', base)
                                          if (d / 'go.mod').is_file() and (d / 'go.sum').is_file()), None)
    go = shutil.which(opts.go)
    if not module_dir or not go:
        p.error('supply --module-dir with go.mod/go.sum and --go if Go is not in PATH')
    ldpath = ':'.join(str(Path(d).resolve(strict=True)) for d in opts.ld_library_path.split(':') if d)
    raw = fixture.read_bytes()
    positives, bad = test_cases(raw.decode().replace('\r\n', '\n'))
    run = Path(tempfile.mkdtemp(prefix='step1-smoke-', dir=base))
    run.chmod(0o700)
    root, outside = run / 'jail', run / 'asan-input'
    root.mkdir()
    outside.mkdir()
    shutil.copyfile(binary, root / 'backend')
    (root / 'backend').chmod(0o555)
    libs = stage_loader(root, binary, ldpath)
    jail_env = {'LC_ALL': 'C', 'PATH': '/not-present', 'LD_LIBRARY_PATH': '/runtime'}
    emitted = exercise(binary, root, jail_env, positives, bad, jail=True)
    # No inherited suppression/exit-code/log-path options. Do not turn LSan off
    # to make a chroot pass. The instrumented run has the host's real /proc.
    san_env = {'LC_ALL': 'C', 'PATH': os.defpath, 'LD_LIBRARY_PATH': ldpath,
               'ASAN_OPTIONS': 'detect_leaks=1:halt_on_error=1:exitcode=86',
               'LSAN_OPTIONS': 'exitcode=87', 'UBSAN_OPTIONS': 'halt_on_error=1:print_stacktrace=1:exitcode=88'}
    checked = exercise(asan, outside, san_env, positives, bad)
    if emitted != checked:
        raise ValueError('normal and instrumented builds disagree on emitted Go')
    go_evidence = go_accept(go, module_dir, abi, run / 'planned', emitted, opts)
    receipt = {'status': 'pass', 'scope': 'Step 1 single-input backend only', 'input': INPUT,
               'input_sha256': sha(positives['add'].encode()), 'source_fixture_sha256': sha(raw),
               'elf_sha256': file_sha(binary), 'asan_elf_sha256': file_sha(asan),
               'loader_files': libs, 'asan_outside_chroot': True, 'leak_detection': True,
               'emitted_sha256': {k: sha(v) for k, v in emitted.items()},
               'rejected_with_zero_stdout_in_both_runs': sorted(bad), 'go': go_evidence}
    if stat.S_IMODE(run.stat().st_mode) != 0o700:
        raise RuntimeError('outer workspace is not private')
    output = run / 'receipt.json'
    output.write_text(json.dumps(receipt, indent=2) + '\n', encoding='utf-8')
    print(output)


if __name__ == '__main__':
    main()
