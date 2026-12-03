"""Linux product gate: bind both shipped ELF files to their own CMake targets.

Trust the clean source checkout, build host/toolchain and configured LLVM/HiGHS
SDKs. Unknown link syntax, missing build evidence and unresolved DSOs are errors.
This is independent of the runtime exec trace and Go module/dependency checks.
"""
import hashlib
import json
import os
from pathlib import Path
import re
import shlex
import subprocess
import sysconfig
import tempfile


OPT = 'snabf-native-opt'
GEN = 'snabf-ckks-codegen'
EMBED = 'HeirEmbedded'
DIA = 'SNABFHeirDialects'
LOW = 'SNABFHeirLattigoLowering'
ART = 'snabf_ckks_artifact'
GEN_TARGETS = {GEN, DIA, LOW, ART, 'snabf_parameter_space', 'snabf_encmatvec_noise'}
OPT_TARGETS = (GEN_TARGETS - {GEN}) | {OPT, 'snabf_native_product', 'snabf_native_arithmetic',
    'snabf_native_linear', 'snabf_native_linalg_import', 'snabf_ir', 'snabf_planner',
    'snabf_pass2', 'snabf_pass3', 'snabf_pass4', 'snabf_fullslot', 'snabf_affine_interval',
    'snabf_exact_scale', 'snabf_scale_math', 'snabf_encmatvec_plan'}
DIR = {t: EMBED for t in (GEN, DIA, LOW, ART)}
DIR.update({t: 'ir' for t in (OPT, 'snabf_native_product', 'snabf_native_arithmetic',
                               'snabf_native_linear', 'snabf_native_linalg_import', 'snabf_ir')})
SYSTEM = re.compile(r'(?:ld-linux[\w-]*|lib(?:c|m|dl|rt|pthread|stdc\+\+|gcc_s|gmp(?:xx)?|mpfr|mpfi|'
                    r'z|zstd|z3|xml2|edit|ffi|tinfo|bsd|icu\w+|lzma|md|asan|ubsan|atomic|unwind))\.so(?:\.[\w.-]+)?$')
LLVM = re.compile(r'lib(?:LLVM|MLIR)[\w.+-]*\.(?:a|so(?:\.[\w.-]+)?)$')
GEN_FORBID = re.compile(r'SNABFCompiler|snabf::(?:pass[1-4]|planner|estimator)::|EncMatvecPlanner|'
                        r'PinnedEstimator|ParameterMILP|lattice.estimator|(?:llvm::json|nlohmann|rapidjson|Json)::|'
                        r'\b(?:json_(?:object|tokener|load|dump|parse)\w*|cJSON_\w+)\b', re.I)
SYSROOTS = tuple(Path(p).resolve() for p in ('/usr/lib', '/lib', '/lib64', '/usr/lib64'))


def need(ok, message):
    if not ok:
        raise ValueError('native link audit: ' + str(message))


def digest(data):
    return hashlib.sha256(data).hexdigest()


def run(*args, **kw):
    return subprocess.check_output(args, **kw)


def block(text, key):
    hits = re.findall(r'^set\(' + key + r'\s+(.*?)\)', text, re.M | re.S)
    need(len(hits) == 1, 'missing/ambiguous CMake field ' + key)
    return shlex.split(hits[0])


def field(argv, key):
    need(argv.count(key) == 1 and argv.index(key) + 1 < len(argv), 'ambiguous ' + key)
    return argv[argv.index(key) + 1]


def physical(path):
    # Normalize ../ in CMake's legitimate relative paths, but do not bless a
    # symlinked first-party archive, object, build rule or translation unit.
    p = Path(os.path.abspath(path))
    need(p == p.resolve(strict=True), 'aliased first-party path: ' + str(p))
    return p


def generator_symbols(target, symbols):
    if target == GEN:
        hit = GEN_FORBID.search(symbols)
        need(not hit, 'forbidden standalone codegen symbol: ' + (hit[0] if hit else ''))


class Provenance:
    def __init__(self, root, opt):
        self.root, self.build = Path(root).resolve(strict=True), physical(opt).parents[1]
        self.src = self.root/'src/compiler'
        self.cache = dict(re.findall(r'^([^/#:\n]+):\w+=(.*)$', (self.build/'CMakeCache.txt').read_text(), re.M))
        need(Path(self.cache['CMAKE_HOME_DIRECTORY']).resolve(strict=True) == self.src and
             self.cache['CMAKE_GENERATOR'] == 'Unix Makefiles' and physical(opt) == self.build/'ir'/OPT,
             'wrong source/build/target binding')
        self.sdk = Path(self.cache['SNABF_MLIR_ROOT']).resolve(strict=True)
        # Debian also ships the SDK's versioned ELF implementations next to its
        # llvm-N directory. A symlink to some other prefix is not an SDK DSO.
        sdk_dirs = {self.sdk/'lib',self.sdk.parent/sysconfig.get_config_var('MULTIARCH')}
        self.sdk_dsos = {q for n in ('LLVM','MLIR') for p in (self.sdk/'lib').glob('lib'+n+'.so*')
                         for q in [p.resolve(strict=True)] if q.parent in sdk_dirs}
        self.highs = Path(self.cache['highs_DIR']).resolve(strict=True).parents[2]
        self.includes = tuple(p.resolve(strict=True) for p in (self.sdk/'include',self.sdk/'include/llvm',
                              self.sdk/'include/llvm-c',self.highs/'include',Path('/usr/include'),Path('/usr/lib/gcc')))
        self.cxx = Path(self.cache['CMAKE_CXX_COMPILER']).resolve(strict=True)
        need(self.cxx.is_relative_to('/usr') and re.fullmatch(r'[\w.+-]*(?:g\+\+|clang(?:\+\+)?)(?:-[\d.]+)?',self.cxx.name), 'unrecognized C++ driver')
        run('git', '--no-optional-locks', '-C', self.root, 'diff', '--quiet', 'HEAD', '--', 'src/compiler')
        self.tracked = set(os.fsdecode(run('git','-C',self.root,'ls-files','-z','--','src/compiler')).split('\0'))
        self.objects, self.archives, self.rules, self.checked_headers = {}, {}, {}, set()
        self.commands = {}
        for row in json.loads(physical(self.build/'compile_commands.json').read_bytes()):
            cwd = Path(row['directory'])
            args = row.get('arguments') or shlex.split(row['command'])
            obj = Path(os.path.abspath(cwd / field(args,'-o')))
            need(obj not in self.commands, 'ambiguous compile command: ' + str(obj))
            self.commands[obj] = (cwd, args, cwd/row['file'])
        lists = physical(self.src/EMBED/'SourceLists.cmake').read_text()
        self.exact = {DIA: {self.src/EMBED/s for s in block(lists,'dialect_src')},
                      LOW: {self.src/EMBED/s for s in block(lists,'lower_src')},
                      ART: {self.src/EMBED/f for f in ('ArtifactContract.cpp','ArtifactPolicy.cpp')},
                      GEN: {self.src/EMBED/'ServerBackend.cpp'},
                      'snabf_parameter_space': {self.src/'ir/CryptoParameterSpace.cpp'},
                      'snabf_encmatvec_noise': {self.src/'ir/EncMatvecNoise.cpp'}}

    def targetdir(self, target):
        return self.build/DIR.get(target,'')/'CMakeFiles'/(target+'.dir')

    def dependency(self, path):
        if path in self.checked_headers:
            return
        p = Path(path).resolve(strict=True)
        if p.is_relative_to(self.root) and not p.is_relative_to(self.build):
            need(str(p.relative_to(self.root)) in self.tracked, 'untracked compiler input ' + str(p))
        elif p.is_relative_to(self.build):
            need((p.suffix == '.inc' and (p.is_relative_to(self.build/'ir') or p.is_relative_to(self.build/EMBED/'inc')))
                 or p == self.build/'ir/NativeHelpers.cpp', 'unrecognized generated input ' + str(p))
        else:
            bases = [base for base in self.includes if p.is_relative_to(base)]
            need(any(not any('heir' in part.lower() for part in p.relative_to(base).parts) for base in bases),
                 'external translation/header input ' + str(p))
        self.checked_headers.add(path)

    def object_sources(self, target):
        if target in self.rules:
            return self.rules[target]
        td = self.targetdir(target)
        tx = physical(td/'DependInfo.cmake').read_text()
        deps = block(tx,'CMAKE_DEPENDS_DEPENDENCY_FILES')
        need(deps and len(deps)%4 == 0, 'no CMake source evidence for ' + target)
        recipes = {}
        for line in physical(td/'build.make').read_text().splitlines():
            if not line.startswith('\t') or ' -c ' not in line:
                continue
            args = shlex.split(line); cwd = self.build
            if args[:1] == ['cd']:
                need(args[2] == '&&', 'unexpected Make recipe'); cwd = Path(args[1]); args = args[3:]
            obj = physical(cwd/field(args,'-o'))
            need(obj not in recipes and Path(args[0]).resolve() == self.cxx, 'ambiguous compiler recipe')
            recipes[obj] = physical(cwd/field(args,'-c'))
        result = {}
        for s,o,_,d in zip(deps[::4],deps[1::4],deps[2::4],deps[3::4]):
            obj = physical(self.build/o); source = physical(s)
            need(obj.is_relative_to(td) and obj.name.endswith('.o') and obj not in result, 'unowned object: '+o)
            rel = obj.relative_to(td).as_posix()[:-2].replace('__/', '../')
            expected = (self.src/DIR.get(target,'')/rel).resolve()
            if (target,rel) == ('snabf_native_arithmetic','NativeHelpers.cpp'):
                expected = self.build/'ir/NativeHelpers.cpp'; helper = self.src/'Target/Lattigo'
                need(source == expected and source.read_bytes() == (helper/'NativeHelpers.cpp.in').read_bytes().replace(
                     b'@NATIVE_SINGLE_RUNTIME@',(helper/'native_single.go.in').read_bytes()), 'unbound generated helper')
            else:
                need(source.is_relative_to(self.src) and str(source.relative_to(self.root)) in self.tracked, 'external/untracked translation unit: '+s)
                need(not source.is_relative_to(self.src/EMBED) or target in (DIA,LOW,GEN,ART), 'unowned embedded unit: '+s)
            need(source == expected and recipes.get(obj) == source, 'wrong Make translation unit: '+s)
            cwd,args,decl = self.commands[obj]
            need(physical(decl) == physical(cwd/field(args,'-c')) == source and Path(args[0]).resolve() == self.cxx,
                 'wrong compilation database translation unit: '+s)
            dep = physical(self.build/d); need(dep == Path(str(obj)+'.d'), 'unowned depfile')
            rule = dep.read_text().replace('\\\n',' ').splitlines()[0]
            left, sep, rhs = rule.partition(':'); headers = shlex.split(rhs)
            need(sep and physical(self.build/left.strip()) == obj and headers and physical(headers[0]) == source, 'actual compiler primary input: '+s)
            for h in headers:
                self.dependency(str(cwd/h))
            result[obj] = source
        need(set(recipes) == set(result), 'Make/DependInfo object set: '+target)
        if target in self.exact:
            need(set(result.values()) == self.exact[target], 'unauthorized CMake translation-unit set: '+target)
        self.rules[target] = result
        return result

    def archive(self, path, target, allowed):
        td = self.targetdir(target); cwd = td.parents[1]
        need(physical(path) == cwd/('lib'+target+'.a') and target in allowed, 'incorrect archive provenance: '+str(path))
        if target in self.archives:
            return self.archives[target]
        ar, ranlib = (Path(self.cache[k]).resolve(strict=True) for k in ('CMAKE_AR','CMAKE_RANLIB'))
        rows = [shlex.split(x) for x in physical(td/'link.txt').read_text().splitlines() if x.strip()]
        need(len(rows)==2 and Path(rows[0][0]).resolve()==ar and rows[0][1:3]==['qc',path.name]
             and rows[1]==[self.cache['CMAKE_RANLIB'],path.name] and ranlib.is_relative_to('/usr')
             and ar.is_relative_to('/usr'), 'unsupported archive recipe: '+target)
        members = [physical(cwd/f) for f in rows[0][3:]]
        names = [f.name for f in members]
        need(names and len(set(names))==len(names) and run('/usr/bin/ar','t',path,text=True).splitlines()==names,
             'actual archive member list differs: '+target)
        owners = [target] + (['snabf_scale_math'] if target in ('snabf_exact_scale','snabf_fullslot') else [])
        declared = {obj:src for owner in owners for obj,src in self.object_sources(owner).items()}
        need(set(members)==set(declared), 'archive/declared object set differs: '+target)
        witness = {}
        for obj in members:
            data = obj.read_bytes()
            need(data.startswith(b'\x7fELF') and run('/usr/bin/ar','p',path,obj.name)==data,
                 'actual archive member differs from compiled object: '+str(obj))
            witness[obj.name] = {'source':str(declared[obj]),'sha256':digest(data)}
        self.archives[target] = {'path':str(path),'sha256':digest(path.read_bytes()),'members':witness}
        return self.archives[target]

    def dependency_targets(self, target, allowed):
        seen = set()
        def visit(t):
            if t in seen:
                return
            seen.add(t)
            text = physical(self.targetdir(t)/'DependInfo.cmake').read_text()
            for file in block(text,'CMAKE_TARGET_LINKED_INFO_FILES'):
                dep = Path(file).parent.name.removesuffix('.dir')
                need(dep in allowed and physical(file) == self.targetdir(dep)/'DependInfo.cmake', 'indirect target '+file)
                visit(dep)
        visit(target)
        return seen

    def external(self, path, *, runtime=False):
        path = Path(path); real = path.resolve(strict=True)
        sdk_lib = (self.sdk/'lib').resolve()
        if LLVM.fullmatch(path.name) and LLVM.fullmatch(real.name):
            if (path.parent.resolve() == sdk_lib and real.parent == sdk_lib) or (
                    real in self.sdk_dsos and path.parent.resolve() in {sdk_lib,real.parent}):
                return
        if not runtime and path == self.highs/'lib/libhighs.a' and path == real:
            return
        need(SYSTEM.fullmatch(path.name) and SYSTEM.fullmatch(real.name) and
             any(real.is_relative_to(x) for x in SYSROOTS) and any(path.parent.resolve().is_relative_to(x) for x in SYSROOTS),
             'external or unapproved library: '+str(path))

    def audit_binary(self, target, out):
        allowed = GEN_TARGETS if target==GEN else OPT_TARGETS
        td = self.targetdir(target); cwd = td.parents[1]; exe = physical(cwd/target)
        link = physical(td/'link.txt').read_text(); rows = link.splitlines()
        need(len(rows)==1, 'multi-command executable link'); argv = shlex.split(rows[0])
        need(Path(argv[0]).resolve(strict=True)==self.cxx and field(argv,'-o')==target, 'invalid link recipe '+target)
        oi = argv.index('-o'); archives = {}; objects = set(); direct = self.object_sources(target)
        for i,arg in enumerate(argv[1:],1):
            if i in (oi,oi+1):
                continue
            if arg.startswith('-Wl,-rpath,'):
                paths = arg[len('-Wl,-rpath,'):].split(':')
                need(all(p and Path(p).resolve(strict=True) in {(self.sdk/'lib').resolve(),*SYSROOTS} for p in paths), 'external rpath: '+arg); continue
            if arg == '-Wl,--exclude-libs,libSNABFHeirDialects.a:libSNABFHeirLattigoLowering.a' and target==GEN:
                continue
            if (re.fullmatch(r'-(?:O[0-3sg]|DNDEBUG|g[0-3]?|fno-omit-frame-pointer|fsanitize=(?:address|undefined)(?:,(?:address|undefined))*|pthread|rdynamic)',arg)
                    or arg=='-ldl'):
                continue
            need(not arg.startswith(('-','@')) and Path(arg).suffix in ('.a','.o','.so') or
                 (not arg.startswith(('-','@')) and re.search(r'\.so\.[\d.]+$',arg)), 'unresolved linker input: '+arg)
            # Classify the explicit spelling AND the canonical destination. A same-
            # named external archive never becomes a local one by resolving its link.
            p = Path(os.path.abspath(cwd/arg))
            if p.is_relative_to(self.build):
                if p.suffix=='.o':
                    need(physical(p) in direct, 'unattributed executable object '+arg); objects.add(p)
                else:
                    t = p.name.removeprefix('lib').removesuffix('.a')
                    need(p.name=='lib'+t+'.a' and t in allowed, 'local library outside target boundary: '+arg)
                    archives[t] = self.archive(p,t,allowed)
            else:
                self.external(p)
        deps = self.dependency_targets(target,allowed)
        need(objects==set(direct) and deps-{target,'snabf_scale_math'}==set(archives),'linked graph differs from CMake closure: '+target)
        required = GEN_TARGETS-{GEN} if target==GEN else {DIA,'snabf_native_product'}
        need(required <= set(archives), 'missing required archive: '+target)

        # Validate that these specific bytes were actually linked. No compiler
        # frontend, script, response file or opaque linker option is replayed.
        with tempfile.TemporaryDirectory(prefix='verify-link-', dir=out) as scratch:
            rebuilt = Path(scratch)/target; argv[oi+1] = str(rebuilt)
            run(*argv,cwd=cwd,env={'PATH':os.defpath,'LC_ALL':'C','TMPDIR':scratch},stderr=subprocess.STDOUT)
            binary_hash = digest(exe.read_bytes())
            need(digest(rebuilt.read_bytes())==binary_hash,'ELF differs from audited link inputs: '+target)

        # ldd resolves the whole DSO closure, not just this executable's DT_NEEDED.
        ldd = run('/usr/bin/ldd',exe,text=True)
        runtime = {}
        for raw in ldd.splitlines():
            line = raw.strip(); m = re.fullmatch(r'(?:(\S+) => )?(\S+) \(0x[0-9a-fA-F]+\)',line)
            need(m,'unresolved DSO: '+line)
            if not m[1] and re.fullmatch(r'linux-vdso\.so\.\d+',m[2]):
                continue
            file = Path(m[2]); need(file.is_absolute() and (not m[1] or m[1]==file.name),'unresolved DSO origin: '+line)
            self.external(file,runtime=True); runtime[file.name] = str(file.resolve())
        elf = run('/usr/bin/readelf','-dW',exe,text=True)
        needed = re.findall(r'\(NEEDED\).*?\[([^]]+)\]',elf)
        need(needed and all(x in runtime for x in needed), 'unbound DT_NEEDED: '+target)
        if target==OPT:
            need(any(x.startswith('libMLIR.so') for x in runtime),'missing optimizer MLIR DSO')
        symbols = run('/usr/bin/nm','-C',exe,text=True)
        need(re.search(r'^[0-9a-fA-F]+ T main$',symbols,re.M),'stripped or missing ELF symbol evidence: '+target)
        generator_symbols(target,symbols)
        prefix = '' if target==OPT else GEN+'-'
        for name,data in (('link.txt',link),('ldd.txt',ldd),('readelf.txt',elf)):
            (out/(prefix+name)).write_text(data)
        return dict(sha256=binary_hash, elf=str(exe), relink_identical=True,
                    archives=archives, direct_objects={str(o):str(s) for o,s in direct.items()},
                    runtime=runtime, needed=needed, nm_sha256=digest(symbols.encode()),
                    codegen_symbol_boundary_checked=target==GEN)


def audit_pair(root, opt, out):
    need(not any(os.environ.get(k) for k in ('LD_PRELOAD','LD_AUDIT')), 'loader injection not permitted')
    p = Provenance(root,opt)
    results = {t:p.audit_binary(t,Path(out)) for t in (OPT,GEN)}
    head,tree = run('git','-C',p.root,'rev-parse','HEAD','HEAD^{tree}',text=True).splitlines()
    receipt = dict(schema='snabf.native-link-audit.v1',head=head,tree=tree,cmake_home=str(p.src),
                   build=str(p.build),binaries=results)
    with (Path(out)/'link-audit.json').open('x') as fp:
        json.dump(receipt,fp,indent=2,sort_keys=True); fp.write('\n')
    return results
