"""Run with Python -B on Linux; optional real CMake build via SNABF_AUDIT_TEST_OPT."""
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import patch

import native_link_audit as link
import native_process_audit as trace


def execrow(name, rc='0'):
    hx=''.join('\\x%02x'%b for b in os.fsencode(name))
    return 'execve("'+hx+'", [], []) = '+rc+'\n'


class ProcessBoundary(unittest.TestCase):
    def setUp(self):
        t=tempfile.TemporaryDirectory(); self.addCleanup(t.cleanup); self.d=Path(t.name)
        self.root=Path('/usr/bin/true').resolve(); self.end='+++ exited with 0 +++\n'
        self.first=execrow(self.root); self.row=self.d/'task.11'; self.child=self.d/'task.12'

    def read(self): return trace.parse_tree(self.d,self.root,0)

    def test_success_and_failed_attempt(self):
        self.row.write_text(self.first+'vfork() = 12\n'+self.end)
        self.child.write_text(execrow('/no/such/tool','-1 ENOENT (missing)')+execrow('/usr/bin/true')+self.end)
        self.assertEqual(self.read()['attempts'],3)

    def test_forbidden_failed_attempt_and_alias(self):
        self.row.write_text(self.first+'clone(child_stack=NULL, flags=SIGCHLD) = 12\n'+self.end)
        for name in ('heir-opt','heir-translate'):
            self.child.write_text(execrow('/no/such/'+name,'-1 ENOENT (missing)')+self.end)
            with self.assertRaisesRegex(ValueError,'forbidden HEIR'): self.read()
        (self.d/'alias').symlink_to(self.d/'heir-opt')
        self.child.write_text(execrow(self.d/'alias','-1 ENOENT (missing)')+self.end)
        with self.assertRaisesRegex(ValueError,'forbidden HEIR'): self.read()

    def test_unresolved_or_incomplete(self):
        for extra in ('???( <detached ...>', 'execveat(4, "", [], [], AT_EMPTY_PATH) = 0',
                      'execve("truncated"..., [], []) = 0','execve( <unfinished ...>'):
            self.row.write_text(self.first+extra+'\n'+self.end)
            with self.subTest(extra=extra),self.assertRaisesRegex(ValueError,'unresolved'): self.read()
        self.row.write_text(self.first)
        with self.assertRaisesRegex(ValueError,'missing terminal'): self.read()
        self.row.write_text(self.first+'vfork() = 12\n'+self.end)
        with self.assertRaisesRegex(ValueError,'missing child'): self.read()
        self.row.write_text(self.first+self.end); self.child.write_text(self.end)
        with self.assertRaisesRegex(ValueError,'disconnected'): self.read()

    def test_live_grandchild(self):
        if not trace.shutil.which('strace'): self.skipTest('Linux strace required')
        for i,leaf in enumerate(('/usr/bin/true',str(self.d/'heir-opt'))):
            inner='import subprocess; subprocess.run(['+repr(leaf)+'],check=True)'
            outer='import subprocess,sys; subprocess.run([sys.executable,"-c",'+repr(inner)+'],check=True)'
            def capture():return trace.audit_exec([sys.executable,'-c',outer],self.d,os.environ,trace_dir=self.d/str(i))
            if i:
                with self.assertRaisesRegex(ValueError,'forbidden HEIR'): capture()
            else:
                p,r=capture(); self.assertEqual(p.returncode,0); self.assertGreaterEqual(r['trace_files'],3)


class SymbolBoundary(unittest.TestCase):
    def test_independent_consumer_only(self):
        for name in ('SNABFCompiler','snabf::pass3::encmatvec::select','snabf::pass1::Plan',
                     'snabf::pass4::run','PinnedEstimator','llvm::json::Value','nlohmann::basic_json','rapidjson::Document'):
            link.generator_symbols(link.OPT,name)
            with self.subTest(symbol=name),self.assertRaisesRegex(ValueError,'standalone codegen'):
                link.generator_symbols(link.GEN,name)
        link.generator_symbols(link.GEN,'mlir::heir::lattigo::dialect')


@unittest.skipUnless(os.environ.get('SNABF_AUDIT_TEST_OPT'), 'set SNABF_AUDIT_TEST_OPT to the real optimizer')
class RealBuild(unittest.TestCase):
    def setUp(self):
        self.repo=Path(__file__).resolve().parents[2]; self.opt=Path(os.environ['SNABF_AUDIT_TEST_OPT'])
        self.p=link.Provenance(self.repo,self.opt)
        t=tempfile.TemporaryDirectory();self.addCleanup(t.cleanup);self.d=Path(t.name)

    def test_both_real_elfs(self):
        result=link.audit_pair(self.repo,self.opt,self.d)
        self.assertTrue(all(x['relink_identical'] for x in result.values()))
        self.assertTrue(result[link.GEN]['codegen_symbol_boundary_checked'])
        self.assertFalse(result[link.OPT]['codegen_symbol_boundary_checked'])

    def test_same_named_archives_and_external_dsos(self):
        for name in ('libSNABFHeirDialects.a','libSNABFHeirLattigoLowering.a','libHEIR.so','libMLIR.so','libgmp.so'):
            path=self.d/name;path.touch()
            with self.subTest(path=path),self.assertRaisesRegex(ValueError,'external or unapproved'): self.p.external(path)
        self.d.joinpath('borrowed').symlink_to(self.p.build/'HeirEmbedded/libSNABFHeirDialects.a')
        with self.assertRaisesRegex(ValueError,'aliased first-party'):link.physical(self.d/'borrowed')

    def test_indirect_target_and_search_path(self):
        real=Path.read_text; td=self.p.targetdir(link.GEN)
        def replace(path,*args,**kw):
            data=real(path,*args,**kw)
            if path==td/'DependInfo.cmake':data=data.replace(str(self.p.build)+'/HeirEmbedded/CMakeFiles/SNABFHeirDialects.dir',str(self.d)+'/foreign/CMakeFiles/SNABFHeirDialects.dir')
            return data
        with patch.object(Path,'read_text',replace),self.assertRaises((OSError,ValueError)):
            self.p.dependency_targets(link.GEN,link.GEN_TARGETS)
        for flag in ('-Lexternal','-lSNABFHeirDialects','@unverified.rsp','-Wl,-rpath,'+str(self.d),'-Wl,--whole-archive'):
            def recipe(path,*a,**kw):
                data=real(path,*a,**kw);return data.replace(' -o ', ' '+flag+' -o ') if path==td/'link.txt' else data
            with self.subTest(flag=flag),patch.object(Path,'read_text',recipe),self.assertRaisesRegex(ValueError,'unresolved linker|external rpath'):
                self.p.audit_binary(link.GEN,self.d)

    def test_misleading_translation_unit(self):
        t=link.LOW; td=self.p.targetdir(t); expected=self.p.src/'HeirEmbedded/lib/Target/Lattigo/LattigoEmitter.cpp'
        unrelated=self.p.src/'ir/Passes.cpp'; real=Path.read_text
        for what,file in [('recipe',td/'build.make'),('depfile',td/'lib/Target/Lattigo/LattigoEmitter.cpp.o.d'),('target',td/'DependInfo.cmake')]:
            def replace(path,*args,**kw):
                data=real(path,*args,**kw);return data.replace(str(expected),str(unrelated)) if path==file else data
            with self.subTest(what=what),patch.object(Path,'read_text',replace),self.assertRaisesRegex(ValueError,'translation unit|primary input'):
                self.p.object_sources(t)
        obj=td/'lib/Target/Lattigo/LattigoEmitter.cpp.o';cwd,args,decl=self.p.commands[obj]
        self.p.commands[obj]=(cwd,[str(unrelated) if x==str(expected) else x for x in args],decl)
        with self.assertRaisesRegex(ValueError,'compilation database'):self.p.object_sources(t)

    def test_replaced_archive_member(self):
        orig=link.run
        def observed(*args,**kwargs):
            data=orig(*args,**kwargs)
            return data+b'wrong bytes' if args[:2]==('/usr/bin/ar','p') else data
        path=self.p.build/'HeirEmbedded'/('lib'+link.LOW+'.a')
        with patch.object(link,'run',observed),self.assertRaisesRegex(ValueError,'actual archive member'):
            self.p.archive(path,link.LOW,link.GEN_TARGETS)


if __name__=='__main__':unittest.main()
