"""Portable CTest gate. The stronger Linux chroot + Go gate is separate."""
import os,re,subprocess,sys,tempfile
from pathlib import Path

def main():
    binary=Path(sys.argv[1]).resolve(strict=True)
    fixture=Path(__file__).with_name('program.ckks.mlir').read_text()
    with tempfile.TemporaryDirectory() as td:
        cwd=Path(td); ir=cwd/'program.ckks.mlir'
        def emit(text):
            ir.write_text(text); env={**os.environ,'PATH':'/does/not/exist'}
            r=subprocess.run([str(binary),ir.name],cwd=cwd,env=env,capture_output=True,timeout=45)
            assert list(cwd.iterdir())==[ir], 'consumer wrote a file'
            return r
        ok=emit(fixture)
        assert ok.returncode==0,ok.stderr
        for s in (b'func Eval(evk rlwe.EvaluationKeySet, w []*rlwe.Ciphertext, x *rlwe.Ciphertext)',b'Q: []uint64{',b'P: []uint64{',b'.MulNew(',b'.RelinearizeNew(',b'.Rescale('):
            assert s in ok.stdout,s
        for old,new in [('"fresh-pk"','"fresh-sk"'),('snabf.ks_rns = !qp','snabf.ks_rns = !q'),('scaling_factor = 90','scaling_factor = 89'),('current = 0','current = 1')]:
            assert old in fixture,old
            bad=emit(fixture.replace(old,new,1))
            assert bad.returncode==1 and not bad.stdout and bad.stderr,(old,bad)
if __name__=='__main__':main()
