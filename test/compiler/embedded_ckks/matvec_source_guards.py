import os
from pathlib import Path
import subprocess
import sys
import tempfile


def main():
    opt=str(Path(sys.argv[1]).resolve(strict=True))
    base=Path(__file__).with_name('matvec.mlir').read_text()
    # All checks precede startup of the estimator (including accepted source -> missing estimator).
    cases={'ordinary':(base,'LATTICE_ESTIMATOR'),
           'mixed-w':(base.replace('secret.secret, ','',1),'confidentiality'),
           'mixed-x':(base[::-1].replace('secret.secret, '[::-1],'',1)[::-1],'confidentiality'),
           'plain':(base.replace('secret.secret, ',''),'confidentiality'),
           'wrong-key':(base.replace('"owner"','"elsewhere"',1),'domain'),
           'fresh-sk':(base.replace('"fresh-pk"','"fresh-sk"',1),'public-key'),
           'nan':(base.replace('1.0 : f64','0x7FF8000000000000 : f64',1),'bounded'),
           'outs':(base.replace('dense<0.0>','dense<0.25>'),'zero'),
           'extra':(base.replace('    return','    %extra = arith.constant 2 : i32\n    return'),'extra operation'),
           'op-attr':(base.replace('linalg.matvec ins','linalg.matvec {snabf.unchecked} ins'),'noncanonical')}
    fill=base.replace('arith.constant dense<0.0> : tensor<3xf64>','tensor.empty() : tensor<3xf64>\n    %c = arith.constant 0.0 : f64\n    %init = linalg.fill ins(%c : f64) outs(%zero : tensor<3xf64>) -> tensor<3xf64>').replace('outs(%zero : tensor<3xf64>) -> tensor<3xf64>\n    return','outs(%init : tensor<3xf64>) -> tensor<3xf64>\n    return')
    cases['proved-fill']=(fill,'LATTICE_ESTIMATOR')
    env=dict(os.environ);env.pop('LATTICE_ESTIMATOR',None)
    with tempfile.TemporaryDirectory() as work:
        for name,(text,why) in cases.items():
            r=subprocess.run([opt,'--snabf-native-plan','--mlir-print-op-on-diagnostic=false'],input=text,text=True,
                capture_output=True,env=env,cwd=work,timeout=30)
            assert r.returncode==1 and why in r.stderr and not r.stdout,(name,r)
            print(name, r.stderr.strip().splitlines()[-1])

if __name__=='__main__':main()
