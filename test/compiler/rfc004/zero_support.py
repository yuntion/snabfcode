"""The checked native empty-support contract never infers zero from metadata."""
from pathlib import Path
import subprocess
import sys
import tempfile

base=Path(__file__).with_name('contracts.mlir').read_text();binary=Path(sys.argv[1]).resolve(strict=True)
table='dense<1.0> : tensor<2x6xf32>';support='diagonals=array<i64: 0,1>'
assert base.count(table)==base.count(support)==1
def program(value='dense<0.0>',ds='array<i64>',tag='snabf.exact_zero_support',argument=False):
    text=base.replace(table,value+' : tensor<2x6xf32>').replace(support,'diagonals='+ds+(', '+tag if tag else ''))
    if argument:
        text=text.replace('%z: !x) -> !y','%z: !x, %unproven: tensor<2x6xf32>) -> !y').replace('(%x,%table,%init)','(%x,%unproven,%init)')
    return text

why=b'exact_zero_support requires'
cases=[('old-nonempty',base,b''),('zero-plus-nonzero-outs',program(),b''),
       ('negative-zero',program('dense<-0.0>'),b''),('sparse-empty',program('sparse<>'),b''),
       ('explicit-zero-and-implicit-zeros',program('sparse<[[0, 1]], [0.0]>'),b''),
       ('missing-witness',program(tag=''),b'empty diagonal support without'),
       ('integer-attribute',program(tag='snabf.exact_zero_support = 1 : i64'),why),
       ('false-nonempty',program(ds='array<i64: 0>'),why),('unproven-argument',program(argument=True),why),
       ('sparse-one',program('sparse<[[1, 5]], [1.0]>'),why),('smallest-subnormal',program('dense<0x00000001>'),why),
       ('nan',program('dense<0x7FC00000>'),why)]
with tempfile.TemporaryDirectory() as d:
    out=Path(d)/'out.mlir'
    for label,text,denial in cases:
        r=subprocess.run([binary,'--mlir-print-op-on-diagnostic=false','-','-o',out],input=text.encode(),capture_output=True)
        if denial:
            if r.returncode!=1 or denial not in r.stderr or out.exists():raise AssertionError((label,r.returncode,r.stderr[:1800]))
        else:
            if r.returncode!=0 or not out.is_file():raise AssertionError((label,r.returncode,r.stderr[:1800]))
            out.unlink()
print(len(cases),'native zero/support verifier cases passed')
