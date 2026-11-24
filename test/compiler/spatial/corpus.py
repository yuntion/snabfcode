"""Independent coordinate reference for conv_pool.mlir. No compiler tables/rotations."""
import json
import math
from pathlib import Path
import random
import sys


def reference(x):
    k = ((1, -2, 3), (4, 8, -5), (-1, 2, 1))
    conv = []
    for y in range(3):
        row = []
        for j in range(5):
            i = 5*y+j
            value = ((-1 if i%2==0 else 1)*i)/64
            for a in range(3):
                for b in range(3):
                    v, u = y+a-1, j+b-1
                    if 0 <= v < 3 and 0 <= u < 5:
                        value += x[5*v+u]*k[a][b]/32
            row.append((value-1/32)*1.5-1/64)
        conv.append(row)
    out = [sum(row[max(0,j-1):j+2])/len(row[max(0,j-1):j+2]) for row in conv for j in range(5)]
    return out + [0.0]*17


def vectors():
    rng = random.Random(0xC120261124)
    for t in range(64):
        x = [rng.randrange(-1024,1025)/1024 for _ in range(32)]
        if t < 18:
            x[:15] = [float(i==t-1) for i in range(15)] if t <= 15 else [(-1.)**(i+t) for i in range(15)]
        yield dict(input=x, want=reference(x))


if __name__ == '__main__':
    with Path(sys.argv[1]).open('x') as f:
        json.dump(list(vectors()), f, allow_nan=False)
