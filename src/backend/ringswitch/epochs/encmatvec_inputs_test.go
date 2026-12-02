package epochs

import (
	"fmt"
	"math"
	"math/big"
	"math/bits"
	"math/cmplx"
	"os"
	"path/filepath"
	"strconv"
	"strings"
	"testing"

	"github.com/tuneinsight/lattigo/v6/core/rlwe"
	"github.com/tuneinsight/lattigo/v6/ring"
	"github.com/tuneinsight/lattigo/v6/schemes/ckks"
)

// Concrete SDK test vector, not a planner result or a selectable production preset.
func encTestLiteral() ckks.ParametersLiteral {
	return ckks.ParametersLiteral{LogN: 13, Q: []uint64{562949952847873, 35184372121601}, P: []uint64{1152921504606994433}, LogDefaultScale: 45}
}

func encTestParams(t *testing.T, l ckks.ParametersLiteral) ckks.Parameters {
	t.Helper()
	p, err := ckks.NewParametersFromLiteral(l)
	if err != nil {
		t.Fatal(err)
	}
	return p
}

type encTestEntry struct {
	degree, level  int
	scale, modulus string
	coeff          *big.Int
}

func encTestRead(t *testing.T, name string) []encTestEntry {
	t.Helper()
	dir := os.Getenv("B_ENCMATVEC_LEDGER_DIR")
	if dir == "" {
		return nil
	}
	buf, err := os.ReadFile(filepath.Join(dir, name+".ledger"))
	if err != nil {
		t.Fatal(err)
	}
	lines := strings.Split(strings.TrimSpace(string(buf)), "\n")
	tail := strings.Split(lines[len(lines)-1], "\t")
	if len(tail) != 4 || tail[0] != "RESULT" || tail[1] != "accept" {
		t.Fatal("no accepted ledger")
	}
	var ret []encTestEntry
	for i, line := range lines[:len(lines)-1] {
		a := strings.Split(line, "\t")
		if len(a) != 18 || a[0] != strconv.Itoa(i) {
			t.Fatal("invalid physical ledger row")
		}
		deg, e := strconv.Atoi(a[1])
		lev, f := strconv.Atoi(a[2])
		c, ok := new(big.Int).SetString(a[7], 10)
		if e != nil || f != nil || !ok || c.Sign() < 0 {
			t.Fatal("invalid coefficient bound")
		}
		ret = append(ret, encTestEntry{deg, lev, a[4], a[3], c})
	}
	return ret
}

func TestEncMatvecLive(t *testing.T) {
	for _, schedule := range []string{"lazy", "perterm"} {
		t.Run(schedule, func(t *testing.T) { encLiveTrace(t, encTestLiteral(), schedule, schedule, 1, 1, 1.0/4096) })
	}
}

// Test input only: when requested, execute the physical integers cross-checked
// against the actual A selection log. Neither production Eval nor a planner
// reads this transport.
func TestEncMatvecSelected(t *testing.T) {
	if os.Getenv("B_ENCMATVEC_SELECTED") != "1" {
		t.Skip("no A-selected receipts requested")
	}
	for _, tag := range []string{"a-default", "a-custom", "a-test-forced-per-term"} {
		t.Run(tag, func(t *testing.T) {
			dir := os.Getenv("B_ENCMATVEC_LEDGER_DIR")
			if dir == "" {
				t.Fatal("missing selected ledger directory")
			}
			data, err := os.ReadFile(filepath.Join(dir, tag+".request"))
			if err != nil {
				t.Fatal(err)
			}
			r := strings.NewReader(string(data))
			var n, m, k, s, d, sched, sink, nq, np int
			var bw, bx, tol, fail float64
			var dom, wd, xd, wf, xf, model string
			var q0, q1, P uint64
			_, err = fmt.Fscan(r, &n, &m, &k, &s, &d, &bw, &bx, &tol, &fail, &dom, &wd, &xd, &wf, &xf, &model, &sched, &sink, &nq, &q0, &q1, &np, &P)
			if err != nil || m != 3 || k != 5 || s != 8 || n <= 0 || n&(n-1) != 0 || nq != 2 || np != 1 || sched < 0 || sched > 1 || dom != wd || dom != xd || wf != "fresh-pk" || xf != "fresh-pk" {
				t.Fatal("incompatible test request")
			}
			params := ckks.ParametersLiteral{LogN: bits.Len(uint(n)) - 1, Q: []uint64{q0, q1}, P: []uint64{P}, LogDefaultScale: d}
			encLiveTrace(t, params, []string{"lazy", "perterm"}[sched], tag, bw, bx, tol)
		})
	}
}

func encLiveTrace(t *testing.T, lit ckks.ParametersLiteral, name, ledgerName string, bw, bx, tol float64) {
	t.Helper()
	const m, k, s = 3, 5, 8
	p := encTestParams(t, lit)
	c, err := NewEncMatvecClient(p, m, k, bw, bx)
	if err != nil {
		t.Fatal(err)
	}
	offsets := []int{0, 1, 2, 3, 4, 6, 7}
	e := ckks.NewEvaluator(p, c.EvaluationKeys())
	delta := p.DefaultScale()
	product := delta.Mul(delta)
	final := product.Div(rlwe.NewScale(p.Q()[1]))
	var w [2][m][k]float64
	var x [2][k]float64
	for variant := range w {
		for i := range w[variant] {
			for j := range w[variant][i] {
				w[variant][i][j] = bw * float64((i*5+j*3+variant*(7-i)+2)%17-8) / 8
			}
		}
	}
	for variant := range x {
		for j := range x[variant] {
			x[variant][j] = bx * float64((4*j+7*variant+3)%17-8) / 8
		}
	}
	ledger := encTestRead(t, ledgerName)
	totalCenters, allSlots := 0, 0
	var worst float64
	for vi := range w {
		for vj := range x {
			var gold [m]float64
			for i := range gold {
				for j := 0; j < k; j++ {
					gold[i] += w[vi][i][j] * x[vj][j]
				}
			}
			weights := make([][]float64, len(offsets))
			for j, h := range offsets {
				weights[j] = make([]float64, s)
				for i := 0; i < m; i++ {
					col := (i + h) % s
					if col < k {
						weights[j][i] = w[vi][i][col]
					}
				}
			}
			xv := make([]float64, s)
			copy(xv, x[vj][:])
			ws, cx, err := c.Encrypt(weights, xv)
			if err != nil {
				t.Fatal(err)
			}
			at := 0
			visit := func(ct *rlwe.Ciphertext, degree, level int, scale rlwe.Scale) {
				t.Helper()
				v, _ := ct.Scale.Value.Rat(nil)
				expected, _ := scale.Value.Rat(nil)
				if ct.Degree() != degree || ct.Level() != level || v.Cmp(expected) != 0 || !ct.IsNTT || ct.IsMontgomery || !ct.IsBatched || ct.Slots() != p.MaxSlots() {
					t.Fatalf("SSA %d: actual metadata mismatch", at)
				}
				if ledger != nil {
					if at >= len(ledger) {
						t.Fatal("missing physical row")
					}
					r := ledger[at]
					rq := p.RingQ().AtLevel(level)
					if r.degree != degree || r.level != level || r.modulus != rq.ModulusAtLevel[level].String() || r.scale != v.RatString() {
						t.Fatalf("SSA %d: receipt not for this SDK value", at)
					}
					pt := c.decryptor.DecryptNew(ct)
					coeff := rq.NewPoly()
					rq.INTT(pt.Value, coeff)
					integers := make([]*big.Int, p.N())
					for i := range integers {
						integers[i] = new(big.Int)
					}
					rq.PolyToBigintCentered(coeff, 1, integers)
					for j, x := range integers {
						if x.Abs(x).Cmp(r.coeff) > 0 {
							t.Fatalf("decryption integer exceeds bound at SSA %d coefficient %d", at, j)
						}
					}
					totalCenters += len(integers)
				}
				at++
			}
			get := func(ct *rlwe.Ciphertext, err error) *rlwe.Ciphertext {
				t.Helper()
				if err != nil {
					t.Fatal(err)
				}
				return ct
			}
			reduce := func(z *rlwe.Ciphertext) *rlwe.Ciphertext {
				a := get(e.RelinearizeNew(z))
				visit(a, 1, 1, product)
				r := ckks.NewCiphertext(p, 1, 0)
				if err := e.Rescale(a, r); err != nil {
					t.Fatal(err)
				}
				visit(r, 1, 0, final)
				return r
			}
			visit(cx, 1, 1, delta)
			for _, v := range ws {
				visit(v, 1, 1, delta)
			}
			var acc *rlwe.Ciphertext
			for j, h := range offsets {
				b := cx
				if h != 0 {
					b = get(e.RotateNew(cx, h))
					visit(b, 1, 1, delta)
				}
				z := get(e.MulNew(ws[j], b))
				visit(z, 2, 1, product)
				if name == "perterm" {
					z = reduce(z)
				}
				if acc == nil {
					acc = z
				} else {
					acc = get(e.AddNew(acc, z))
					if name == "lazy" {
						visit(acc, 2, 1, product)
					} else {
						visit(acc, 1, 0, final)
					}
				}
			}
			if name == "lazy" {
				acc = reduce(acc)
			}
			want := 29
			if name == "perterm" {
				want = 41
			}
			if at != want || ledger != nil && at != len(ledger) {
				t.Fatal("physical trace length")
			}
			vals, err := c.Decode(acc)
			if err != nil {
				t.Fatal(err)
			}
			for j, got := range vals {
				var expected float64
				if u := j % s; u < m {
					expected = gold[u]
				}
				d := cmplx.Abs(got - complex(expected, 0))
				if !(d <= tol) {
					t.Fatalf("W%d x%d physical slot %d error %g", vi, vj, j, d)
				}
				worst = math.Max(worst, d)
			}
			allSlots += len(vals)
		}
	}
	t.Logf("2W x 2x; decoded slots=%d max complex error=%.9g, zero over %.12g; checked centered integers=%d", allSlots, worst, tol, totalCenters)
}

func TestEncMatvecClientRejects(t *testing.T) {
	l := encTestLiteral()
	p := encTestParams(t, l)
	c, err := NewEncMatvecClient(p, 3, 5, 1, 1)
	if err != nil {
		t.Fatal(err)
	}
	for _, tag := range []string{"sparse-sk", "different-xe"} {
		q := l
		if tag == "sparse-sk" {
			q.Xs = ring.Ternary{H: 3}
		} else {
			q.Xe = ring.DiscreteGaussian{Sigma: 3.2, Bound: 20.0}
		}
		if _, err := NewEncMatvecClient(encTestParams(t, q), 3, 5, 1, 1); err == nil {
			t.Fatal(tag)
		}
	}
	// rlwe.Parameters can be embedded directly into ckks.Parameters, bypassing
	// the literal's power-of-two DefaultScale construction.
	for _, tag := range []string{"aliased-float64", "modular-scale", "precision", "no-ntt"} {
		q := l.GetRLWEParametersLiteral()
		switch tag {
		case "aliased-float64":
			q.DefaultScale.Value.Add(&q.DefaultScale.Value, big.NewFloat(math.Ldexp(1, -63)))
			if q.DefaultScale.Float64() != p.DefaultScale().Float64() || q.DefaultScale.Equal(p.DefaultScale()) {
				t.Fatal("invalid double-alias test")
			}
		case "modular-scale":
			q.DefaultScale.Mod = big.NewInt(65537)
		case "precision":
			q.DefaultScale.Value.SetPrec(53)
		case "no-ntt":
			q.NTTFlag = false
		}
		rp, err := rlwe.NewParametersFromLiteral(q)
		if err != nil {
			t.Fatal(err)
		}
		if _, err := NewEncMatvecClient(ckks.Parameters{Parameters: rp}, 3, 5, 1, 1); err == nil {
			t.Fatal(tag)
		}
	}
	for _, bound := range []float64{math.NaN(), math.Inf(1), -1} {
		if _, err := NewEncMatvecClient(p, 3, 5, bound, 1); err == nil {
			t.Fatal("invalid public domain")
		}
	}
	for _, tag := range []string{"missing-W", "padding-W", "outside-W", "outside-x", "nan", "repeat-x", "missing-x", "padding-x"} {
		weights := make([][]float64, 7)
		for i := range weights {
			weights[i] = make([]float64, 8)
		}
		x := make([]float64, 8)
		switch tag {
		case "missing-W":
			weights = weights[:6]
		case "padding-W":
			weights[0][3] = .1
		case "outside-W":
			weights[0][0] = -1.01
		case "outside-x":
			x[1] = 1.01
		case "nan":
			x[0] = math.NaN()
		case "repeat-x":
			x = make([]float64, p.MaxSlots())
			x[8] = .25
		case "missing-x":
			x = x[:5]
		case "padding-x":
			x[7] = .5
		}
		w, cx, err := c.Encrypt(weights, x)
		if err == nil || w != nil || cx != nil {
			t.Fatal(tag)
		}
	}
	if _, err := c.Decode(nil); err == nil {
		t.Fatal("missing sink")
	}
}

func TestEncMatvecPModUpEdge(t *testing.T) {
	l := encTestLiteral()
	p := encTestParams(t, l)
	rp, rq := p.RingP(), p.RingQ()
	P := l.P[0]
	H := P / 2
	limit := new(big.Int).SetUint64(H + P/(1<<50) + 1)
	pin, qout := rp.NewPoly(), rq.NewPoly()
	for i := 0; i < p.N(); i++ {
		pin.Coeffs[0][i] = H - uint64(p.N()/2) + uint64(i)
	}
	ring.NewBasisExtender(rq, rp).ModUpPtoQ(0, 1, pin, qout)
	a := make([]*big.Int, p.N())
	for i := range a {
		a[i] = new(big.Int)
	}
	rq.PolyToBigintCentered(qout, 1, a)
	hp, mod := new(big.Int).SetUint64(H), new(big.Int).SetUint64(P)
	nonstandard := 0
	for i, z := range a {
		res := new(big.Int).Mod(z, mod)
		if res.Uint64() != pin.Coeffs[0][i] {
			t.Fatal("inconsistent P representative")
		}
		abs := new(big.Int).Abs(z)
		if abs.Cmp(limit) > 0 {
			t.Fatal("high-P bound exceeded")
		}
		if abs.Cmp(hp) > 0 {
			nonstandard++
		}
	}
	if nonstandard == 0 {
		t.Fatal("did not exercise actual rounded correction at high P")
	}
	t.Log(fmt.Sprintf("active P=%d: %d of %d near-cut residues outside standard half; all inside proved HP", P, nonstandard, len(a)))
}
