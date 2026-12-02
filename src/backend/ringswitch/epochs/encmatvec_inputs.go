package epochs

import (
	"errors"
	"math"
	"math/bits"

	"github.com/tuneinsight/lattigo/v6/core/rlwe"
	"github.com/tuneinsight/lattigo/v6/ring"
	"github.com/tuneinsight/lattigo/v6/schemes/ckks"
)

// EncMatvecClient owns the one PK/domain for all W diagonals and x. It is
// client-only and not concurrent. Only EvaluationKeys travels to the server.
type EncMatvecClient struct {
	p         ckks.Parameters
	m, k, s   int
	aw, ax    float64
	ds        []int
	encoder   *ckks.Encoder
	encryptor *rlwe.Encryptor
	decryptor *rlwe.Decryptor
	evk       *rlwe.MemEvaluationKeySet
}

func NewEncMatvecClient(p ckks.Parameters, m, k int, absW, absX float64) (*EncMatvecClient, error) {
	if m < 1 || k < 1 || m > 64 || k > 64 || !finite(absW) || !finite(absX) || absW < 0 || absX < 0 {
		return nil, errors.New("unsupported matrix domain")
	}
	s := 1 << bits.Len(uint(max(m, k)-1))
	n := p.N()
	d := p.LogDefaultScale()
	meta := p.DefaultScale()
	if n < 1024 || n > 65536 || p.RingType() != ring.Standard || p.MaxLevel() != 1 || p.MaxLevelP() != 0 || p.MaxSlots() != n/2 || p.MaxSlots()%s != 0 ||
		!p.NTTFlag() || p.NthRoot() != 2*n || p.RingP().NthRoot() != uint64(2*n) ||
		d < 1 || d > 53 || p.EncodingPrecision() != 53 || meta.Mod != nil || meta.Value.Prec() != rlwe.ScalePrecision || !meta.Equal(rlwe.NewScale(math.Ldexp(1, d))) || p.LevelsConsumedPerRescaling() != 1 ||
		p.Xs() != (ring.Ternary{P: 2.0 / 3.0}) || p.Xe() != (ring.DiscreteGaussian{Sigma: 3.2, Bound: 19.2}) {
		return nil, errors.New("unsupported encmatvec sampler/encoding profile")
	}
	seen := map[uint64]bool{}
	for _, v := range []uint64{p.Q()[0], p.Q()[1], p.P()[0]} {
		if seen[v] || v >= 1<<61 || v%uint64(2*n) != 1 {
			return nil, errors.New("unsupported encmatvec ordered basis")
		}
		seen[v] = true
	}
	if !checkDiagonalRoots(ckks.GetRootsComplex128(2*n), 2*n, max(2, s)) {
		return nil, errors.New("encmatvec encoder root guard failed")
	}
	c := &EncMatvecClient{p: p, m: m, k: k, s: s, aw: absW, ax: absX, encoder: ckks.NewEncoder(p)}
	kg := rlwe.NewKeyGenerator(p)
	sk, pk := kg.GenKeyPairNew()
	c.encryptor = rlwe.NewEncryptor(p, pk)
	c.decryptor = rlwe.NewDecryptor(p, sk)
	rk := kg.GenRelinearizationKeyNew(sk)
	keyOK := func(key *rlwe.EvaluationKey) bool {
		return !key.IsCompressed() && key.LevelP() == 0 && key.LevelQ() == 1 && key.BaseTwoDecomposition == 0
	}
	if !keyOK(&rk.EvaluationKey) {
		return nil, errors.New("unmodelled relinearization key")
	}
	var gs []*rlwe.GaloisKey
	for off := 0; off < s; off++ {
		for i := 0; i < m; i++ {
			if (i+off)%s < k {
				c.ds = append(c.ds, off)
				if off != 0 {
					g := kg.GenGaloisKeyNew(p.GaloisElement(off), sk)
					if !keyOK(&g.EvaluationKey) {
						return nil, errors.New("unmodelled rotation key")
					}
					gs = append(gs, g)
				}
				break
			}
		}
	}
	c.evk = rlwe.NewMemEvaluationKeySet(rk, gs...)
	return c, nil
}

func (c *EncMatvecClient) EvaluationKeys() rlwe.EvaluationKeySet { return c.evk }

// Encrypt accepts C's client-packed period tiles (or full, bit-repeated slot
// arrays). It never accepts externally supplied keys, plaintexts or ciphertexts.
func (c *EncMatvecClient) Encrypt(w [][]float64, x []float64) ([]*rlwe.Ciphertext, *rlwe.Ciphertext, error) {
	if c == nil || len(w) != len(c.ds) {
		return nil, nil, errors.New("wrong weight tile inventory")
	}
	one := func(v []float64, offset int, b float64) (*rlwe.Ciphertext, error) {
		slots := c.p.MaxSlots()
		if len(v) != c.s && len(v) != slots {
			return nil, errors.New("wrong physical period")
		}
		a := make([]float64, slots)
		for j := range a {
			i := j % c.s
			t := v[i]
			active := i < c.k
			if offset >= 0 {
				active = i < c.m && (i+offset)%c.s < c.k
			}
			if !finite(t) || math.Abs(t) > b || (!active && t != 0) || (len(v) == slots && math.Float64bits(v[j]) != math.Float64bits(t)) {
				return nil, errors.New("outside bound, structural zero or repeated tile")
			}
			a[j] = t
		}
		pt := ckks.NewPlaintext(c.p, c.p.MaxLevel())
		if !pt.IsBatched || !pt.IsNTT || pt.IsMontgomery || pt.Slots() != slots {
			return nil, errors.New("unsupported fresh plaintext representation")
		}
		if err := c.encoder.Encode(a, pt); err != nil {
			return nil, err
		}
		return c.encryptor.EncryptNew(pt)
	}
	weights := make([]*rlwe.Ciphertext, len(w))
	var err error
	for j, v := range w {
		if weights[j], err = one(v, c.ds[j], c.aw); err != nil {
			return nil, nil, err
		}
	}
	cx, err := one(x, -1, c.ax)
	if err != nil {
		return nil, nil, err
	}
	return weights, cx, nil
}

func (c *EncMatvecClient) Decode(out *rlwe.Ciphertext) ([]complex128, error) {
	if c == nil || out == nil || out.MetaData == nil || out.Degree() != 1 || out.Level() != 0 || out.Slots() != c.p.MaxSlots() {
		return nil, errors.New("wrong encmatvec result")
	}
	v := make([]complex128, c.p.MaxSlots())
	return v, c.encoder.Decode(c.decryptor.DecryptNew(out), v)
}
