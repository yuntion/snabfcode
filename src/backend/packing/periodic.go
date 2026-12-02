// Package packing consumes a client ABI independently of the generated evaluator.
package packing

import (
	"encoding/json"
	"errors"
	"io"
	"math"
	"math/bits"
	"slices"

	"github.com/tuneinsight/lattigo/v6/core/rlwe"
	"github.com/tuneinsight/lattigo/v6/schemes/ckks"
	"snabf.local/compiler/src/backend/ringswitch/epochs"
)

type clientSpec struct {
	Schema, Domain, Freshness, Model, Packing, Rotate, Schedule string
	Rows, Columns, Period, N, Slots                             int
	LogScale                                                    int     `json:"log_scale"`
	AbsW                                                        float64 `json:"abs_w"`
	AbsX                                                        float64 `json:"abs_x"`
	Diagonals, Rotations                                        []int
	Galois                                                      []uint64 `json:"galois_keys"`
	Relin                                                       bool
	Q, P                                                        []uint64
	WeightSlot                                                  string `json:"weight_slot"`
	Tolerance                                                   float64
	MinClassical                                                float64 `json:"min_classical_bits"`
}

type PeriodicClient struct {
	guarded *epochs.EncMatvecClient
	abi     clientSpec
}

// OpenPeriodicClient verifies the public layout against the caller's domain.
// Only the compiler's formal checker replays the concrete security estimate.
func OpenPeriodicClient(r io.Reader, domain string) (*PeriodicClient, error) {
	var a clientSpec
	dec := json.NewDecoder(r)
	dec.DisallowUnknownFields()
	if err := dec.Decode(&a); err != nil {
		return nil, err
	}
	if dec.Decode(new(any)) != io.EOF {
		return nil, errors.New("multiple client records")
	}
	if a.Schema != "snabf.native-periodic-client.v1" || domain == "" || a.Domain != domain || a.Freshness != "fresh-pk" ||
		a.Model != "lattigo-v6.2.0-standard-fresh-pk-periodic-v1" || a.Packing != "repeat-zero-padded-period" || a.Rotate != "left" ||
		a.WeightSlot != "W[i,(i+d)%period] or zero" || (a.Schedule != "lazy" && a.Schedule != "per-term") ||
		!a.Relin || a.Rows < 1 || a.Columns < 1 || max(a.Rows, a.Columns) > 64 || a.N < 1024 || a.N > 65536 || a.N&(a.N-1) != 0 ||
		a.Period != 1<<bits.Len(uint(max(a.Rows, a.Columns)-1)) || a.Slots != a.N/2 || a.Slots%a.Period != 0 ||
		!finite(a.AbsW) || !finite(a.AbsX) || a.AbsW < 0 || a.AbsX < 0 || !finite(a.Tolerance) || a.Tolerance <= 0 ||
		!finite(a.MinClassical) || a.MinClassical <= 0 || len(a.Q) != 2 || len(a.P) != 1 || a.LogScale < 1 || a.LogScale > 53 {
		return nil, errors.New("unsupported or inconsistent periodic client ABI")
	}
	p, err := ckks.NewParametersFromLiteral(ckks.ParametersLiteral{LogN: bits.Len(uint(a.N)) - 1, LogDefaultScale: a.LogScale, Q: a.Q, P: a.P})
	if err != nil {
		return nil, err
	}
	var d, rot []int
	var keys []uint64
	for off := 0; off < a.Period; off++ {
		for i := 0; i < a.Rows; i++ {
			if (i+off)%a.Period < a.Columns {
				d = append(d, off)
				if off != 0 {
					rot = append(rot, off)
					keys = append(keys, p.GaloisElement(off))
				}
				break
			}
		}
	}
	if !slices.Equal(d, a.Diagonals) || !slices.Equal(rot, a.Rotations) || !slices.Equal(keys, a.Galois) {
		return nil, errors.New("client key or offset inventory disagrees with shape")
	}
	guarded, err := epochs.NewEncMatvecClient(p, a.Rows, a.Columns, a.AbsW, a.AbsX)
	if err != nil {
		return nil, err
	}
	return &PeriodicClient{guarded, a}, nil
}

func finite(v float64) bool { return !math.IsInf(v, 0) && !math.IsNaN(v) }

// Encrypt accepts the two original tensors. The guarded encoder checks all
// bounds and repeats every zero-padded tile through the final physical slot.
func (c *PeriodicClient) Encrypt(w [][]float64, x []float64) ([]*rlwe.Ciphertext, *rlwe.Ciphertext, error) {
	a := c.abi
	if len(w) != a.Rows || len(x) != a.Columns {
		return nil, nil, errors.New("client tensor extent mismatch")
	}
	for _, row := range w {
		if len(row) != a.Columns {
			return nil, nil, errors.New("ragged client matrix")
		}
	}
	xt := make([]float64, a.Period)
	copy(xt, x)
	tiles := make([][]float64, len(a.Diagonals))
	for j, d := range a.Diagonals {
		tile := make([]float64, a.Period)
		for i, row := range w {
			if col := (i + d) % a.Period; col < a.Columns {
				tile[i] = row[col]
			}
		}
		tiles[j] = tile
	}
	return c.guarded.Encrypt(tiles, xt)
}

func (c *PeriodicClient) EvaluationKeys() rlwe.EvaluationKeySet { return c.guarded.EvaluationKeys() }
func (c *PeriodicClient) Decode(output *rlwe.Ciphertext) ([]complex128, error) {
	return c.guarded.Decode(output)
}
