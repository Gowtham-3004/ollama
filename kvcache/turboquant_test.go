package kvcache

import (
	"math"
	"testing"

	"github.com/ollama/ollama/ml"
	"github.com/ollama/ollama/model/input"
)

// TestTurboQuantRoundTrip verifies that a Put followed by a Get recovers the
// original key/value data. Because the rotation signs are ±1, applying them
// twice (once in Put, once in Get) is an identity transform.
func TestTurboQuantRoundTrip(t *testing.T) {
	backend := &testBackend{}
	inner := NewCausalCache(nil)
	cache := NewTurboQuantCache(inner, 42)
	defer cache.Close()

	cache.Init(backend, ml.DTypeF16, 1, 16, 16)

	ctx := backend.NewContext()
	defer ctx.Close()

	err := cache.StartForward(ctx, input.Batch{
		Positions: []int32{0, 1, 2},
		Sequences: []int{0, 0, 0},
	}, false)
	if err != nil {
		t.Fatalf("StartForward: %v", err)
	}

	cache.SetLayer(0)

	// key/value tensor: shape [4, 1, 3]  (headDim=4, 1 KV head, 3 tokens)
	kv := []float32{
		1, 2, 3, 4, // token 0
		5, 6, 7, 8, // token 1
		9, 10, 11, 12, // token 2
	}
	kvShape := []int{4, 1, 3}
	tensor := ctx.FromFloats(kv, kvShape...)

	cache.Put(ctx, tensor, tensor)

	gotKey, gotVal, _ := cache.Get(ctx)

	ctx.Forward(gotKey, gotVal).Compute(gotKey, gotVal)

	// After Put (rotation) then Get (inverse rotation), data must be recovered.
	if got, want := gotKey.Floats(), kv; !floatsAlmostEqual(got, want, 1e-5) {
		t.Errorf("key round-trip mismatch: got %v want %v", got, want)
	}
	if got, want := gotVal.Floats(), kv; !floatsAlmostEqual(got, want, 1e-5) {
		t.Errorf("value round-trip mismatch: got %v want %v", got, want)
	}
}

// TestTurboQuantRotationApplied verifies that data stored in the cache IS
// actually rotated (i.e., at least one element changes sign). This guards
// against accidentally using an all-ones rotation matrix.
func TestTurboQuantRotationApplied(t *testing.T) {
	backend := &testBackend{}
	inner := NewCausalCache(nil)
	// Use a known seed that produces at least one -1 sign for headDim=4.
	cache := NewTurboQuantCache(inner, 1)
	defer cache.Close()

	cache.Init(backend, ml.DTypeF16, 1, 16, 16)

	ctx := backend.NewContext()
	defer ctx.Close()

	err := cache.StartForward(ctx, input.Batch{
		Positions: []int32{0},
		Sequences: []int{0},
	}, false)
	if err != nil {
		t.Fatalf("StartForward: %v", err)
	}
	cache.SetLayer(0)

	// All-positive input; if any rotation sign is -1 the stored value differs.
	kv := []float32{1, 1, 1, 1}
	tensor := ctx.FromFloats(kv, 4, 1, 1)
	cache.Put(ctx, tensor, tensor)

	// Read directly from the inner cache (bypassing TurboQuant's Get) to
	// inspect the raw stored values.
	rawKey, _, _ := inner.Get(ctx)
	ctx.Forward(rawKey).Compute(rawKey)

	raw := rawKey.Floats()
	allOne := true
	for _, v := range raw {
		if v != 1.0 {
			allOne = false
			break
		}
	}
	if allOne {
		t.Error("stored values are identical to input: rotation was not applied")
	}
}

// TestTurboQuantDeterministic ensures that different TurboQuantCache instances
// with the same seed produce the same rotation and therefore the same output.
func TestTurboQuantDeterministic(t *testing.T) {
	backend := &testBackend{}

	makeCache := func() *TurboQuantCache {
		c := NewTurboQuantCache(NewCausalCache(nil), 99)
		c.Init(backend, ml.DTypeF16, 1, 16, 16)
		return c
	}

	c1, c2 := makeCache(), makeCache()
	defer c1.Close()
	defer c2.Close()

	kv := []float32{3, 1, 4, 1, 5, 9}

	signs1 := c1.rotationForDim(6)
	signs2 := c2.rotationForDim(6)

	for i := range signs1 {
		if signs1[i] != signs2[i] {
			t.Errorf("sign[%d]: cache1=%v cache2=%v (should be equal)", i, signs1[i], signs2[i])
		}
	}

	// Both rotation sign vectors should be ±1.
	for i, s := range signs1 {
		if s != 1.0 && s != -1.0 {
			t.Errorf("sign[%d] = %v, want ±1", i, s)
		}
	}
	_ = kv
}

// TestTurboQuantInnerProduct verifies the core TurboQuant property:
// the inner product Q·K^T is preserved after Put+Get (R⁻¹·R = I).
func TestTurboQuantInnerProduct(t *testing.T) {
	backend := &testBackend{}
	inner := NewCausalCache(nil)
	cache := NewTurboQuantCache(inner, 7)
	defer cache.Close()

	cache.Init(backend, ml.DTypeF16, 1, 16, 16)

	ctx := backend.NewContext()
	defer ctx.Close()

	err := cache.StartForward(ctx, input.Batch{
		Positions: []int32{0, 1},
		Sequences: []int{0, 0},
	}, false)
	if err != nil {
		t.Fatalf("StartForward: %v", err)
	}
	cache.SetLayer(0)

	// Two key vectors of dimension 4.
	kvData := []float32{
		2, -1, 3, 0, // token 0
		1, 4, -2, 5, // token 1
	}
	tensor := ctx.FromFloats(kvData, 4, 1, 2)
	cache.Put(ctx, tensor, tensor)

	gotKey, _, _ := cache.Get(ctx)
	ctx.Forward(gotKey).Compute(gotKey)

	recovered := gotKey.Floats()

	// Check element-wise match (inner product preservation follows directly).
	if !floatsAlmostEqual(recovered, kvData, 1e-5) {
		t.Errorf("inner-product test: recovered %v, want %v", recovered, kvData)
	}
}

// TestTurboQuantWrapperCompatibility checks that TurboQuantCache can wrap a
// WrapperCache and that all delegated operations work correctly.
func TestTurboQuantWrapperCompatibility(t *testing.T) {
	backend := &testBackend{}

	inner := NewWrapperCache(NewCausalCache(nil))
	cache := NewTurboQuantCache(inner, 11)
	defer cache.Close()

	cache.Init(backend, ml.DTypeF16, 1, 16, 16)

	ctx := backend.NewContext()
	defer ctx.Close()

	err := cache.StartForward(ctx, input.Batch{
		Positions: []int32{0},
		Sequences: []int{0},
	}, false)
	if err != nil {
		t.Fatalf("StartForward: %v", err)
	}
	cache.SetLayer(0)

	kv := []float32{7, -3, 2, 1}
	tensor := ctx.FromFloats(kv, 4, 1, 1)
	cache.Put(ctx, tensor, tensor)

	gotKey, gotVal, _ := cache.Get(ctx)
	ctx.Forward(gotKey, gotVal).Compute(gotKey, gotVal)

	if !floatsAlmostEqual(gotKey.Floats(), kv, 1e-5) {
		t.Errorf("wrapper key: got %v want %v", gotKey.Floats(), kv)
	}
	if !floatsAlmostEqual(gotVal.Floats(), kv, 1e-5) {
		t.Errorf("wrapper val: got %v want %v", gotVal.Floats(), kv)
	}
}

// floatsAlmostEqual returns true if every element of a and b differs by at
// most eps. Handles ±Inf correctly.
func floatsAlmostEqual(a, b []float32, eps float32) bool {
	if len(a) != len(b) {
		return false
	}
	for i := range a {
		diff := a[i] - b[i]
		if math.IsInf(float64(a[i]), 0) || math.IsInf(float64(b[i]), 0) {
			if a[i] != b[i] {
				return false
			}
			continue
		}
		if diff < -eps || diff > eps {
			return false
		}
	}
	return true
}
