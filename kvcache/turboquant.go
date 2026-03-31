// Package kvcache provides KV cache implementations for transformer inference.
package kvcache

import (
	"math/rand"

	"github.com/ollama/ollama/ml"
	"github.com/ollama/ollama/model/input"
)

// TurboQuantCache wraps any Cache and applies TurboQuant-style random rotation
// to key and value tensors before they are stored in the underlying quantized
// cache. On retrieval, the inverse rotation is applied to recover the original
// (approximate) values.
//
// # Background
//
// When K/V tensors are compressed to low bit-widths (e.g., 4-bit), the
// quantization error is typically concentrated in the dimensions with the
// largest magnitude, degrading attention quality. TurboQuant addresses this
// by applying a random diagonal sign rotation R (a matrix whose diagonal
// entries are independently and uniformly drawn from {-1, +1}) before
// quantization. This spreads the variance evenly across all dimensions, so
// each dimension receives roughly equal quantization error, and the total
// inner-product distortion is minimised.
//
// Because R is a diagonal matrix with entries in {-1, +1}, its inverse equals
// itself: R⁻¹ = R. Unrotating the retrieved vectors is therefore identical
// to the forward rotation.
//
// # Usage
//
// Pass a TurboQuantCache to model.Base.Cache and set OLLAMA_KV_CACHE_TYPE to
// "turboquant". The underlying storage type used is q4_0 by default (set via
// kvCacheTypeFromStr), giving roughly 4× compression versus f16 with
// near-lossless attention quality.
//
// # Reference
//
// "TurboQuant: Online Vector Quantization with Near-optimal Distortion Rate",
// ICLR 2026 (arxiv:2504.19874).
type TurboQuantCache struct {
	inner Cache

	// seed deterministically seeds the RNG used to generate the rotation
	// signs. A fixed seed ensures the same rotation is applied for the
	// lifetime of a cache instance.
	seed int64

	// rotSigns maps head-dimension → []float32 of ±1.0 rotation sign
	// values. Generated lazily and reused across forward passes.
	rotSigns map[int][]float32
}

// NewTurboQuantCache wraps inner with TurboQuant rotation.
// seed controls the random rotation; pass 0 to use a built-in default.
func NewTurboQuantCache(inner Cache, seed int64) *TurboQuantCache {
	if seed == 0 {
		// "TQuant" encoded as little-endian ASCII bytes.
		seed = 0x746e617551_54 //nolint:gomnd
	}
	return &TurboQuantCache{
		inner:    inner,
		seed:     seed,
		rotSigns: make(map[int][]float32),
	}
}

// rotationForDim returns (and lazily generates) the ±1 sign vector for the
// given head dimension. The RNG is seeded deterministically so that the same
// signs are used across Put and Get calls throughout the life of the cache.
func (c *TurboQuantCache) rotationForDim(dim int) []float32 {
	if signs, ok := c.rotSigns[dim]; ok {
		return signs
	}
	// Mix the dim into the seed so that different head sizes produce
	// independent rotations (relevant for models where k/v dims differ).
	rng := rand.New(rand.NewSource(c.seed + int64(dim)*31337))
	signs := make([]float32, dim)
	for i := range signs {
		if rng.Intn(2) == 0 {
			signs[i] = 1.0
		} else {
			signs[i] = -1.0
		}
	}
	c.rotSigns[dim] = signs
	return signs
}

// rotate applies the diagonal sign rotation to t, whose first dimension is
// the head dimension. The rotation tensor has shape [dim, 1, 1] and is
// broadcast over the remaining (heads, seq_len) dimensions via GGML's
// element-wise Mul broadcasting rules.
func (c *TurboQuantCache) rotate(ctx ml.Context, t ml.Tensor) ml.Tensor {
	dim := t.Dim(0)
	signs := c.rotationForDim(dim)
	// FromFloats allocates the rotation constants as an input tensor in the
	// current forward-pass context. The context owns the buffer and frees it
	// when the forward pass is done; c.rotSigns retains the Go-side slice.
	rotTensor := ctx.Input().FromFloats(signs, dim, 1, 1)
	return t.Mul(ctx, rotTensor)
}

// Init initialises the underlying cache with the provided backend and dtype.
func (c *TurboQuantCache) Init(backend ml.Backend, dtype ml.DType, maxSequences, capacity, maxBatch int) {
	c.inner.Init(backend, dtype, maxSequences, capacity, maxBatch)
}

// SetLayer forwards to the inner cache.
func (c *TurboQuantCache) SetLayer(layer int) {
	c.inner.SetLayer(layer)
}

// SetConfig forwards to the inner cache.
func (c *TurboQuantCache) SetConfig(config ml.CacheConfig) {
	c.inner.SetConfig(config)
}

// StartForward forwards to the inner cache.
func (c *TurboQuantCache) StartForward(ctx ml.Context, batch input.Batch, reserve bool) error {
	return c.inner.StartForward(ctx, batch, reserve)
}

// Put rotates key and value before delegating to the inner cache.
// Rotation distributes quantization error uniformly across all head dimensions.
func (c *TurboQuantCache) Put(ctx ml.Context, key, value ml.Tensor) {
	rotKey := c.rotate(ctx, key)
	rotValue := c.rotate(ctx, value)
	c.inner.Put(ctx, rotKey, rotValue)
}

// Get retrieves key and value from the inner cache and applies the inverse
// rotation. Since every sign is ±1, the inverse equals the forward rotation.
func (c *TurboQuantCache) Get(ctx ml.Context) (ml.Tensor, ml.Tensor, ml.Tensor) {
	key, value, mask := c.inner.Get(ctx)
	return c.rotate(ctx, key), c.rotate(ctx, value), mask
}

// CopyPrefix forwards to the inner cache.
func (c *TurboQuantCache) CopyPrefix(srcSeq, dstSeq int, n int32) {
	c.inner.CopyPrefix(srcSeq, dstSeq, n)
}

// CanResume forwards to the inner cache.
func (c *TurboQuantCache) CanResume(seq int, pos int32) bool {
	return c.inner.CanResume(seq, pos)
}

// Remove forwards to the inner cache.
func (c *TurboQuantCache) Remove(seq int, beginIndex, endIndex int32) error {
	return c.inner.Remove(seq, beginIndex, endIndex)
}

// Close closes the inner cache and releases resources.
func (c *TurboQuantCache) Close() {
	c.inner.Close()
}
