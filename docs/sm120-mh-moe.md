# SM120 MH-MoE forward launch compatibility

The first real public-weight MAGI-2 Preview request on RTX 5000 Pro 72GB (SM120)
failed in the native MH-MoE forward launch, before finishing the first of 100
Preview sampler steps. The failure was shared memory, not host-memory OOM:
`required 122880 bytes > hardware limit 101376 bytes`.

The failed specialization was BF16, local H=2, E=256 per head (512 flattened
experts), D_HEAD=256, D_EXPERT=1280, FP32 routing/probabilities and int64 expert
CSR offsets. The original launch tuple was `(128, 64, 32, 2, 8)`.

## Minimal change

Only SM120 selects `(128, 64, 32, 1, 8)`. Tile dimensions and warp count are
unchanged. SM90, SM100, SM103 and all other capability branches retain the
original tuple. Kernel arithmetic, weights, bias-based expert selection,
unbiased sigmoid probabilities, normalization/scale, SwiGLU7 clamping,
intermediate BF16 storage and output accumulation are unchanged. No compiler,
Torch, CUDA, quantization or model-sampling change is required.

The actual compiled SM120 kernels for atomic and deterministic output modes
both use **90112 bytes** of shared memory. The regression executes the old
launch on the same device and reproduces **122880 bytes**. Its compiled hash
matches the original failed full-request specialization. This is measured
compiler metadata, not an estimate from `num_stages`.

## Numerical regression

`python -m pytest tests/test_mh_moe_sm120.py -v -s`

The real CUDA regression uses the native sigmoid/top-k/bias/normalization,
scale 4.9 and global sorting APIs, with independent Torch expert GEMMs and
SwiGLU7 reference evaluation. It verifies the original failure, distributed
uneven routing, empty routes, and concentrated expert counts
63/64/65/127/128/129/257. Both atomic and deterministic forward branches are
executed. H/E/D/DE and the weight layouts match the failed request; S is runtime
metadata and is varied to exercise tile boundaries, not reduced to select a
different launch configuration.

On the validated SM120 environment, 10 tests passed. Across the sixteen
numerical branch runs, maximum absolute error was 0.00390625–0.0078125 and
relative RMS error was 0.0035597–0.0036130. The current fixed acceptance thresholds are
`atol=0.004, rtol=0.03` and relative RMS `<0.02`; both checks must pass. Nonzero
differences include native BF16 contribution/output accumulation versus the
bounded FP32 accumulation reference. This evidence does not independently establish
a pre-run threshold timeline, exact per-addition BF16 rounding, repeated deterministic
bit-exactness, clipping saturation, or cross-architecture GPU validation.

Validation software: Python 3.12.3, Torch 2.13.0a0+9186a08b2c.nv26.07,
CUDA 13.3, Triton 3.7.1 (pinned runtime distribution). No speedup or complete
model-success claim follows from these kernel tests. A new full 100+5 request,
with audio/video decode and mux, remains a separate acceptance gate.
