"""Real SM120 regression for Preview's BF16 H2/E256/D256/DE1280 MH-MoE launch.

No model checkpoint or full-model constructor is needed. Both routing and sorting
use the native APIs; expert GEMMs and the activation have an independent Torch
reference. The old launch is executed, not simulated, to prove the shared-memory
failure geometry. Other architectures are not claimed as GPU-validated here.
"""

from __future__ import annotations

import importlib.util
import json
import os
from unittest.mock import patch

import pytest

if (
    importlib.util.find_spec("torch") is None
    or importlib.util.find_spec("triton") is None
):
    pytest.skip("Real Torch and Triton are required", allow_module_level=True)

import torch
from triton.runtime.errors import OutOfResources

from inference.flash_mh_moe import (
    compute_topk_probs_and_indices,
    flash_mh_moe_fwd,
    flash_mh_moe_global_sort,
)

pytestmark = pytest.mark.skipif(
    not torch.cuda.is_available() or torch.version.hip is not None,
    reason="Requires real NVIDIA CUDA",
)


@pytest.fixture(scope="module")
def geometry():
    if torch.cuda.get_device_capability() != (12, 0):
        pytest.skip("This demonstrated failure is specific to SM120")
    previous = torch.backends.cuda.matmul.allow_tf32
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.manual_seed(6204)
    # S is runtime metadata, not a launch specialization. H/E/D/DE and all
    # block dimensions exactly match the failed full-run compiled kernel.
    x = (torch.randn(257, 2, 256, device="cuda") * 0.2).bfloat16()
    weights = tuple(
        (torch.randn(shape, device="cuda") * 0.04).bfloat16()
        for shape in ((512, 256, 1280), (512, 256, 1280), (512, 1280, 256))
    )
    router = torch.randn(2, 256, 256, device="cuda") * 0.1
    bias = torch.randn(2, 256, device="cuda") * 0.02
    yield x, weights, router, bias
    torch.backends.cuda.matmul.allow_tf32 = previous


def routed(x, router, bias):
    logits = torch.einsum("shd,hed->hse", x.float(), router.float())
    probs, indices = compute_topk_probs_and_indices(
        logits, top_k=6, score_func="sigmoid", expert_bias=bias, route_norm=True
    )
    # Bias affects only selection; the probabilities use the unbiased scores.
    scores = logits.sigmoid()
    expected_indices = (scores + bias[:, None]).topk(6, dim=-1).indices
    expected_probs = scores.gather(-1, expected_indices)
    expected_probs = expected_probs / expected_probs.sum(-1, keepdim=True)
    torch.testing.assert_close(indices, expected_indices, atol=0, rtol=0)
    torch.testing.assert_close(probs, expected_probs, atol=1e-7, rtol=1e-6)
    probs = probs * 4.9
    return probs, indices, flash_mh_moe_global_sort(probs, indices, num_experts=256)


def torch_reference(x, weights, probabilities, indices):
    expected = torch.zeros_like(x, dtype=torch.float32)
    gate, up, down = weights
    for head in range(2):
        for expert in range(256):
            tokens, slots = torch.where(indices[head] == expert)
            if not tokens.numel():
                continue
            flat = head * 256 + expert
            inputs = x[tokens, head].float()
            g = (inputs @ gate[flat].float()).clamp(max=7)
            u = (inputs @ up[flat].float()).clamp(-7, 7)
            hidden = (g * torch.sigmoid(1.702 * g) * (u + 1)).to(x.dtype)
            contribution = hidden.float() @ down[flat].float()
            contribution = (contribution * probabilities[head, tokens, slots, None]).to(
                x.dtype
            )
            expected[:, head].index_add_(0, tokens, contribution.float())
    return expected.to(x.dtype)


def test_original_launch_failure_is_reproduced(geometry):
    x, weights, router, bias = geometry
    _, _, (gather, probs, offsets) = routed(x, router, bias)
    with (
        patch(
            "inference.flash_mh_moe.triton.mh_moe_fwd._select_block_config",
            return_value=(128, 64, 32, 2, 8),
        ),
        pytest.raises(OutOfResources, match="122880"),
    ):
        flash_mh_moe_fwd(x, gather, probs, offsets, *weights)


@pytest.mark.parametrize(
    "concentrated,tokens",
    [(False, 257)] + [(True, n) for n in (63, 64, 65, 127, 128, 129, 257)],
)
def test_sm120_native_route_forward_matches_torch(geometry, concentrated, tokens):
    x, weights, router, bias = geometry
    x = x[:tokens].contiguous()
    if concentrated:
        bias = bias.clone()
        bias[:, :6] = 3
    probabilities, indices, (gather, probs, offsets) = routed(x, router, bias)
    if concentrated:
        counts = offsets.diff()
        assert set(counts.cpu().tolist()) == {0, tokens}
    expected = torch_reference(x, weights, probabilities, indices)
    outputs = []
    for deterministic in (False, True):
        with patch.dict(
            os.environ, {"MAGI2_DETERMINISTIC": "1" if deterministic else "0"}
        ):
            output = flash_mh_moe_fwd(x, gather, probs, offsets, *weights)
        torch.cuda.synchronize()
        torch.testing.assert_close(output, expected, atol=0.004, rtol=0.03)
        error = (output.float() - expected.float()).square().mean().sqrt()
        relative_rms = (error / expected.float().square().mean().sqrt()).item()
        assert relative_rms < 0.02
        outputs.append(
            {
                "deterministic": deterministic,
                "max_abs": (output.float() - expected.float()).abs().max().item(),
                "relative_rms": relative_rms,
            }
        )
    print(
        json.dumps(
            {
                "concentrated": concentrated,
                "x_shape": list(x.shape),
                "weight_shapes": [list(w.shape) for w in weights],
                "expert_offsets_dtype": str(offsets.dtype),
                "total_routed_tokens": gather.numel(),
                "outputs": outputs,
            }
        ),
        flush=True,
    )


def test_sm120_empty_routes(geometry):
    x, weights, _, _ = geometry
    output = flash_mh_moe_fwd(
        x,
        torch.empty(0, device=x.device, dtype=torch.int32),
        torch.empty(0, device=x.device),
        torch.zeros(513, device=x.device, dtype=torch.int64),
        *weights,
    )
    torch.testing.assert_close(output, torch.zeros_like(x), atol=0, rtol=0)
