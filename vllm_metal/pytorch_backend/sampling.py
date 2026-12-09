# SPDX-License-Identifier: Apache-2.0
"""MPS implementations of MRv2 sampling kernels; policy stays in vLLM."""

# vLLM v0.34.0 sampler policy:
# https://github.com/vllm-project/vllm/blob/62d4bc3c7e33b1b6c906e233e6af2d3506c482ca/vllm/v1/worker/gpu/sample/sampler.py#L223-L357
# Kernel launch keywords retain the upstream Triton signatures.
# Temperature ABI: https://github.com/vllm-project/vllm/blob/62d4bc3c7e33b1b6c906e233e6af2d3506c482ca/vllm/v1/worker/gpu/sample/gumbel.py
# Min-p ABI: https://github.com/vllm-project/vllm/blob/62d4bc3c7e33b1b6c906e233e6af2d3506c482ca/vllm/v1/worker/gpu/sample/min_p.py
# Gumbel wrapper, rebound because its block combine needs Triton: https://github.com/vllm-project/vllm/blob/62d4bc3c7e33b1b6c906e233e6af2d3506c482ca/vllm/v1/worker/gpu/sample/gumbel.py#L393-L489
# Top-k / top-p wrapper, rebound so MPS avoids full-vocab torch.sort:
# https://github.com/vllm-project/vllm/blob/62d4bc3c7e33b1b6c906e233e6af2d3506c482ca/vllm/v1/sample/ops/topk_topp_sampler.py#L198-L219
# Logit-bias wrapper, rebound because its launcher calls triton.next_power_of_2:
# https://github.com/vllm-project/vllm/blob/62d4bc3c7e33b1b6c906e233e6af2d3506c482ca/vllm/v1/worker/gpu/sample/logit_bias.py#L303-L349
# Penalties wrappers, rebound because upstream uses Triton bincount/penalty kernels:
# https://github.com/vllm-project/vllm/blob/62d4bc3c7e33b1b6c906e233e6af2d3506c482ca/vllm/v1/worker/gpu/sample/penalties.py#L186-L295
# ruff: noqa: N803

from functools import cache

import torch
from vllm.utils.math_utils import cdiv
from vllm.v1.sample.ops.topk_topp_sampler import apply_top_k_top_p_pytorch

from vllm_metal import envs
from vllm_metal.metal.build import prepare_metallib
from vllm_metal.pytorch_backend.runtime import cpu_mirror

# Upstream's vocabulary block; the shader reduces one block per threadgroup.
_BLOCK_SIZE = 1024
# Shared threadgroup width matching sampling_filter.metal.
_FILTER_THREADGROUP_SIZE = 512


@cache
def _sampling_library():
    path = prepare_metallib(
        "sampling_kern", build_from_source=envs.VLLM_METAL_BUILD_FROM_SOURCE
    )
    return torch.mps.load_metallib(path)


@cache
def _sampling_filter_kernel():
    library = _sampling_library()
    unused_k = torch.empty(1, dtype=torch.int32, device="mps")
    unused_p = torch.empty(1, dtype=torch.float32, device="mps")
    return library, library.mps_sampling_filter, unused_k, unused_p


def apply_top_k_top_p(
    logits: torch.Tensor,
    k: torch.Tensor | None,
    p: torch.Tensor | None,
    has_topp_only_rows: bool = True,
) -> torch.Tensor:
    """Apply per-row top-k and/or top-p masking in place via the shared Metal shader."""
    del has_topp_only_rows
    if k is None and p is None:
        return logits
    if logits.device.type != "mps":
        return apply_top_k_top_p_pytorch(
            logits, k, p, allow_cpu_sync=logits.device.type == "cpu"
        )
    if logits.ndim != 2:
        raise ValueError(
            f"apply_top_k_top_p expects 2D [batch, vocab] logits, got {logits.shape}"
        )

    batch_size, vocab_size = logits.shape
    if batch_size == 0 or vocab_size == 0:
        return logits
    if logits.dtype != torch.float32:
        logits = logits.float()
    if logits.stride(1) != 1 or logits.stride(0) < vocab_size:
        # Each threadgroup must own a distinct, contiguous vocabulary row.
        logits = logits.contiguous()

    _, kernel, unused_k, unused_p = _sampling_filter_kernel()
    if k is not None:
        if k.ndim != 1 or k.shape[0] != batch_size:
            raise ValueError(
                f"apply_top_k_top_p expects 1D k of length {batch_size}, got {k.shape}"
            )
        k_buf = k.to(device=logits.device, dtype=torch.int32).contiguous()
    else:
        k_buf = unused_k

    if p is not None:
        if p.ndim != 1 or p.shape[0] != batch_size:
            raise ValueError(
                f"apply_top_k_top_p expects 1D p of length {batch_size}, got {p.shape}"
            )
        p_buf = p.to(device=logits.device, dtype=torch.float32).contiguous()
    else:
        p_buf = unused_p

    kernel(
        logits,
        k_buf,
        p_buf,
        vocab_size,
        logits.stride(0),
        int(k is not None),
        int(p is not None),
        threads=(batch_size * _FILTER_THREADGROUP_SIZE, 1, 1),
        group_size=(_FILTER_THREADGROUP_SIZE, 1, 1),
    )
    return logits


@cache
def _gumbel_kernel():
    library = _sampling_library()
    # The shared shader accepts an optional candidate-to-vocabulary map.
    unused_ids = torch.empty(1, dtype=torch.int32, device="mps")
    return library, library.gumbel_sample, unused_ids


def temperature(logits, stride, mapping, values, vocab_size, BLOCK_SIZE):
    temp = values[mapping.long(), None]
    logits.div_(torch.where(temp == 0, 1, temp))


def min_p(logits, stride, mapping, values, vocab_size, BLOCK_SIZE):
    threshold = logits.amax(-1, keepdim=True) + values[mapping.long(), None].log()
    logits.masked_fill_(logits < threshold, -float("inf"))


def apply_logit_bias(
    logits: torch.Tensor,
    expanded_idx_mapping: torch.Tensor,
    pos: torch.Tensor,
    num_allowed_token_ids: torch.Tensor,
    allowed_token_ids: torch.Tensor,
    num_logit_bias: torch.Tensor,
    logit_bias_token_ids: torch.Tensor,
    logit_bias: torch.Tensor,
    min_lens: torch.Tensor,
    num_stop_token_ids: torch.Tensor,
    restore_when_all_masked: torch.Tensor,
    stop_token_ids: torch.Tensor,
    check_all_masked_rows: bool = False,
) -> None:
    """Apply allowed_token_ids, logit_bias, and min_tokens in place on MPS."""
    if logits.shape[0] == 0:
        return
    req_indices = expanded_idx_mapping.long()
    n_allowed = num_allowed_token_ids[req_indices]
    n_bias = num_logit_bias[req_indices]
    n_stop = torch.where(
        (pos + 1) < min_lens[req_indices],
        num_stop_token_ids[req_indices],
        0,
    )
    max_allowed, max_bias, max_stop = torch.stack(
        (n_allowed.amax(), n_bias.amax(), n_stop.amax())
    ).tolist()

    if max_allowed > 0:
        active = torch.nonzero(n_allowed > 0, as_tuple=False).flatten()
        counts = n_allowed[active]
        ids = allowed_token_ids[req_indices[active], :max_allowed].long()
        mask = (
            torch.arange(max_allowed, device=logits.device)[None, :] < counts[:, None]
        )
        # Pad with each row's first valid ID so scatter_ writes the same saved logit.
        safe_ids = torch.where(mask, ids, ids[:, :1])
        saved = logits[active].gather(1, safe_ids)
        rows = torch.full_like(logits[active], -float("inf"))
        rows.scatter_(1, safe_ids, saved)
        logits[active] = rows

    if max_bias > 0:
        active = torch.nonzero(n_bias > 0, as_tuple=False).flatten()
        counts = n_bias[active]
        ids = logit_bias_token_ids[req_indices[active], :max_bias].long()
        bias = logit_bias[req_indices[active], :max_bias].to(logits.dtype)
        mask = torch.arange(max_bias, device=logits.device)[None, :] < counts[:, None]
        safe_ids = torch.where(mask, ids, 0)
        safe_bias = torch.where(mask, bias, 0.0)
        logits[active] = logits[active].scatter_add(1, safe_ids, safe_bias)

    if max_stop > 0:
        active = torch.nonzero(n_stop > 0, as_tuple=False).flatten()
        counts = n_stop[active]
        ids = stop_token_ids[req_indices[active], :max_stop].long()
        mask = torch.arange(max_stop, device=logits.device)[None, :] < counts[:, None]
        safe_ids = torch.where(mask, ids, ids[:, :1])
        rows = logits[active]
        if check_all_masked_rows:
            saved_stop = rows.gather(1, safe_ids)
        rows.scatter_(1, safe_ids, -float("inf"))
        if check_all_masked_rows:
            should_restore = (restore_when_all_masked[req_indices[active]] != 0) & (
                rows.amax(dim=-1) == -float("inf")
            )
            restore_vals = torch.where(saved_stop.isfinite(), saved_stop, -float("inf"))
            restored = rows.scatter(1, safe_ids, restore_vals)
            rows = torch.where(should_restore[:, None], restored, rows)
        logits[active] = rows


def bincount(
    expanded_idx_mapping: torch.Tensor,
    all_token_ids: torch.Tensor,
    prompt_len: torch.Tensor,
    prefill_len: torch.Tensor,
    prompt_bin_mask: torch.Tensor,
    output_bin_counts: torch.Tensor,
    max_prefill_len: int,
) -> None:
    """Populate packed prompt bitmasks and output token counts on MPS."""
    slots = cpu_mirror(expanded_idx_mapping).tolist()
    prompts = cpu_mirror(prompt_len)
    prefills = cpu_mirror(prefill_len)
    ids = all_token_ids[slots, :max_prefill_len].cpu().long()
    bits = 1 << torch.arange(32, dtype=torch.int64)
    for row, slot in enumerate(slots):
        prompt_end, end = int(prompts[slot]), int(prefills[slot])
        mask = torch.zeros(prompt_bin_mask.shape[1] * 32, dtype=torch.int64)
        mask[ids[row, :prompt_end]] = 1
        prompt_bin_mask[slot].copy_((mask.view(-1, 32) * bits).sum(-1).to(torch.int32))
        output_bin_counts[slot].copy_(
            torch.bincount(
                ids[row, prompt_end:end], minlength=output_bin_counts.shape[1]
            )
        )


def apply_penalties(
    logits: torch.Tensor,
    expanded_idx_mapping: torch.Tensor,
    token_ids: torch.Tensor | None,
    expanded_local_pos: torch.Tensor | None,
    repetition_penalty: torch.Tensor,
    frequency_penalty: torch.Tensor,
    presence_penalty: torch.Tensor,
    prompt_bin_mask: torch.Tensor,
    output_bin_counts: torch.Tensor,
) -> None:
    """Apply repetition, frequency, and presence penalties in place on MPS."""
    if logits.shape[0] == 0:
        return
    slots = expanded_idx_mapping.long()
    rep = repetition_penalty[slots]
    freq = frequency_penalty[slots]
    pres = presence_penalty[slots]
    active = torch.nonzero(
        (rep != 1.0) | (freq != 0.0) | (pres != 0.0), as_tuple=False
    ).flatten()
    if active.numel() == 0:
        return

    active_slots = slots[active]
    output_counts = output_bin_counts[active_slots]
    if expanded_local_pos is not None and token_ids is not None:
        active_pos = expanded_local_pos[active]
        max_local = int(active_pos.amax().item())
        if max_local > 0:
            # Count earlier draft tokens in speculative verification windows.
            start_idx = active - active_pos.long()
            offsets = torch.arange(max_local, device=logits.device)[None, :]
            valid = offsets < active_pos[:, None]
            prev_pos = (start_idx[:, None] + offsets + 1).clamp_max(
                token_ids.shape[0] - 1
            )
            prev_tokens = token_ids[prev_pos].long().clamp_min(0)
            output_counts = output_counts.clone()
            output_counts.scatter_add_(1, prev_tokens, valid.to(output_counts.dtype))

    row_logits = logits[active].float()
    seen_output = output_counts > 0
    shifts = torch.arange(32, dtype=torch.int32, device=logits.device)
    seen_prompt = (
        ((prompt_bin_mask[active_slots, :, None] >> shifts) & 1)
        .reshape(active_slots.numel(), -1)[:, : logits.shape[-1]]
        .bool()
    )
    scale = torch.where(seen_prompt | seen_output, rep[active, None], 1.0)
    row_logits = torch.where(row_logits > 0, row_logits / scale, row_logits * scale)
    row_logits = (
        row_logits
        - freq[active, None] * output_counts
        - pres[active, None] * seen_output
    )
    logits[active] = row_logits.to(logits.dtype)


def gumbel_sample(
    logits,
    expanded_idx_mapping,
    temperature,
    seed,
    pos,
    apply_temperature,
    is_drafting,
    use_fp64=False,
):
    if use_fp64:
        raise NotImplementedError("MPS does not support FP64 sampling")
    num_tokens, vocab_size = logits.shape
    num_blocks = cdiv(vocab_size, _BLOCK_SIZE)
    local_argmax = logits.new_empty(num_tokens, num_blocks, dtype=torch.int64)
    local_max = logits.new_empty(num_tokens, num_blocks, dtype=torch.float32)
    # Cast a broadcast source row once, even when there are many draws.
    if logits.stride(0) == 0:
        logits = logits[:1].float().expand_as(logits)
    else:
        logits = logits.float()
    _, kernel, unused_ids = _gumbel_kernel()
    kernel(
        logits,
        expanded_idx_mapping.long().contiguous(),
        seed,
        pos.long().contiguous(),
        temperature,
        local_argmax,
        local_max,
        (vocab_size, *logits.stride()),
        _BLOCK_SIZE,
        num_blocks,
        int(apply_temperature),
        unused_ids,
        0,
        threads=(256 * num_blocks, num_tokens, 1),
        group_size=(256, 1, 1),
    )
    # The first maximal block wins, so ties keep the lowest token ID as upstream.
    return local_argmax.gather(1, local_max.argmax(1, keepdim=True)).view(-1)
