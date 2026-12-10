"""Controlled prefix-cache hit-rate test mode.

Builds prompts with a known shared-prefix / unique-suffix split so the target
hit rate is realized *by construction*, then measures the *actual* hit rate
from the server's Prometheus counters (delta of vllm:prefix_cache_*_total).

Prompt shape (per request, aisbench-style):
    [shared prefix] [3 boundary tokens] [unique suffix]
                       ^- unique per request, forces the cache to stop at
                          exactly prefix_len (no accidental continuation)

Distinct prefixes are assigned round-robin (request i -> prefixes[i % prefix_num]),
then the request list is shuffled so prefix groups are interleaved (vLLM-style),
exercising real cache reuse under concurrency rather than back-to-back duplicates.
"""

from __future__ import annotations

import inspect
import random
from dataclasses import dataclass
from typing import List

BOUNDARY_TOKENS = 3  # unique per-request tokens that terminate the cached prefix


@dataclass
class HitRateRequest:
    """One request in a hit-rate test.

    ``prefill_prompt`` is the prefix-only text sent in the prefill phase
    (injects the prefix into the KV cache). ``measure_prompt`` is the full
    prompt sent in the measure phase. Both share the same leading prefix text
    so the measure request hits on ``prefix_len`` tokens.
    """

    index: int
    prefix_idx: int
    prefix_len: int
    total_len: int
    prefill_prompt: str
    measure_prompt: str
    shared_prefix_tokens: int = 0
    measure_common_prefix_tokens: int = 0


def _random_token_text(tokenizer_manager, n_tokens: int, seed: int) -> str:
    """Deterministic random token content of ~n_tokens tokens (seeded)."""
    import random as _r

    saved_state = _r.getstate()
    try:
        _r.seed(seed)
        return tokenizer_manager.generate_random_content(n_tokens)
    finally:
        _r.setstate(saved_state)


def _chat_token_ids(tokenizer_manager, content: str):
    counter = getattr(tokenizer_manager, "chat_token_ids", None)
    if not inspect.ismethod(counter):
        return None
    return counter([{"role": "user", "content": content}])


def _common_prefix_length(left, right) -> int:
    for index, (left_token, right_token) in enumerate(zip(left, right)):
        if left_token != right_token:
            return index
    return min(len(left), len(right))


def _fit_measure_suffix(
    tokenizer_manager, prefix: str, boundary: str, input_len: int,
    suffix_len: int, seed: int,
) -> tuple[str, int]:
    """Adjust the unique suffix until the chat-templated request is exact."""
    for attempt in range(12):
        suffix = _random_token_text(
            tokenizer_manager, suffix_len, seed=seed + attempt
        )
        token_ids = _chat_token_ids(tokenizer_manager, prefix + boundary + suffix)
        if token_ids is None:
            return suffix, input_len
        difference = input_len - len(token_ids)
        if difference == 0:
            return suffix, len(token_ids)
        suffix_len += difference
        if suffix_len < 1:
            break
    raise ValueError(
        "Unable to construct an exact hit-rate input length with the loaded "
        f"chat template. Requested {input_len} tokens."
    )


def build_hitrate_requests(
    *,
    num_requests: int,
    input_len: int,
    prefix_len: int,
    prefix_num: int,
    tokenizer_manager,
    seed: int = 0,
) -> List[HitRateRequest]:
    """Construct the request list for a hit-rate test.

    Args:
        num_requests: total measure-phase requests.
        input_len: total prompt length (prefix + boundary + suffix).
        prefix_len: shared-prefix length (the part intended to cache-hit).
        prefix_num: number of DISTINCT prefixes; requests-per-prefix =
            num_requests // prefix_num. 1 = all share one prefix.
        tokenizer_manager: provides generate_random_content (random token ids).
        seed: reproducibility seed.

    Each request = distinct_prefix[i % prefix_num] + BOUNDARY unique tokens +
    unique suffix of (input_len - prefix_len - BOUNDARY) tokens.
    """
    if prefix_num < 1:
        raise ValueError("prefix_num must be >= 1")
    if prefix_num > num_requests:
        raise ValueError(
            f"prefix_num ({prefix_num}) must be <= num_requests ({num_requests})"
        )
    suffix_len = input_len - prefix_len - BOUNDARY_TOKENS
    if suffix_len < 1:
        raise ValueError(
            f"input_len ({input_len}) too small: need > prefix_len "
            f"({prefix_len}) + boundary ({BOUNDARY_TOKENS})"
        )

    exact_tokenizer = inspect.ismethod(
        getattr(tokenizer_manager, "chat_token_ids", None)
    )
    requests: List[HitRateRequest] = []

    for prefix_idx in range(prefix_num):
        content_prefix_len = prefix_len
        group_indexes = [
            index for index in range(num_requests) if index % prefix_num == prefix_idx
        ]
        group_added = False
        for _ in range(12 if exact_tokenizer else 1):
            prefix = _random_token_text(
                tokenizer_manager,
                content_prefix_len,
                seed=seed + 1000 + prefix_idx,
            )
            current_group = []
            for index in group_indexes:
                boundary = _random_token_text(
                    tokenizer_manager,
                    BOUNDARY_TOKENS,
                    seed=seed + 2000 + index,
                )
                requested_suffix_len = input_len - content_prefix_len - BOUNDARY_TOKENS
                suffix, actual_total = _fit_measure_suffix(
                    tokenizer_manager,
                    prefix,
                    boundary,
                    input_len,
                    requested_suffix_len,
                    seed + 3000 + index,
                )
                measure_prompt = prefix + boundary + suffix
                current_group.append(HitRateRequest(
                    index=index,
                    prefix_idx=prefix_idx,
                    prefix_len=prefix_len,
                    total_len=actual_total,
                    prefill_prompt=prefix,
                    measure_prompt=measure_prompt,
                ))

            if exact_tokenizer:
                current_prefill_ids = _chat_token_ids(tokenizer_manager, prefix)
                measure_ids = [
                    _chat_token_ids(tokenizer_manager, item.measure_prompt)
                    for item in current_group
                ]
                prefill_common_lengths = [
                    _common_prefix_length(
                        current_prefill_ids,
                        token_ids,
                    )
                    for token_ids in measure_ids
                ]
                empty_ids = _chat_token_ids(tokenizer_manager, "")
                probe_ids = _chat_token_ids(tokenizer_manager, "x")
                template_prefix = _common_prefix_length(empty_ids, probe_ids)
                target_common = template_prefix + prefix_len
                actual_common = min(
                    prefill_common_lengths, default=template_prefix
                )
                if actual_common != target_common:
                    content_prefix_len += target_common - actual_common
                    if content_prefix_len < 0:
                        break
                    continue
                measure_common = min(
                    (
                        _common_prefix_length(measure_ids[0], token_ids)
                        for token_ids in measure_ids
                    ),
                    default=template_prefix,
                )
                for item, prefill_common in zip(
                    current_group, prefill_common_lengths
                ):
                    item.shared_prefix_tokens = prefill_common
                    item.measure_common_prefix_tokens = measure_common
            else:
                for item in current_group:
                    item.shared_prefix_tokens = prefix_len
                    item.measure_common_prefix_tokens = prefix_len
            requests.extend(current_group)
            group_added = True
            break
        if not group_added:
            raise ValueError(
                "Unable to construct the requested shared prefix with the "
                "loaded chat template."
            )

    # Interleave prefix groups so reuse happens under concurrency, not as
    # back-to-back duplicates (matches vLLM prefix_repetition's shuffle).
    rng = random.Random(seed)
    rng.shuffle(requests)
    return requests


def target_hit_rate(prefix_len: int, input_len: int, block_size: int = 1) -> float:
    """Expected hit rate after full cache blocks are aligned and reused."""
    if input_len <= 0:
        return 0.0
    block_size = max(1, block_size)
    cached_tokens = prefix_len // block_size * block_size
    return cached_tokens / input_len
