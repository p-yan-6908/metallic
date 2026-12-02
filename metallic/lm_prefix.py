"""Reuse completed native MLX-LM prefill chunks on one private eval model."""
from copy import copy

PREFILL_STEP_SIZE = 2048  # Stock non-speculative MLX-LM default.


def common_prefix_chunks(prompts, step=PREFILL_STEP_SIZE):
    """Length of the shared token-ID prefix, rounded down to a native chunk.

    Leave at least the last token of every request for normal generation.
    """
    if step < 1:
        raise ValueError("prefill step size must be positive")
    if len(prompts) < 2:
        return 0
    limit = min(map(len, prompts)) - 1
    for i, ids in enumerate(zip(*prompts)):
        if i == limit or any(token != ids[0] for token in ids[1:]):
            return i // step * step
    return 0


def _copy_state(state):
    keys, values, offset = state
    # MLX array copies share storage until assignment. Separate Python wrappers
    # keep subsequent KVCache slice updates from mutating a snapshot or sibling.
    return copy(keys), copy(values), offset


class NativePrefixMemo:
    """One bounded KV snapshot, never shared across models or concurrent requests.

    Use only with an unchanged, privately owned eval model. Only exact stock
    KVCache instances are supported; windowed, quantized and hybrid caches fall
    back to normal generation. Budget counts retained tensor capacity, not
    transient generation buffers or allocator cache.
    """
    def __init__(self, model, *, tokens, budget_bytes, step=PREFILL_STEP_SIZE):
        if step < 1 or tokens < 0 or tokens % step or budget_bytes < 0:
            raise ValueError("prefix must contain whole prefill chunks and budget must be nonnegative")
        self._model = model
        self._tokens = tokens
        self._budget_bytes = budget_bytes
        self._step = step
        self.clear()

    @property
    def nbytes(self):
        return self._nbytes

    def clear(self):
        self._key = self._states = None
        self._nbytes = 0

    def plan(self, ids):
        """Return (prompt or suffix, generate kwargs, number of reused tokens)."""
        options = {"prefill_step_size": self._step}
        if self._model.training:
            self.clear()
            return ids, options, 0
        n = self._tokens
        if not self._budget_bytes or not 0 < n < len(ids):
            return ids, options, 0
        from mlx_lm.models.cache import KVCache, make_prompt_cache

        key = tuple(ids[:n])
        if key == self._key:
            options["prompt_cache"] = [KVCache.from_state(_copy_state(state)) for state in self._states]
            return ids[n:], options, n

        cache = make_prompt_cache(self._model)
        options["prompt_cache"] = cache
        if not cache or any(type(entry) is not KVCache for entry in cache):
            return ids, options, 0

        def on_progress(processed, total):
            # Stock generate_step calls this after evaluating the cache for each
            # prefill chunk. Do not cache the last token or any decode state.
            if processed != n or total != len(ids):
                return
            if any(entry.offset != n or entry.empty() for entry in cache):
                return
            nbytes = sum(entry.nbytes for entry in cache)
            if nbytes <= self._budget_bytes:
                self._states = tuple(_copy_state(entry.state) for entry in cache)
                self._key, self._nbytes = key, nbytes

        options["prompt_progress_callback"] = on_progress
        return ids, options, 0
