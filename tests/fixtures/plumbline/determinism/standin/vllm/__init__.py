"""CPU stand-in for the pinned vLLM's offline API (plumbing evidence only; never a determinism result).

``LLM`` fails startup like an out-of-memory engine when ``max_num_seqs * max_model_len`` exceeds
``STANDIN_KV_TOKENS``; it activates the stand-in batch-invariance flag when ``VLLM_BATCH_INVARIANT=1`` unless
``STANDIN_NO_INVARIANCE=1``. Outputs are deterministic token ids from the prompt (and the seed when the
temperature is positive); without invariance, temperature-0 outputs depend on the batch position, which emulates
batch-dependent serving variance.
"""

import hashlib
import os

from .model_executor.determinism import batch_invariant as _bi


class SamplingParams:
    def __init__(self, temperature=1.0, seed=None, max_tokens=16, **kwargs):
        self.temperature, self.seed, self.max_tokens = temperature, seed, max_tokens


class _Tokenizer:
    def apply_chat_template(self, messages, tokenize=False, add_generation_prompt=True, **kwargs):
        return "\n".join(f"{m['role']}: {m['content']}" for m in messages) + "\nassistant:"


class _Completion:
    def __init__(self, token_ids):
        self.token_ids = token_ids
        self.text = " ".join(f"t{token}" for token in token_ids)
        self.finish_reason = "length"


class _Output:
    def __init__(self, prompt, token_ids):
        self.prompt = prompt
        self.outputs = [_Completion(token_ids)]


class LLM:
    def __init__(self, model, max_model_len=4096, max_num_seqs=8, **kwargs):
        capacity = int(os.environ.get("STANDIN_KV_TOKENS", "1000000000"))
        if max_num_seqs * max_model_len > capacity:
            raise RuntimeError("CUDA out of memory (stand-in KV capacity)")
        if os.environ.get("VLLM_BATCH_INVARIANT") == "1" and os.environ.get("STANDIN_NO_INVARIANCE") != "1":
            _bi._batch_invariant_MODE = True
        self.invariant = _bi._batch_invariant_MODE

    def get_tokenizer(self):
        return _Tokenizer()

    def generate(self, prompts, params, use_tqdm=False):
        outputs = []
        for position, (prompt, param) in enumerate(zip(prompts, params)):
            salt = f"{param.seed}" if param.temperature > 0 else "greedy"
            digest = hashlib.sha256(f"{prompt}|{salt}".encode()).digest()
            tokens = [digest[i] for i in range(min(param.max_tokens, 8))]
            if not self.invariant and param.temperature == 0 and len(prompts) > 1 and position % 2 == 1:
                tokens[-1] = (tokens[-1] + 1) % 256
            outputs.append(_Output(prompt, tokens))
        return outputs
