"""Drive concurrent Agent rollouts with a local vLLM completion server."""
import asyncio
import json
import math
import tempfile
import urllib.error
import urllib.request
import uuid
from pathlib import Path
from urllib.parse import urlsplit


class VllmRollouts:
    def __init__(self, url, output):
        address = urlsplit(url)
        if (address.scheme != "http" or address.hostname != "127.0.0.1"
                or address.path.rstrip("/") != "/v1" or address.query or address.fragment):
            raise ValueError("Use a loopback vLLM URL such as http://127.0.0.1:8000/v1")
        self.url = url.rstrip("/")
        self.output = output.resolve()

    def post(self, route, data):
        request = urllib.request.Request(self.url + route, json.dumps(data).encode(),
                                         {"Content-Type": "application/json"})
        try:
            with urllib.request.urlopen(request, timeout=300) as response:
                return response.read()
        except urllib.error.HTTPError as error:
            detail = error.read().decode(errors="replace")
            raise RuntimeError(f"vLLM {route}: HTTP {error.code}: {detail}") from error

    async def run_stream(self, stream, adapter, eos, seed):
        import torch

        try:
            request = next(stream)
            while True:
                if callable(request):
                    request = stream.send(await asyncio.to_thread(request))
                    continue
                prompt, budget = request
                body = await asyncio.to_thread(self.post, "/completions", {
                    "model": adapter, "prompt": prompt, "add_special_tokens": False,
                    "max_tokens": budget, "temperature": 1.0, "top_p": 1.0,
                    "top_k": 0, "min_p": 0.0, "repetition_penalty": 1.0,
                    "stop_token_ids": eos, "seed": seed, "return_token_ids": True,
                    "logprobs": 1, "skip_special_tokens": False,
                })
                payload = json.loads(body)
                choice, = payload["choices"]
                tokens = choice.get("token_ids")
                logprobs = (choice.get("logprobs") or {}).get("token_logprobs")
                if (payload["model"] != adapter or not isinstance(tokens, list)
                        or not isinstance(logprobs, list) or len(tokens) != len(logprobs)
                        or any(value is None or not math.isfinite(value) for value in logprobs)):
                    raise RuntimeError("vLLM returned an unexpected adapter, token IDs or log probabilities")
                if choice["finish_reason"] == "stop" and tokens and tokens[-1] not in eos:
                    raise RuntimeError("vLLM stopped without returning the expected end token")
                request = stream.send((tokens, torch.tensor(logprobs, dtype=torch.float32)))
                seed += 1_000_003
        except StopIteration as done:
            return done.value

    async def sample(self, model, streams, eos, seed, on_result=None):
        with tempfile.TemporaryDirectory(prefix=".rollout-", dir=self.output) as directory:
            path = Path(directory)
            model.save_pretrained(path, save_embedding_layers=False)
            return await self.sample_adapter(path, streams, eos, seed, on_result)

    async def sample_adapter(self, path, streams, eos, seed, on_result=None):
        # Give each snapshot a unique name so the server cannot reuse stale LoRA weights.
        adapter = f"airline-grpo-{uuid.uuid4().hex}"
        self.post("/load_lora_adapter", {"lora_name": adapter, "lora_path": str(path)})
        try:
            return await self.sample_served(adapter, streams, eos, seed, on_result)
        finally:
            self.post("/unload_lora_adapter", {"lora_name": adapter})

    async def sample_served(self, model_name, streams, eos, seed, on_result=None):
        async def run(index, stream):
            result = await self.run_stream(stream, model_name, eos, seed + index)
            if on_result is not None:
                on_result(index, result)
            return result

        results = await asyncio.gather(*(run(i, stream) for i, stream in enumerate(streams)),
                                       return_exceptions=True)
        for result in results:
            if isinstance(result, BaseException):
                raise result
        return results
