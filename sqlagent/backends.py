"""Model backends. The agent loop only sees ``Backend.generate``; each backend parses its own output format.

- ScriptedBackend / OracleBackend: deterministic, no GPU; used to test the harness and to build few-shot demos.
- HFBackend: Hugging Face transformers (Kaggle/Colab). NOT exercised by the local tests: the first real run is the GPU smoke test.
"""

from __future__ import annotations

import json
import re
from dataclasses import dataclass
from typing import Callable, Protocol, Sequence

from .sandbox import Sandbox
from .toolparse import parse_tool_call, plain_tool_calls


@dataclass
class Request:
    messages: list[dict]
    example_id: str
    step: int  # number of assistant turns already taken in this episode


@dataclass
class Generation:
    text: str = ""
    tool_call: dict | None = None  # {"name": str, "arguments": dict | str}
    error: str | None = None  # why no valid tool call could be extracted
    prompt_tokens: int = 0
    completion_tokens: int = 0


class Backend(Protocol):
    name: str

    def generate(self, requests: Sequence[Request], tools: list[dict] | None) -> list[Generation]: ...


def tool_gen(name: str, **arguments) -> Generation:
    text = "<tool_call>\n" + json.dumps({"name": name, "arguments": arguments}) + "\n</tool_call>"
    return Generation(text=text, tool_call={"name": name, "arguments": arguments})


class FunctionBackend:
    """Wrap ``fn(request) -> Generation``; handy for tests and for scripted failure modes."""

    name = "function"

    def __init__(self, fn: Callable[[Request], Generation]):
        self.fn = fn

    def generate(self, requests, tools):
        return [self.fn(r) for r in requests]


class ScriptedBackend:
    name = "scripted"

    def __init__(self, scripts: dict[str, list[Generation]]):
        self.scripts = scripts

    def generate(self, requests, tools):
        out = []
        for r in requests:
            script = self.scripts[r.example_id]
            out.append(script[r.step] if r.step < len(script) else Generation(error="script exhausted"))
        return out


class OracleBackend(ScriptedBackend):
    """Replays the gold SQL through the real tools. Styles:

    direct  : final_answer(gold)
    explore : list_tables -> run_sql(gold) -> final_answer(gold)
    full    : list_tables -> describe_table (up to 2 tables the gold SQL uses) -> run_sql -> final_answer
    """

    name = "oracle"

    def __init__(self, examples, style: str = "explore"):
        if style not in ("direct", "explore", "full"):
            raise ValueError(f"unknown oracle style: {style}")
        scripts = {}
        for e in examples:
            if style == "direct":
                steps = [tool_gen("final_answer", sql=e.gold_sql)]
            else:
                steps = [tool_gen("list_tables")]
                if style == "full":
                    with Sandbox(e.db_path) as sb:
                        used = [t for t in sb.table_names() if re.search(rf"(?<!\w){re.escape(t)}(?!\w)", e.gold_sql, re.I)]
                    steps += [tool_gen("describe_table", table=t) for t in used[:2]]
                steps += [tool_gen("run_sql", sql=e.gold_sql), tool_gen("final_answer", sql=e.gold_sql)]
            scripts[e.example_id] = steps
        super().__init__(scripts)


class HFBackend:
    def __init__(
        self,
        model_id: str,
        *,
        adapter: str | None = None,
        dtype: str = "float16",
        max_new_tokens: int = 512,
        temperature: float = 0.0,
        load_in_4bit: bool = False,
        template_kwargs: dict | None = None,
        max_prompt_tokens: int = 7000,
        schema_in_prompt: bool = True,
        plain_calls: bool = False,
        repetition_penalty: float | None = None,
    ):
        import torch
        import transformers
        from packaging.version import Version
        from transformers import AutoModelForCausalLM, AutoTokenizer

        self.name = f"hf:{model_id}" + (f"+{adapter}" if adapter else "")
        self.max_new_tokens = max_new_tokens
        self.temperature = temperature
        self.template_kwargs = template_kwargs or {}  # e.g. {"enable_thinking": False} for Qwen3
        self.max_prompt_tokens = max_prompt_tokens
        self.plain_calls = plain_calls  # history shows earlier calls as plain JSON text (matches --plain-calls training)
        self.repetition_penalty = repetition_penalty  # None: the model's generation_config default (1.05 for Qwen2.5!)
        self.schema_in_prompt = schema_in_prompt  # False: the template does not print the tool schemas (models fine-tuned without them)
        self.tok = AutoTokenizer.from_pretrained(model_id)
        self.tok.padding_side = "left"
        if self.tok.pad_token is None:
            self.tok.pad_token = self.tok.eos_token
        # `torch_dtype` was renamed `dtype` in transformers 4.56
        key = "dtype" if Version(transformers.__version__) >= Version("4.56") else "torch_dtype"
        kwargs = {key: getattr(torch, dtype), "device_map": "auto"}
        if load_in_4bit:
            from transformers import BitsAndBytesConfig

            kwargs["quantization_config"] = BitsAndBytesConfig(
                load_in_4bit=True, bnb_4bit_compute_dtype=torch.float16, bnb_4bit_quant_type="nf4"
            )
        self.model = AutoModelForCausalLM.from_pretrained(model_id, **kwargs)
        if adapter:
            from peft import PeftModel

            self.model = PeftModel.from_pretrained(self.model, adapter)
        self.model.eval()

    def generate(self, requests, tools):
        return self._generate_safe(list(requests), tools)

    def _generate_safe(self, requests, tools):
        import torch

        try:
            return self._generate_batch(requests, tools)
        except torch.cuda.OutOfMemoryError:
            if len(requests) == 1:
                raise
            torch.cuda.empty_cache()
            mid = len(requests) // 2  # retry as two smaller batches
            return self._generate_safe(requests[:mid], tools) + self._generate_safe(requests[mid:], tools)

    def _generate_batch(self, requests, tools):
        import torch

        prompts = [
            self.tok.apply_chat_template(plain_tool_calls(r.messages) if self.plain_calls else r.messages, tools=tools if self.schema_in_prompt else None, tokenize=False, add_generation_prompt=True, **self.template_kwargs)
            for r in requests
        ]
        lengths = [len(self.tok(p, add_special_tokens=False)["input_ids"]) for p in prompts]
        results: list[Generation | None] = [None] * len(requests)
        keep = []
        for i, n in enumerate(lengths):
            if n > self.max_prompt_tokens:
                results[i] = Generation(error=f"prompt too long ({n} tokens)", prompt_tokens=n)
            else:
                keep.append(i)
        if keep:
            enc = self.tok([prompts[i] for i in keep], return_tensors="pt", padding=True, add_special_tokens=False).to(self.model.device)
            gen_kwargs = {"max_new_tokens": self.max_new_tokens, "pad_token_id": self.tok.pad_token_id, "do_sample": self.temperature > 0}
            if self.repetition_penalty is not None:
                gen_kwargs["repetition_penalty"] = self.repetition_penalty
            if self.temperature > 0:
                gen_kwargs.update(temperature=self.temperature, top_p=0.95)
            with torch.no_grad():
                out = self.model.generate(**enc, **gen_kwargs)
            new = out[:, enc["input_ids"].shape[1]:]
            for row, i in enumerate(keep):
                text = self.tok.decode(new[row], skip_special_tokens=True).strip()
                n_new = int((new[row] != self.tok.pad_token_id).sum())
                n_prompt = int(enc["attention_mask"][row].sum())
                if tools is None:
                    results[i] = Generation(text=text, prompt_tokens=n_prompt, completion_tokens=n_new)
                else:
                    call, err = parse_tool_call(text)
                    results[i] = Generation(text=text, tool_call=call, error=err, prompt_tokens=n_prompt, completion_tokens=n_new)
        return results


class QuotaExhausted(SystemExit):
    """A per-day limit was hit; ends the whole run (finished episodes are already saved, so re-running resumes)."""


class ApiBackend:
    """OpenAI-compatible chat-completions endpoint with native tool calling (Groq, Gemini, OpenRouter).

    Keys come from environment variables, never from arguments. Free tiers rate-limit hard, so requests
    are retried with backoff on 429/5xx and sent from a small thread pool (``workers``).
    """

    PROVIDERS = {
        "groq": ("https://api.groq.com/openai/v1", "GROQ_API_KEY"),
        "gemini": ("https://generativelanguage.googleapis.com/v1beta/openai", "GEMINI_API_KEY"),
        "openrouter": ("https://openrouter.ai/api/v1", "OPENROUTER_API_KEY"),
    }

    def __init__(self, provider: str, model: str, *, temperature: float = 0.0, max_tokens: int = 1024,
                 workers: int = 2, max_retries: int = 6, base_url: str | None = None, api_key: str | None = None,
                 min_interval_s: float = 0.0, extra: dict | None = None):  # fmt: skip
        import os

        url, env = self.PROVIDERS[provider]
        self.base_url = (base_url or url).rstrip("/")
        self.api_key = api_key or os.environ.get(env, "")
        if not self.api_key:
            raise SystemExit(f"set the {env} environment variable")
        self.name = f"api:{provider}:{model}"
        self.model, self.temperature, self.max_tokens = model, temperature, max_tokens
        self.workers, self.max_retries, self.min_interval_s = workers, max_retries, min_interval_s
        self.extra = extra or {}  # provider-specific body fields, e.g. {"reasoning_effort": "low"}
        self._lock, self._last = __import__("threading").Lock(), 0.0

    @staticmethod
    def to_wire(messages: list[dict]) -> list[dict]:
        """Our canonical messages -> OpenAI wire format (string arguments, tool_call ids paired with results)."""
        out, pending, n = [], [], 0
        for m in messages:
            if m["role"] == "assistant" and m.get("tool_calls"):
                calls = []
                for tc in m["tool_calls"]:
                    n += 1
                    cid = f"call_{n}"
                    pending.append(cid)
                    fn = tc["function"]
                    args = fn["arguments"] if isinstance(fn["arguments"], str) else json.dumps(fn["arguments"])
                    calls.append({"id": cid, "type": "function", "function": {"name": fn["name"], "arguments": args}})
                out.append({"role": "assistant", "content": m.get("content") or None, "tool_calls": calls})
            elif m["role"] == "tool":
                out.append({"role": "tool", "tool_call_id": pending.pop(0) if pending else f"call_{n}", "content": m["content"]})
            else:
                out.append({"role": m["role"], "content": m["content"]})
        return out

    def _post(self, payload: dict) -> dict:
        import time

        import requests

        for attempt in range(self.max_retries + 1):
            if self.min_interval_s:
                with self._lock:
                    wait = self._last + self.min_interval_s - time.time()
                    if wait > 0:
                        time.sleep(wait)
                    self._last = time.time()
            try:
                r = requests.post(f"{self.base_url}/chat/completions", json=payload, timeout=120,
                                  headers={"Authorization": f"Bearer {self.api_key}"})  # fmt: skip
            except requests.RequestException as e:
                r, err = None, str(e)
            else:
                err = f"HTTP {r.status_code}: {r.text[:300]}"
                if r.status_code == 200:
                    return r.json()
                if r.status_code not in (408, 409, 429, 500, 502, 503, 504):
                    raise RuntimeError(err)  # bad key, bad request: retrying will not help
                if r.status_code == 429 and re.search(r"per day|\bRPD\b|\bTPD\b|daily|quota", r.text, re.I):
                    raise QuotaExhausted(f"daily quota exhausted, stop and retry later or switch model/provider: {r.text[:300]}")
            if attempt == self.max_retries:
                raise RuntimeError(f"gave up after {attempt + 1} attempts: {err}")
            retry_after = r.headers.get("retry-after") if r is not None else None
            delay = min(float(retry_after), 60) if retry_after and retry_after.replace(".", "").isdigit() else min(2**attempt * 2, 60)
            print(f"  [api] {err[:200]} -> retry {attempt + 1}/{self.max_retries} in {delay:.0f}s", file=__import__("sys").stderr, flush=True)
            time.sleep(delay)

    def _one(self, req: Request, tools):
        payload = {"model": self.model, "messages": self.to_wire(req.messages), "temperature": self.temperature, "max_tokens": self.max_tokens, **self.extra}
        if tools is not None:
            payload["tools"] = tools
        try:
            data = self._post(payload)
        except RuntimeError as e:
            return Generation(error=f"api error: {e}")
        choice = data["choices"][0]
        msg = choice["message"]
        usage = data.get("usage") or {}
        gen = Generation(text=msg.get("content") or "", prompt_tokens=usage.get("prompt_tokens", 0), completion_tokens=usage.get("completion_tokens", 0))
        calls = msg.get("tool_calls") or []
        if tools is None:
            return gen
        if not calls:
            gen.error = f"no tool call found (finish_reason={choice.get('finish_reason')}; if 'length', raise --max-new-tokens: reasoning models spend it before answering)"
            return gen
        fn = calls[0]["function"]  # one action per step; extra parallel calls are ignored
        try:
            args = json.loads(fn["arguments"]) if isinstance(fn["arguments"], str) else fn["arguments"]
        except json.JSONDecodeError:
            gen.error = "tool call arguments are not valid JSON"
            return gen
        gen.tool_call = {"name": fn["name"], "arguments": args or {}}
        return gen

    def generate(self, requests, tools):
        from concurrent.futures import ThreadPoolExecutor

        with ThreadPoolExecutor(self.workers) as pool:
            return list(pool.map(lambda r: self._one(r, tools), requests))
