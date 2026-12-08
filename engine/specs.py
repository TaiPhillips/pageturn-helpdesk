"""What runs on the GPU: one EngineSpec per serving engine.

The backend's Modal code (backend/modal_engine.py) never hard-codes vLLM. It asks the spec for the image, the
command, the port and how to read the start-up log. Assignment 6 adds an SGLang spec with the same shape (port 30000,
`python -m sglang.launch_server …`, `sglang:` metrics).

Every value here was tested in the spike, on a T4.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
WATCHDOG_LOCAL = ROOT / "engine" / "watchdog.py"
WATCHDOG_REMOTE = "/app/watchdog.py"
CACHE_MOUNT = "/cache"


@dataclass(frozen=True)
class Phase:
    """One start-up milestone, recognised by a regex on a log line. `detail` (optional) is a format string
    filled from the regex's named groups, shown to the visitor (e.g. "3.04 GiB")."""
    key: str
    label: str
    pattern: str
    detail: str = ""

    def match(self, line: str) -> str | None:
        m = re.search(self.pattern, line)
        if not m:
            return None
        return self.detail.format(**m.groupdict()) if self.detail else ""


@dataclass(frozen=True)
class EngineSpec:
    key: str                       # "vllm" (A6 adds "sglang")
    label: str
    port: int
    base_model: str
    served_name: str               # the name requests use for the base model
    adapters: dict[str, str]       # served name → Hugging Face repo
    packages: tuple[str, ...]
    python_version: str
    server_args: tuple[str, ...]   # the engine command, without the API key
    api_key_flag: str
    phases: tuple[Phase, ...]
    harmless: tuple[str, ...]      # log lines that look alarming but are expected (never shown as failures)
    env: dict[str, str] = field(default_factory=dict)
    gpu: str = "T4"

    def command(self, api_key: str, idle_minutes: float) -> list[str]:
        """The Sandbox command: the watchdog (stop layer 2), which runs the engine."""
        return ["python", WATCHDOG_REMOTE, "--idle-minutes", str(idle_minutes), "--port", str(self.port), "--",
                *self.server_args, f"{self.api_key_flag}={api_key}"]   # one token: a key may start with "-"

    def image(self):
        import modal   # imported here so the pure parts of this module work without Modal installed
        return (modal.Image.debian_slim(python_version=self.python_version)
                .uv_pip_install(*self.packages)
                .env(self.env)
                .add_local_file(WATCHDOG_LOCAL, WATCHDOG_REMOTE, copy=True))

    def is_harmless(self, line: str) -> bool:
        return any(re.search(p, line) for p in self.harmless)


# ----------------------------------------------------------------------------------------------------------------
# vLLM: the Session 3 lab's command (cell 4), adapted to Qwen2.5-1.5B-Instruct.
# Tested: spike run 1 (cold, 7 min 15 s) and run 2 (warm, 3 min 0 s).
# ----------------------------------------------------------------------------------------------------------------
_ADAPTERS = {
    "intent": "mahdi2020/qwen2.5-1.5B-ecommerce-lora-fine-tuned",   # rank 16: message → action intent
    "triage": "Ompatil19/SupportLM_V1.0.2",                          # rank 16: ticket → JSON triage
}

VLLM = EngineSpec(
    key="vllm",
    label="vLLM",
    port=8000,
    base_model="Qwen/Qwen2.5-1.5B-Instruct",
    served_name="qwen25",
    adapters=_ADAPTERS,
    packages=("vllm==0.33.0",),            # the lab's pin (0.34.0 did not start on Colab)
    python_version="3.12",
    server_args=(
        "vllm", "serve", "Qwen/Qwen2.5-1.5B-Instruct", "--served-model-name", "qwen25",
        "--host", "0.0.0.0", "--port", "8000",
        "--dtype", "half",                                  # T4 = compute capability 7.5: no bfloat16
        "--gpu-memory-utilization", "0.6", "--max-model-len", "4096", "--max-cudagraph-capture-size", "64",
        "--enable-auto-tool-choice", "--tool-call-parser", "hermes",
        "--enable-prompt-tokens-details",                   # usage.prompt_tokens_details.cached_tokens per reply
        "--enable-lora", "--max-lora-rank", "16", "--max-loras", "2", "--max-cpu-loras", "2",
        "--lora-modules", *[f"{k}={v}" for k, v in _ADAPTERS.items()],
    ),
    api_key_flag="--api-key",
    env={"HF_HOME": f"{CACHE_MOUNT}/hf", "VLLM_CACHE_ROOT": f"{CACHE_MOUNT}/vllm"},
    # Real lines from the spike logs, in the order they appear.
    phases=(
        Phase("engine", "Starting vLLM", r"\[watchdog [\d:]+\] starting engine"),
        Phase("weights", "Model weights loaded",
              r"Model loading took (?P<gib>[\d.]+) GiB memory and (?P<s>[\d.]+) seconds", "{gib} GiB"),
        Phase("compile", "Compiling the model", r"Compiling a graph|Using cache directory: .*torch_compile_cache"),
        Phase("graphs", "Capturing CUDA graphs", r"Capturing CUDA graphs"),
        Phase("memory", "Memory plan", r"GPU KV cache size: (?P<tokens>[\d,]+) tokens", "KV cache {tokens} tokens"),
        Phase("adapters", "Loading LoRA adapters", r"Loaded new LoRA adapter: name '(?P<name>\w+)'", "{name}"),
        Phase("api", "API server up", r"Application startup complete"),
    ),
    harmless=(
        r"Cannot use FA version 2",                        # printed as ERROR on a T4; vLLM uses another kernel
        r"Casting torch\.bfloat16 to torch\.float16",
        r"Attempted to load weight .*bfloat16 into parameter with dtype torch\.float16",
        r"Using default LoRA kernel configs",
        r"unauthenticated requests to the HF Hub",
        r"deprecated support for supporting different tokenizers for different LoRAs",
    ),
)

SPECS = {VLLM.key: VLLM}
