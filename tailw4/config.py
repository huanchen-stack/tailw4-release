"""Experiment config: one YAML file = one experiment = arms x seeds on one model and one dataset.

Everything an arm may NOT change (data, sampling, batch, steps, seeds, starting adapter, GPUs per run) lives at the
experiment level, so two arms of the same experiment cannot drift apart by construction. An arm only picks a
rollout precision policy (and, for the uniform-W8 control, the low-precision checkpoint).
"""

from __future__ import annotations

import copy
import hashlib
import json
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

import yaml

TRACKS = ("accuracy", "efficiency")
MODELS = ("qwen3_5_4b", "qwen3_5_9b", "phi4_mini_reasoning")
DATASETS = ("gsm8k", "bigmath", "eurus", "math500", "parquet")
EVAL_SETS = ("gsm8k_test", "math500", "eurus", "bigmath", "parquet")  # bigmath = validation split of the bigmath build

# Arm policies. "bf16" = BF16 on the SAME dual-precision engine (LoRA fast path on, never switches): the fair
# baseline. "bf16_plain" = stock vLLM LoRA path, reported only as an extra, labeled arm.
POLICIES = ("bf16", "bf16_plain", "uniform_w4", "tail_w4_online", "tail_w4_static", "fixed_k")
NEEDS_CALIBRATION = ("tail_w4_online", "tail_w4_static")


class ConfigError(ValueError):
    pass


@dataclass
class ModelCfg:
    key: str
    path: str | None = None  # BF16 checkpoint (HF id or local dir); default: the overlay's HF id
    int4_path: str | None = None  # INT4 shadow checkpoint; default: the overlay's


@dataclass
class DataCfg:
    train: str  # one of DATASETS
    eval: str  # one of EVAL_SETS
    train_rows: int = 2048
    eval_rows: int = 0  # 0 = the whole held-out set
    train_parquet: str | None = None  # when train == parquet
    eval_parquet: str | None = None  # when eval == parquet
    # bigmath: range of llama8b_solve_rate in 1/64 units, both ends included (null = 2..16, the hard band)
    solve_rate: list[int] | None = None
    eurus_eval_start: int = 100000  # eurus held-out rows start here (train rows start at 0)


@dataclass
class RolloutCfg:
    prompts_per_step: int = 16
    n: int = 4
    response_cap: int = 24576
    prompt_cap: int = 2048
    seed: int = 42
    gpu_memory_utilization: float = 0.5
    thinking: bool | None = None  # the chat template's enable_thinking, for rollouts and calibration (null = model overlay)


@dataclass
class TrainCfg:
    steps: int = 100
    save_every: int = 10
    lr: float = 1e-6
    kl_loss: bool = True
    timeout: str = "96h"
    # Training engine. fsdp2 (default): plain pip wheels. megatron: the paper's engine; needs ./setup.sh --megatron.
    backend: str = "fsdp2"
    # Rollout correction (verl algorithm.rollout_correction), applied to EVERY arm so the comparison stays fair.
    # null = off; "token" = token-level truncated IS (TIS); "sequence" = sequence-level IS.
    rollout_is: str | None = None
    rollout_is_threshold: float = 2.0
    # Keep the trainer's weights in CPU memory during rollouts, so vLLM can use that GPU memory for KV cache. Needed on
    # 40GB GPUs; costs a CPU<->GPU copy of the model around every trainer phase, the same in every arm.
    param_offload: bool = False


@dataclass
class OnlineCfg:
    update: str = "clock"  # paper main table: clock rule
    prior_weight: float = 64
    rho: float = 0.9
    max_step_tokens: int = 2000
    calibration_requests: int = 256
    # Every K-th rollout never switches, so the scheduler also observes the uncensored BF16 tail
    # (what would have happened without quantizing the tail). 0 = off (paper setting).
    bf16_probe_every: int = 0


@dataclass
class CalibrationCfg:
    rollout_steps: int = 8
    batch: int = 32
    cut_quantiles: list[float] = field(default_factory=lambda: [0.667, 0.75, 0.8, 0.9])
    heatmap_batch_sizes: list[int] = field(default_factory=lambda: [1, 2, 4, 8, 16, 32])
    heatmap_seq_lens: list[int] = field(
        default_factory=lambda: [1024, 2048, 3072, 4096, 5120, 6144, 7168, 8192, 12288, 16384]
    )
    downstream_slope: float | str = "auto"  # seconds per sampled token; auto = fit from a short BF16 probe
    slope_probe_steps: int = 4
    online: OnlineCfg = field(default_factory=OnlineCfg)


@dataclass
class ArmCfg:
    name: str
    policy: str
    k: int | None = None  # fixed_k: switch frontier in response tokens
    low_precision: str | None = None  # "w8a16": build a W8A16 checkpoint and serve it in the low-precision slot
    low_precision_path: str | None = None  # or bring your own low-precision checkpoint (uniform-W8 control)
    fast_path: bool = True  # False: LoRA fast path + dual stream off for this arm (ablation)
    label: str | None = None  # free text kept in the manifest


@dataclass
class EvalCfg:
    steps: list[int] = field(default_factory=list)  # checkpoint steps to evaluate; 0 = the shared start adapter
    max_response_tokens: int = 24576
    thinking: bool = True
    seed: int = 1234


@dataclass
class Experiment:
    name: str
    track: str
    model: ModelCfg
    data: DataCfg
    arms: list[ArmCfg]
    seeds: list[int] = field(default_factory=lambda: [42])
    gpus_per_run: int = 1
    rollout: RolloutCfg = field(default_factory=RolloutCfg)
    train: TrainCfg = field(default_factory=TrainCfg)
    calibration: CalibrationCfg = field(default_factory=CalibrationCfg)
    eval: EvalCfg = field(default_factory=EvalCfg)
    lora_rank: int = 16

    # ------------------------------------------------------------------ derived
    @property
    def needs_calibration(self) -> bool:
        return any(a.policy in NEEDS_CALIBRATION for a in self.arms)

    @property
    def requests_per_step(self) -> int:
        return self.rollout.prompts_per_step * self.rollout.n

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    def digest(self) -> str:
        return hashlib.sha256(json.dumps(self.to_dict(), sort_keys=True).encode()).hexdigest()[:12]


def _build(cls, raw: dict | None, where: str):
    raw = dict(raw or {})
    known = cls.__dataclass_fields__
    unknown = set(raw) - set(known)
    if unknown:
        raise ConfigError(f"{where}: unknown key(s) {sorted(unknown)}; allowed {sorted(known)}")
    if cls is CalibrationCfg and "online" in raw:
        raw["online"] = _build(OnlineCfg, raw["online"], f"{where}.online")
    return cls(**raw)


def load(path: str | Path, overrides: dict[str, Any] | None = None) -> Experiment:
    raw = yaml.safe_load(Path(path).read_text()) or {}
    if overrides:
        raw = _merge(raw, overrides)
    try:
        exp = Experiment(
            name=raw.pop("name"),
            track=raw.pop("track"),
            model=_build(ModelCfg, {"key": raw["model"]} if isinstance(raw.get("model"), str) else raw.get("model"), "model"),
            data=_build(DataCfg, raw.pop("data"), "data"),
            arms=[_build(ArmCfg, a, f"arms[{i}]") for i, a in enumerate(raw.pop("arms"))],
            seeds=list(raw.pop("seeds", [42])),
            gpus_per_run=int(raw.pop("gpus_per_run", 1)),
            rollout=_build(RolloutCfg, raw.pop("rollout", None), "rollout"),
            train=_build(TrainCfg, raw.pop("train", None), "train"),
            calibration=_build(CalibrationCfg, raw.pop("calibration", None), "calibration"),
            eval=_build(EvalCfg, raw.pop("eval", None), "eval"),
            lora_rank=int(raw.pop("lora_rank", 16)),
        )
    except KeyError as e:
        raise ConfigError(f"{path}: missing required key {e}") from None
    raw.pop("model", None)
    if raw:
        raise ConfigError(f"{path}: unknown top-level key(s) {sorted(raw)}")
    validate(exp)
    return exp


def _merge(base: dict, extra: dict) -> dict:
    out = copy.deepcopy(base)
    for k, v in extra.items():
        if isinstance(v, dict) and isinstance(out.get(k), dict):
            out[k] = _merge(out[k], v)
        else:
            out[k] = v
    return out


def parse_set(items: list[str]) -> dict[str, Any]:
    """--set a.b=c overrides -> nested dict (values parsed as YAML scalars)."""
    out: dict[str, Any] = {}
    for item in items:
        key, sep, value = item.partition("=")
        if not sep:
            raise ConfigError(f"--set expects key=value, got {item!r}")
        node = out
        parts = key.split(".")
        for p in parts[:-1]:
            node = node.setdefault(p, {})
        node[parts[-1]] = yaml.safe_load(value)
    return out


def validate(exp: Experiment) -> None:
    errs: list[str] = []
    if not exp.name.replace("_", "").replace("-", "").isalnum():
        errs.append(f"name {exp.name!r}: use [A-Za-z0-9_-]")
    if exp.track not in TRACKS:
        errs.append(f"track {exp.track!r} not in {TRACKS}")
    if exp.train.backend not in ("fsdp2", "megatron"):
        errs.append(f"train.backend {exp.train.backend!r} not in ('fsdp2', 'megatron')")
    if exp.model.key not in MODELS:
        errs.append(f"model {exp.model.key!r} not in {MODELS}")
    if exp.data.train not in DATASETS:
        errs.append(f"data.train {exp.data.train!r} not in {DATASETS}")
    if exp.data.eval not in EVAL_SETS:
        errs.append(f"data.eval {exp.data.eval!r} not in {EVAL_SETS}")
    if exp.data.train == "parquet" and not exp.data.train_parquet:
        errs.append("data.train=parquet needs data.train_parquet")
    if exp.data.eval == "parquet" and not exp.data.eval_parquet:
        errs.append("data.eval=parquet needs data.eval_parquet")
    if exp.data.eval == "bigmath" and exp.data.train != "bigmath":
        errs.append("data.eval=bigmath is the validation split of the bigmath build: needs data.train=bigmath")
    if exp.data.solve_rate is not None:
        sr = exp.data.solve_rate
        if exp.data.train != "bigmath":
            errs.append("data.solve_rate needs data.train=bigmath")
        if len(sr) != 2 or not all(isinstance(x, int) for x in sr) or not 0 <= sr[0] <= sr[1] <= 64:
            errs.append(f"data.solve_rate {sr}: give [low, high] in 1/64 units")
    if exp.rollout.thinking is not None and exp.eval.steps and exp.rollout.thinking != exp.eval.thinking:
        errs.append(f"rollout.thinking={exp.rollout.thinking} but eval.thinking={exp.eval.thinking}: evaluate the mode that was trained")
    if exp.data.train == "math500":
        errs.append("data.train=math500 would train on a test set")
    names = [a.name for a in exp.arms]
    if len(set(names)) != len(names):
        errs.append(f"duplicate arm names {names}")
    if not exp.arms:
        errs.append("no arms")
    for a in exp.arms:
        if not a.name.replace("_", "").isalnum():
            errs.append(f"arm name {a.name!r}: use [A-Za-z0-9_]")
        if a.policy not in POLICIES:
            errs.append(f"arm {a.name}: policy {a.policy!r} not in {POLICIES}")
        if a.policy == "fixed_k" and not a.k:
            errs.append(f"arm {a.name}: fixed_k needs k")
        if (a.low_precision or a.low_precision_path) and a.policy != "uniform_w4":
            errs.append(f"arm {a.name}: low_precision(_path) is only for policy uniform_w4 (uniform W8 control)")
        if a.low_precision and a.low_precision_path:
            errs.append(f"arm {a.name}: give low_precision or low_precision_path, not both")
        if a.low_precision not in (None, "w8a16"):
            errs.append(f"arm {a.name}: low_precision must be w8a16")
        if a.low_precision and exp.model.key == "phi4_mini_reasoning":
            errs.append(f"arm {a.name}: the W8A16 builder supports the Qwen3.5 models only; use low_precision_path")
        if not a.fast_path and a.policy in ("bf16_plain",):
            errs.append(f"arm {a.name}: bf16_plain has no fast path to turn off")
    if not exp.seeds or len(set(exp.seeds)) != len(exp.seeds):
        errs.append(f"seeds must be a non-empty list of distinct ints, got {exp.seeds}")
    if exp.gpus_per_run < 1:
        errs.append("gpus_per_run must be >= 1")
    c = exp.calibration
    if isinstance(c.downstream_slope, str) and c.downstream_slope != "auto":
        errs.append("calibration.downstream_slope: a float or 'auto'")
    if exp.train.rollout_is not in (None, "token", "sequence"):
        errs.append("train.rollout_is: null | token | sequence")
    if c.online.bf16_probe_every < 0 or c.online.bf16_probe_every == 1:
        errs.append("calibration.online.bf16_probe_every: 0 (off) or >= 2")
    if c.online.update not in ("clock", "weighted", "ema"):
        errs.append("calibration.online.update: clock | weighted | ema")
    if exp.track == "accuracy":
        if not exp.eval.steps:
            errs.append("accuracy track: eval.steps must list the checkpoints to evaluate (e.g. [0, 50, 100])")
        bad = [s for s in exp.eval.steps if s != 0 and (s > exp.train.steps or s % exp.train.save_every)]
        if bad:
            errs.append(f"eval.steps {bad}: must be 0 or a multiple of train.save_every <= train.steps")
    if errs:
        raise ConfigError("invalid experiment config:\n  - " + "\n  - ".join(errs))
