"""Turn an Experiment into a DAG of jobs. Every job is a shell command over the existing verl / vLLM fork recipes.

Nothing here re-implements the scheduler: the jobs only set the environment variables and Hydra overrides that
examples/precision_scheduler/{recipes,long_run,data} and tools/precision_scheduler already accept.

Layout under <workdir>:
  data/<key>/{train,test}.parquet          shared datasets (keyed by dataset + rows, reused across experiments)
  assets/<model>/zero_lora/                zero-delta LoRA adapter (heatmap profiling)
  experiments/<name>/
    config.resolved.json                   the experiment as run (+ digest)
    start/                                 shared step-0 adapter: every arm and seed starts from it
    calib/{heatmap,tail_w4,slope_probe}/   Tail-W4 calibration (only if an arm needs it); timing.json
    runs/<arm>/seed<k>/                    one RL run (recipe run dir: metrics/, traces/, checkpoints/, ...)
    eval/<arm>/seed<k>/step<k>.jsonl       held-out generations + .summary.json per checkpoint
    manifest.json                          what ran, where, with which code and config
"""

from __future__ import annotations

import ctypes
import functools
import shlex
from dataclasses import dataclass, field
from pathlib import Path

from .config import ArmCfg, Experiment

SAME_ENGINE_BF16 = "fixed_k100000000"  # dual-precision engine + LoRA fast path, never switches
# vLLM memory fraction for calibration jobs that have the GPU to themselves. TPOT does not depend on it, but the largest
# heatmap cell (batch 32 x 16384) has to fit in KV cache, which it does not at the runs' fraction on a 40GB GPU.
STANDALONE_GMEM = 0.90


@dataclass
class Job:
    name: str  # unique, e.g. "train/tail_w4/seed42"
    stage: str  # data | assets | calibrate | train | eval
    cmd: list[str]
    env: dict[str, str] = field(default_factory=dict)
    gpus: int = 0
    deps: list[str] = field(default_factory=list)
    done: Path | None = None  # marker written by the runner on success (skip when present)
    log: Path | None = None
    cwd: Path | None = None
    timed: bool = False  # wall clock recorded in the experiment's timing.json (calibration cost)

    def shell(self) -> str:
        env = " ".join(f"{k}={shlex.quote(v)}" for k, v in sorted(self.env.items()))
        return (env + " " if env else "") + " ".join(shlex.quote(c) for c in self.cmd)


@dataclass
class Paths:
    root: Path  # tailw4-release checkout
    verl: Path
    vllm: Path
    work: Path
    python: str

    @property
    def ps(self) -> Path:
        return self.verl / "examples" / "precision_scheduler"


@functools.lru_cache(maxsize=None)
def system_cudart12() -> bool:
    """True when a CUDA 12 runtime resolves through the system linker path (e.g. an apt CUDA 12 toolkit in /usr/lib)."""
    try:
        ctypes.CDLL("libcudart.so.12")
        return True
    except OSError:
        return False


class Planner:
    def __init__(self, exp: Experiment, paths: Paths):
        self.exp, self.p = exp, paths
        self.out = paths.work / "experiments" / exp.name
        self.jobs: list[Job] = []

    # ------------------------------------------------------------------ helpers
    def add(self, job: Job) -> Job:
        if job.done is None:
            job.done = self.out / ".done" / (job.name.replace("/", "__") + ".done")
        if job.log is None:
            job.log = self.out / "logs" / (job.name.replace("/", "__") + ".log")
        self.jobs.append(job)
        return job

    def py(self, *args: str | Path) -> list[str]:
        return [self.p.python, *map(str, args)]

    def base_env(self) -> dict[str, str]:
        # TRAINER here, not only in trainer_env: every recipe that builds a trainer (calibration rollouts, slope probe,
        # start adapter, runs) must use the configured engine; the scripts' own default is megatron.
        env = {"PYTHON_BIN": self.p.python, "PYTHONPATH": f"{self.p.vllm}:{self.p.verl}", "VLLM_USE_FLASHINFER_SAMPLER": "0",
               "TRAINER": self.exp.train.backend}
        if self.exp.train.backend == "megatron" and system_cudart12():
            # transformer-engine's cuDNN attention dlopens both libcudart.so.12 and .so.13 and refuses to run when both
            # resolve ("Multiple libcudart libraries found"). Our stack is CUDA 13, so a CUDA 12 runtime on the system
            # linker path forces Megatron's unfused attention (run_fullstep.sh ATTENTION_BACKEND; Megatron sets the NVTE_*
            # switches itself). Recorded in the manifest (preflight.megatron_attention_backend).
            env["ATTENTION_BACKEND"] = "unfused"
        return env

    def model_env(self) -> dict[str, str]:
        env = {"MODEL_KEY": self.exp.model.key}
        if self.exp.model.path:
            env["MODEL_PATH"] = self.exp.model.path
        if self.exp.model.int4_path:
            env["INT4_MODEL_PATH"] = self.exp.model.int4_path
        if self.exp.rollout.thinking is not None:
            env["ENABLE_THINKING"] = str(self.exp.rollout.thinking).lower()
        return env

    @property
    def model_id(self) -> str:
        return self.exp.model.path or self._overlay()["actor_rollout_ref"]["model"]["path"]

    @property
    def int4_id(self) -> str:
        return self.exp.model.int4_path or self._overlay()["actor_rollout_ref"]["rollout"]["precision_scheduler"]["int4_model"]

    def _overlay(self) -> dict:
        import yaml

        return yaml.safe_load((self.p.ps / "models" / f"{self.exp.model.key}.yaml").read_text())

    # ------------------------------------------------------------------ plan
    def build(self) -> list[Job]:
        self.jobs = []
        self.plan_data()
        self.plan_start_adapter()
        if self.exp.needs_calibration:
            self.plan_calibration()
        self.plan_runs()
        if self.exp.track == "accuracy":
            self.plan_eval()
        return self.jobs

    # data -----------------------------------------------------------------
    @property
    def train_dir(self) -> Path:
        d = self.exp.data
        band = "" if d.solve_rate is None else "_sr{}-{}".format(*d.solve_rate)
        return self.p.work / "data" / (f"{d.train}_{d.train_rows}{band}" if d.train != "parquet" else f"parquet_{self.exp.name}")

    @property
    def eval_file(self) -> Path:
        d = self.exp.data
        if d.eval == "bigmath":
            return self.train_dir / "validation.parquet"
        return self.p.work / "data" / "eval" / (f"{d.eval}_{d.eval_rows}.parquet" if d.eval != "parquet" else f"{self.exp.name}.parquet")

    @property
    def calib_file(self) -> Path:
        # Calibration prompts: the first rollout_steps * batch training prompts (as in the paper and the rebuttal). Only
        # their answer lengths are used. The bigmath build's calibration.parquet is not used.
        return self.train_dir / "train.parquet"

    def plan_data(self) -> None:
        d, data = self.exp.data, self.p.ps / "data"
        out = self.train_dir
        marker = out / ".complete"
        if d.train == "gsm8k":
            cmd = self.py(data / "prepare_gsm8k.py", "--hf", "openai/gsm8k", "--hf-limit", d.train_rows, "--output-dir", out,
                          "--tokenizer", self.model_id, "--train-size", d.train_rows, "--test-size", 32)
            # test.parquet here is only the recipe's (unused, test_freq=-1) val file; held-out eval is data/eval
        elif d.train == "bigmath":
            fetch = ("from huggingface_hub import snapshot_download; snapshot_download('open-r1/Big-Math-RL-Verified-Processed', "
                     "repo_type='dataset', revision='c79efbb6d3b75e3a2bcc27a5c569119918132345', allow_patterns=['level_3_4_5/*'])")
            band = [] if d.solve_rate is None else ["--min-solve-rate", d.solve_rate[0] / 64, "--max-solve-rate", d.solve_rate[1] / 64]
            cmd = ["bash", "-c", shlex.join(self.py("-c", fetch)) + " && " +
                   shlex.join(self.py(data / "prepare_bigmath.py", "splits", "--output-dir", out, "--train-size", d.train_rows, *band))]
        elif d.train == "eurus":
            # train.parquet = rows [0, train_rows); test.parquet = 32 rows right after (only so the recipe's val file exists)
            cmd = ["bash", "-c", " && ".join([
                shlex.join(self.py(data / "prepare_math_sets.py", "eurus", "--out", out / "train.parquet", "--start", 0, "--limit", d.train_rows)),
                shlex.join(self.py(data / "prepare_math_sets.py", "eurus", "--out", out / "test.parquet", "--start", d.train_rows, "--limit", 32)),
            ])]
        else:  # parquet
            cmd = ["bash", "-c", f"mkdir -p {shlex.quote(str(out))} && ln -sfn {shlex.quote(d.train_parquet)} {shlex.quote(str(out / 'train.parquet'))}"
                   f" && ln -sfn {shlex.quote(d.train_parquet)} {shlex.quote(str(out / 'test.parquet'))}"]
        self.add(Job("data/train", "data", cmd, env=self.base_env(), done=marker))

        if d.eval == "bigmath":
            return  # the validation split comes with the bigmath build
        f = self.eval_file
        if d.eval == "gsm8k_test":
            cmd = self.py(data / "prepare_math_sets.py", "gsm8k-test", "--out", f, "--limit", d.eval_rows)
        elif d.eval == "math500":
            cmd = self.py(data / "prepare_math_sets.py", "math500", "--out", f, "--limit", d.eval_rows or 500)
        elif d.eval == "eurus":
            if d.train == "eurus" and d.eurus_eval_start < d.train_rows + 32:
                raise ValueError("data.eurus_eval_start overlaps the eurus training rows")
            cmd = self.py(data / "prepare_math_sets.py", "eurus", "--out", f, "--start", d.eurus_eval_start, "--limit", d.eval_rows or 512)
        else:
            cmd = ["bash", "-c", f"mkdir -p {shlex.quote(str(f.parent))} && ln -sfn {shlex.quote(d.eval_parquet)} {shlex.quote(str(f))}"]
        self.add(Job("data/eval", "data", cmd, env=self.base_env(), done=f.with_suffix(".complete")))

    # shared start adapter -------------------------------------------------------
    @property
    def start_dir(self) -> Path:
        return self.out / "start"

    @property
    def start_adapter(self) -> Path:
        return self.start_dir / "adapter"

    def plan_start_adapter(self) -> None:
        """Step-0 LoRA written once (BF16, no training step) and exported as a PEFT adapter: every arm and seed starts
        from these exact weights (long_run/train_arm.sh SAVE_INITIAL_CHECKPOINT / EXIT_AFTER_INITIAL_CHECKPOINT)."""
        run = self.start_dir / "run"
        env = {**self.base_env(), **self.model_env(), **self.trainer_env(), "RUN_DIR": str(run), "POLICY": "bf16",
               "SAVE_INITIAL_CHECKPOINT": "1", "EXIT_AFTER_INITIAL_CHECKPOINT": "1", "DATA_DIR": str(self.train_dir)}
        ckpt = run / "checkpoints" / "global_step_0"
        mg = ckpt / "actor" / "model" / "huggingface" / "adapter"  # Megatron-Bridge layout; FSDP is exported below
        mcore = ckpt / "actor" / "model" / "dist_ckpt"
        q = shlex.quote
        script = (
            f"bash {q(str(self.p.ps / 'long_run' / 'train_arm.sh'))} && rm -rf {q(str(self.start_adapter))} && "
            # Megatron: the PEFT files (vLLM, eval) plus the adapter-only Megatron dist checkpoint next to them, which is what
            # Megatron-Bridge's model.lora.adapter_path loads; one directory serves both readers.
            f"if [ -f {q(str(mg / 'adapter_config.json'))} ]; then cp -r {q(str(mg))} {q(str(self.start_adapter))} && "
            f"cp -r {q(str(mcore))}/. {q(str(self.start_adapter))}/; "
            f"else {shlex.join(self.py(self.p.ps / 'long_run' / 'evaluate_lora_patch.py', 'export-adapter', ckpt, '--out', self.start_adapter))}; fi"
        )
        self.add(Job("assets/start_adapter", "assets", ["bash", "-c", script], env=env, gpus=1, deps=["data/train"]))

        zero = self.p.work / "assets" / self.exp.model.key / f"zero_lora_r{self.exp.lora_rank}"
        self.add(Job("assets/zero_lora", "assets",
                     self.py(self.p.vllm / "tools" / "rollout_lora" / "make_zero_lora.py", "--model", self.model_id,
                             "--output", zero, "--rank", self.exp.lora_rank),
                     env=self.base_env(), done=zero / ".complete"))
        self.zero_lora = zero

        if any(a.low_precision == "w8a16" for a in self.exp.arms):
            self.add(Job("assets/w8a16", "assets",
                         [self.quant_python, str(self.p.verl / "scripts" / "precision_scheduler" / "quantize_w8a16.py"),
                          "--model", self.model_id, "--calib-gsm8k", "--output-dir", str(self.w8_path)],
                         env=self.base_env(), gpus=1, done=self.w8_path / ".complete"))

    @property
    def quant_python(self) -> str:
        # llm-compressor lives in its own env (setup.sh --with-quant): it pins a different transformers.
        import os

        return os.environ.get("TAILW4_QUANT_PYTHON", str(self.p.root / ".venv-quant" / "bin" / "python"))

    @property
    def w8_path(self) -> Path:
        return self.p.work / "assets" / self.exp.model.key / "w8a16"

    def low_precision_path(self, arm: ArmCfg) -> str | None:
        if arm.low_precision == "w8a16":
            return str(self.w8_path)
        return arm.low_precision_path

    # calibration ---------------------------------------------------------------
    @property
    def calib(self) -> Path:
        return self.out / "calib"

    def plan_calibration(self) -> None:
        c, r = self.exp.calibration, self.exp.rollout
        overlay = self._overlay()
        targets = overlay["actor_rollout_ref"]["model"].get("target_modules")
        heat = self.calib / "heatmap"
        heat_cmd = self.py(
            self.p.vllm / "tools" / "precision_scheduler" / "tpot_heatmap.py", "--model", self.model_id,
            "--int4-model", self.int4_id, "--precisions", "bf16,int4", "--adapter", self.zero_lora,
            "--max-lora-rank", self.exp.lora_rank, "--batch-sizes", ",".join(map(str, c.heatmap_batch_sizes)),
            "--seq-lens", ",".join(map(str, c.heatmap_seq_lens)), "--warmup-steps", 2, "--measurement-steps", 9,
            "--measurement-repetitions", 1, "--initial-precision-warmup-steps", 9,
            "--gpu-memory-utilization", max(r.gpu_memory_utilization, STANDALONE_GMEM), "--tensor-parallel-size", 1, "--no-plots",
            # The tool skips cells above 80% of the KV blocks, which on a 40GB GPU drops the largest INT4 cell (82%) and with
            # it the whole calibration. Its hangs were at 93% and up; at 90% every request still has spare blocks.
            "--kv-capacity-fraction", 0.9,
            "--output-dir", heat)
        if targets:
            heat_cmd[-2:-2] = ["--lora-target-modules", ",".join(targets)]
        heat_env = {**self.base_env(), "ROLLOUT_QLORA": "1", "VLLM_LORA_ENABLE_DUAL_STREAM": "1",
                    "VLLM_ROLLOUT_LORA_FUSE_PACKED": "1", "VLLM_DUAL_PRECISION_BF16_LAYERS": "none"}
        self.add(Job("calibrate/heatmap", "calibrate", heat_cmd, env=heat_env, gpus=1, deps=["assets/zero_lora"], timed=True))

        tail = self.calib / "tail_w4"
        env = {**self.base_env(), **self.model_env(), "RUN_DIR": str(tail), "INT4_MODEL_PATH": self.int4_id,
               "MODEL_PATH": self.model_id, "INITIAL_BATCH": str(c.batch), "ROLLOUT_STEPS": str(c.rollout_steps),
               "RESPONSE_CAP": str(r.response_cap), "PROMPT_CAP": str(r.prompt_cap), "DATA_DIR": str(self.train_dir),
               "DATA_FILE": str(self.calib_file), "ROLLOUT_SEED": str(r.seed)}
        # Path 1 builds the trainer next to vLLM, so it needs the runs' memory split; path 2 is vLLM alone.
        env.update({**self.memory_env(), "GPU_MEMORY_UTILIZATION": str(max(r.gpu_memory_utilization, STANDALONE_GMEM))})
        env["CUT_QUANTILES"] = ",".join(map(str, c.cut_quantiles))
        self.add(Job("calibrate/tail_w4", "calibrate", ["bash", str(self.p.ps / "recipes" / "calibrate_tail_w4.sh")],
                     env=env, gpus=1, deps=["data/train"], timed=True))
        self.bf_trace = tail / "bf16" / "traces" / "request_lifetimes_replica000_node000.jsonl"
        self.w4_trace = tail / "tail_w4" / "request_lifetimes_replica000_node000.jsonl"

        # Downstream slope (trainer seconds per sampled token), priced into the policy. Fixed value, or fit from a
        # short BF16 full-step probe on this machine (the probe's wall clock counts as preparation cost).
        self.slope_file = self.calib / "downstream_slope.json"
        if c.downstream_slope == "auto":
            probe = self.calib / "slope_probe"
            penv = {**self.base_env(), **self.model_env(), **self.trainer_env(), "RUN_DIR": str(probe),
                    "POLICY": SAME_ENGINE_BF16, "TOTAL_STEPS": str(c.slope_probe_steps), "SAVE_FREQ": "-1",
                    "DATA_DIR": str(self.train_dir), "INITIAL_LORA_ADAPTER_PATH": str(self.start_adapter)}
            q = shlex.quote
            dp = " ".join(self.dp_overrides())
            script = (
                f"bash {q(str(self.p.ps / 'long_run' / 'train_arm.sh'))} {dp} && "
                f"{q(self.p.python)} -m verl.experimental.precision_scheduler.cli fit-downstream --kind metrics "
                f"--inputs {q(str(probe / 'metrics'))}/*/*.jsonl --output {q(str(self.slope_file))}"
            )
            self.add(Job("calibrate/slope_probe", "calibrate", ["bash", "-c", script], env=penv,
                         gpus=self.exp.gpus_per_run, deps=["assets/start_adapter"], timed=True))
        else:
            self.add(Job("calibrate/slope_probe", "calibrate",
                         ["bash", "-c", f"mkdir -p {shlex.quote(str(self.calib))} && echo '{{\"inline_slope_seconds_per_token\": "
                          f"{float(c.downstream_slope)}, \"source\": \"config\"}}' > {shlex.quote(str(self.slope_file))}"]))

        # Static Tail-W4 policy = revision 0 of the online watcher, written by the watcher itself (watch-ema
        # --initialize-only on an empty scratch run dir) with the same arguments the online arms pass, so the static
        # and online arms start from byte-identical policies (same switch floor, same prompt grid).
        o = c.online
        build = self.py("-m", "verl.experimental.precision_scheduler.cli", "watch-ema", "--initialize-only",
                        "--run-dir", self.calib / "static_init", "--policy", self.calib / "policy_static.json",
                        "--steps", 1, *self.watcher_args())
        slope_arg = f"--downstream-slope $({shlex.quote(self.p.python)} -c 'import json,sys; print(json.load(open(sys.argv[1]))[\"inline_slope_seconds_per_token\"])' {shlex.quote(str(self.slope_file))})"
        self.add(Job("calibrate/policy", "calibrate", ["bash", "-c", shlex.join(build) + " " + slope_arg],
                     env=self.base_env(), deps=["calibrate/heatmap", "calibrate/tail_w4", "calibrate/slope_probe"], timed=True))

    def watcher_args(self) -> list:
        """Policy-building arguments shared by the static policy and every online arm's watcher."""
        r, o = self.exp.rollout, self.exp.calibration.online
        return ["--batch", self.per_replica_requests, "--cap", r.response_cap, "--prompt-max", r.prompt_cap,
                "--bf-trace", self.bf_trace, "--w4-cont-trace", self.w4_trace,
                "--heatmap", self.calib / "heatmap" / "heatmap.json",
                "--calibration-requests", o.calibration_requests, "--update", o.update, "--rho", o.rho,
                "--prior-weight", o.prior_weight, "--max-step-tokens", o.max_step_tokens]

    # runs ----------------------------------------------------------------------
    @property
    def per_replica_requests(self) -> int:
        total = self.exp.requests_per_step
        if total % self.exp.gpus_per_run:
            raise ValueError(f"prompts_per_step * n = {total} is not divisible by gpus_per_run = {self.exp.gpus_per_run}")
        return total // self.exp.gpus_per_run

    def algo_overrides(self) -> list[str]:
        """Hydra overrides shared by every training arm (kept identical across arms for a fair comparison)."""
        t = self.exp.train
        if not t.rollout_is:
            return []
        return [f"algorithm.rollout_correction.rollout_is={t.rollout_is}",
                f"algorithm.rollout_correction.rollout_is_threshold={t.rollout_is_threshold}"]

    def dp_overrides(self) -> list[str]:
        """Data parallel for the static-policy runs (continuous_ema.sh sets the same keys from DP_SIZE)."""
        g = self.exp.gpus_per_run
        if g == 1:
            return []
        out = [f"trainer.n_gpus_per_node={g}", "trainer.balance_batch=True"]
        if self.exp.train.backend == "fsdp2":
            out += [f"actor_rollout_ref.actor.fsdp_config.fsdp_size={g}", f"actor_rollout_ref.ref.fsdp_config.fsdp_size={g}"]
        return out

    def memory_env(self) -> dict[str, str]:
        """GPU memory split between vLLM and the trainer, for every job that runs both on one GPU."""
        env = {"GMEM": str(self.exp.rollout.gpu_memory_utilization)}
        if self.exp.train.param_offload:
            env["ACTOR_PARAM_OFFLOAD"] = "true"
        return env

    def trainer_env(self) -> dict[str, str]:
        r, t = self.exp.rollout, self.exp.train
        return {"TRAIN_BATCH_SIZE": str(r.prompts_per_step), "ROLLOUT_N": str(r.n), "RESPONSE_CAP": str(r.response_cap),
                "PROMPT_CAP": str(r.prompt_cap), **self.memory_env(), "ACTOR_LR": str(t.lr),
                "USE_KL_LOSS": str(t.kl_loss), "RUN_TIMEOUT": t.timeout, "MAX_ATTEMPTS": "3", "MAX_CKPT_TO_KEEP": "null",
                "TRAINER": t.backend}

    def run_dir(self, arm: ArmCfg, seed: int) -> Path:
        return self.out / "runs" / arm.name / f"seed{seed}"

    def plan_runs(self) -> None:
        e = self.exp
        save = e.train.save_every if e.track == "accuracy" else -1
        for arm in e.arms:
            for seed in e.seeds:
                run = self.run_dir(arm, seed)
                env = {**self.base_env(), **self.model_env(), **self.trainer_env(), "RUN_DIR": str(run),
                       "TOTAL_STEPS": str(e.train.steps), "SAVE_FREQ": str(save), "ROLLOUT_SEED": str(seed),
                       "DATA_DIR": str(self.train_dir), "EXPERIMENT_NAME": f"{arm.name}_seed{seed}",
                       "PROJECT_NAME": e.name}
                deps = ["assets/start_adapter"]
                if not arm.fast_path:
                    env["LORA_FAST_PATH"] = "false"
                # Same key choice as long_run/train_arm.sh: FSDP reads model.lora_adapter_path, Megatron-Bridge reads
                # model.lora.adapter_path. The wrong key is silently ignored and the arm trains from its own random LoRA.
                adapter_key = "lora.adapter_path" if e.train.backend == "megatron" else "lora_adapter_path"
                adapter_override = f"actor_rollout_ref.model.{adapter_key}={self.start_adapter}"
                dp = self.dp_overrides()
                extra = self.algo_overrides()
                if arm.policy == "tail_w4_online":
                    o, c = e.calibration.online, e.calibration
                    env.pop("TRAIN_BATCH_SIZE")
                    env.update({"RUNNER": "full_step", "INITIAL_BATCH": str(self.per_replica_requests), "DP_SIZE": str(e.gpus_per_run),
                                "POLICY_PATH": str(run / "policy.json"), "BF_TRACE": str(self.bf_trace),
                                "W4_CONT_TRACE": str(self.w4_trace), "HEATMAP": str(self.calib / "heatmap" / "heatmap.json"),
                                "EMA_UPDATE": o.update, "EMA_PRIOR_WEIGHT": str(o.prior_weight), "EMA_RHO": str(o.rho),
                                "EMA_MAX_STEP_TOKENS": str(o.max_step_tokens),
                                "EMA_BF16_PROBE_EVERY": str(o.bf16_probe_every),
                                # a requeued job resumes from the last checkpoint (continuous_ema.sh rewind-run)
                                "ALLOW_RESUME": "1",
                                "WATCHER_EXTRA_ARGS": f"--calibration-requests {o.calibration_requests} --prompt-max {e.rollout.prompt_cap}"})
                    slope = (f"DOWNSTREAM_SLOPE=$({shlex.quote(self.p.python)} -c 'import json,sys; print(json.load(open(sys.argv[1]))"
                             f"[\"inline_slope_seconds_per_token\"])' {shlex.quote(str(self.slope_file))})")
                    cmd = ["bash", "-c", f"export {slope} && exec bash {shlex.quote(str(self.p.ps / 'recipes' / 'continuous_ema.sh'))} "
                           f"{shlex.quote(adapter_override)} actor_rollout_ref.actor.old_log_prob_calculate_entropy=false"
                           + "".join(" " + shlex.quote(x) for x in extra)]
                    deps += ["calibrate/policy"]
                else:
                    env["POLICY"] = self.policy_spec(arm)
                    env["INITIAL_LORA_ADAPTER_PATH"] = str(self.start_adapter)
                    if self.low_precision_path(arm):
                        env["INT4_MODEL_PATH"] = self.low_precision_path(arm)
                        if arm.low_precision:
                            deps += ["assets/w8a16"]
                    cmd = ["bash", str(self.p.ps / "long_run" / "train_arm.sh"), *dp, *extra]
                    if arm.policy == "tail_w4_static":
                        deps += ["calibrate/policy"]
                self.add(Job(f"train/{arm.name}/seed{seed}", "train", cmd, env=env, gpus=e.gpus_per_run, deps=deps))

    def policy_spec(self, arm: ArmCfg) -> str:
        return {
            "bf16": SAME_ENGINE_BF16,
            "bf16_plain": "bf16",
            "uniform_w4": "full_w4",
            "fixed_k": f"fixed_k{arm.k}",
            "tail_w4_static": str(self.calib / "policy_static.json"),
        }[arm.policy]

    # eval ----------------------------------------------------------------------
    def plan_eval(self) -> None:
        e = self.exp
        ev = self.p.ps / "long_run" / "evaluate_lora_patch.py"
        common = ["--base-model", self.model_id, "--data", str(self.eval_file),
                  "--max-response-tokens", str(e.eval.max_response_tokens), "--max-prompt-tokens", str(e.rollout.prompt_cap),
                  "--max-lora-rank", str(e.lora_rank), "--seed", str(e.eval.seed)]
        if not e.eval.thinking:
            common.append("--no-thinking")
        data_dep = ["data/train"] if e.data.eval == "bigmath" else ["data/eval"]
        if 0 in e.eval.steps:  # identical for every arm and seed: evaluated once
            out = self.out / "eval" / "start" / "step0.jsonl"
            self.add(Job("eval/start/step0", "eval", self.py(ev, *common, "--adapter", self.start_adapter, "--checkpoint-step", 0,
                                                              "--configuration", "start", "--output", out),
                         env=self.base_env(), gpus=1, deps=["assets/start_adapter", *data_dep], done=out.with_suffix(".summary.json")))
        for arm in e.arms:
            for seed in e.seeds:
                run = self.run_dir(arm, seed)
                for step in (s for s in e.eval.steps if s):
                    out = self.out / "eval" / arm.name / f"seed{seed}" / f"step{step}.jsonl"
                    self.add(Job(f"eval/{arm.name}/seed{seed}/step{step}", "eval",
                                 self.py(ev, *common, "--adapter", run / "checkpoints" / f"global_step_{step}",
                                         "--checkpoint-step", step, "--configuration", arm.name, "--output", out),
                                 env=self.base_env(), gpus=1, deps=[f"train/{arm.name}/seed{seed}", *data_dep],
                                 done=out.with_suffix(".summary.json")))
