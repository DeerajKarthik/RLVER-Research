#!/usr/bin/env python3
"""RLVER launcher entry point.

Loads a single YAML config, validates it, and launches training via Ray
or generates a SLURM sbatch file.
"""
from __future__ import annotations

import argparse
import atexit
import datetime as dt
import os
import subprocess
import sys
from pathlib import Path
from typing import Any, Dict, List, Tuple

import yaml

DEFAULT_CONFIG = "rlver_config.yaml"
TRAIN_MODULE = "verl.trainer.main_ppo"


def _print(prefix: str, message: str) -> None:
    print(f"{prefix} {message}")


def _die(message: str) -> None:
    _print("[ERROR]", message)
    sys.exit(1)


def _get_required(cfg: Dict[str, Any], path: List[str]) -> Any:
    current: Any = cfg
    for key in path:
        if not isinstance(current, dict) or key not in current:
            _die(f"Missing config field: {'.'.join(path)}")
        current = current[key]
    return current


def _is_positive_int(value: Any) -> bool:
    return isinstance(value, int) and value > 0


def _is_hf_model_id(model_path: str) -> bool:
    return (not model_path.startswith("/")) and model_path.count("/") == 1


def _load_config(config_path: Path) -> Dict[str, Any]:
    if not config_path.exists():
        _die(f"Config file not found: {config_path}")
    with config_path.open("r", encoding="utf-8") as f:
        data = yaml.safe_load(f)
    if not isinstance(data, dict):
        _die("Config file is empty or invalid YAML")
    return data


def _validate_config(cfg: Dict[str, Any]) -> None:
    model_path = _get_required(cfg, ["model", "path"])
    train_profile = _get_required(cfg, ["data", "train_profile"])
    algo_type = _get_required(cfg, ["algorithm", "type"])
    cluster_type = _get_required(cfg, ["cluster", "type"])

    if not isinstance(model_path, str) or not model_path.strip():
        _die("model.path must be a non-empty string")
    if not _is_hf_model_id(model_path):
        if not Path(model_path).expanduser().exists():
            _die(f"model.path not found on disk: {model_path}")

    if not isinstance(train_profile, str) or not train_profile.strip():
        _die("data.train_profile must be a non-empty string")
    if not Path(train_profile).expanduser().exists():
        _die(f"data.train_profile not found on disk: {train_profile}")

    if algo_type not in ["ppo", "grpo"]:
        _die("algorithm.type must be one of: ppo, grpo")

    if cluster_type not in ["ray", "slurm"]:
        _die("cluster.type must be one of: ray, slurm")

    gpus_per_node = _get_required(cfg, ["hardware", "gpus_per_node"])
    tp_size = _get_required(cfg, ["hardware", "tensor_parallel_size"])
    dp_size = _get_required(cfg, ["hardware", "data_parallel_size"])

    if not _is_positive_int(gpus_per_node):
        _die("hardware.gpus_per_node must be a positive integer")
    if not _is_positive_int(tp_size):
        _die("hardware.tensor_parallel_size must be a positive integer")
    if not _is_positive_int(dp_size):
        _die("hardware.data_parallel_size must be a positive integer")

    if tp_size * dp_size > gpus_per_node:
        _die("hardware.tensor_parallel_size * hardware.data_parallel_size must be <= hardware.gpus_per_node")


def _resolve_node_count(cfg: Dict[str, Any]) -> Tuple[int, str]:
    cluster_type = _get_required(cfg, ["cluster", "type"])
    if cluster_type == "ray":
        chief_ip = _get_required(cfg, ["cluster", "ray", "chief_ip"])
        worker_ips = _get_required(cfg, ["cluster", "ray", "worker_ips"])
        if not isinstance(worker_ips, list):
            _die("cluster.ray.worker_ips must be a list")
        is_single = chief_ip == "127.0.0.1" and len(worker_ips) == 0
        node_count = 1 if is_single else 1 + len(worker_ips)
        mode = "single-node" if is_single else "multi-node"
        return node_count, mode

    node_count = _get_required(cfg, ["cluster", "slurm", "nodes"])
    if not _is_positive_int(node_count):
        _die("cluster.slurm.nodes must be a positive integer")
    return node_count, "slurm"


def _build_env_vars(cfg: Dict[str, Any], repo_root: Path) -> Dict[str, str]:
    think_mode = _get_required(cfg, ["model", "think_mode"])
    if not isinstance(think_mode, bool):
        _die("model.think_mode must be true or false")

    env: Dict[str, str] = {
        "IF_THINK": "True" if think_mode else "False",
        "RAY_record_ref_creation_sites": "1",
        "HYDRA_FULL_ERROR": "1",
        "PYTHONUNBUFFERED": "1",
    }

    code_path = str((repo_root / "code").resolve())
    existing = os.environ.get("PYTHONPATH", "")
    if existing:
        env["PYTHONPATH"] = f"{code_path}{os.pathsep}{existing}"
    else:
        env["PYTHONPATH"] = code_path

    return env


def _bool_str(value: bool) -> str:
    return "True" if value else "False"


def _build_training_command(
    cfg: Dict[str, Any],
    run_name: str,
    output_dir: Path,
    node_count: int,
) -> List[str]:
    algo_type = _get_required(cfg, ["algorithm", "type"])
    grpo_rollout_n = _get_required(cfg, ["algorithm", "grpo_rollout_n"])
    model_path = _get_required(cfg, ["model", "path"])
    train_profile = _get_required(cfg, ["data", "train_profile"])
    tp_size = _get_required(cfg, ["hardware", "tensor_parallel_size"])
    dp_size = _get_required(cfg, ["hardware", "data_parallel_size"])
    total_epochs = _get_required(cfg, ["training", "total_epochs"])
    save_steps = _get_required(cfg, ["training", "save_steps"])
    log_steps = _get_required(cfg, ["training", "log_steps"])

    if not _is_positive_int(grpo_rollout_n):
        _die("algorithm.grpo_rollout_n must be a positive integer")
    if not _is_positive_int(total_epochs):
        _die("training.total_epochs must be a positive integer")
    if not _is_positive_int(save_steps):
        _die("training.save_steps must be a positive integer")
    if not _is_positive_int(log_steps):
        _die("training.log_steps must be a positive integer")

    adv_estimator = "grpo" if algo_type == "grpo" else "gae"
    rollout_n = grpo_rollout_n if algo_type == "grpo" else 1

    # Use tensor and data parallel sizes to derive GPUs per node in training flags.
    gpus_per_node_used = tp_size * dp_size

    flags: List[str] = [
        "data.virtual_dataset_size=32000",
        "data.val_virtual_dataset_size=320",
        "data.prompt_key=prompt",
        "data.train_batch_size=32",
        "data.val_batch_size=32",
        "data.max_prompt_length=5000",
        "data.max_response_length=10000",
        "data.return_raw_chat=True",
        f"data.train_files={train_profile}",
        f"algorithm.adv_estimator={adv_estimator}",
        "algorithm.kl_ctrl.kl_coef=0.0",
        f"actor_rollout_ref.thinking={_bool_str(_get_required(cfg, ['model', 'think_mode']))}",
        f"actor_rollout_ref.model.path={model_path}",
        "actor_rollout_ref.model.use_remove_padding=True",
        "actor_rollout_ref.actor.optim.lr=1e-6",
        "actor_rollout_ref.actor.optim.lr_warmup_steps_ratio=0.02",
        "actor_rollout_ref.actor.ppo_mini_batch_size=32",
        "actor_rollout_ref.actor.use_dynamic_bsz=True",
        "actor_rollout_ref.actor.ppo_max_token_len_per_gpu=48000",
        "actor_rollout_ref.actor.use_kl_loss=False",
        "actor_rollout_ref.actor.kl_loss_coef=0.0",
        "actor_rollout_ref.actor.fsdp_config.param_offload=False",
        "actor_rollout_ref.actor.fsdp_config.optimizer_offload=False",
        "+actor_rollout_ref.actor.use_loss_generation_mask=True",
        "actor_rollout_ref.rollout.name=vllm_multi_turn_via_chat",
        "+actor_rollout_ref.rollout.environment.name=url_environment",
        "+actor_rollout_ref.rollout.environment.per_turn_length=5000",
        "+actor_rollout_ref.rollout.environment.max_turns=8",
        "actor_rollout_ref.rollout.temperature=1.0",
        "actor_rollout_ref.rollout.top_p=1.0",
        f"actor_rollout_ref.rollout.n={rollout_n}",
        f"actor_rollout_ref.rollout.tensor_model_parallel_size={tp_size}",
        "actor_rollout_ref.rollout.gpu_memory_utilization=0.8",
        "actor_rollout_ref.rollout.disable_log_stats=False",
        "actor_rollout_ref.rollout.log_prob_max_token_len_per_gpu=48000",
        "actor_rollout_ref.rollout.enforce_eager=False",
        "actor_rollout_ref.rollout.free_cache_engine=False",
        "actor_rollout_ref.ref.fsdp_config.param_offload=True",
        "actor_rollout_ref.ref.log_prob_max_token_len_per_gpu=48000",
        "critic.optim.lr=5e-6",
        "critic.optim.lr_warmup_steps_ratio=0.05",
        f"critic.model.path={model_path}",
        "critic.ppo_mini_batch_size=32",
        "critic.model.use_remove_padding=True",
        "critic.model.fsdp_config.param_offload=False",
        "critic.model.fsdp_config.optimizer_offload=False",
        "critic.ppo_max_token_len_per_gpu=48000",
        "critic.forward_max_token_len_per_gpu=48000",
        "trainer.project_name=verl",
        f"trainer.experiment_name={run_name}",
        f"trainer.default_local_dir={str(output_dir)}",
        "trainer.logger=['console','wandb']",
        "+trainer.val_before_train=False",
        f"trainer.n_gpus_per_node={gpus_per_node_used}",
        f"trainer.nnodes={node_count}",
        f"trainer.save_freq={save_steps}",
        "trainer.save_rollout=True",
        f"trainer.test_freq={log_steps}",
        f"trainer.total_epochs={total_epochs}",
    ]

    return [sys.executable, "-m", TRAIN_MODULE, *flags]


def _format_command(cmd: List[str], env: Dict[str, str]) -> str:
    env_prefix = " ".join([f"{k}={v}" for k, v in env.items()])
    cmd_str = " ".join(cmd)
    return f"{env_prefix} {cmd_str}".strip()


def _write_launch_log(
    log_path: Path,
    cfg: Dict[str, Any],
    command_str: str,
    ray_steps: List[str],
    exit_code: int,
) -> None:
    log_path.parent.mkdir(parents=True, exist_ok=True)
    content = []
    content.append("# RLVER launch log")
    content.append(f"# Timestamp: {dt.datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
    content.append("")
    content.append("## Resolved config")
    content.append(yaml.safe_dump(cfg, sort_keys=False).strip())
    content.append("")
    content.append("## Training command")
    content.append(command_str)
    content.append("")
    content.append("## Ray setup steps")
    if ray_steps:
        content.extend(ray_steps)
    else:
        content.append("(none)")
    content.append("")
    content.append(f"## Exit code\n{exit_code}")

    log_path.write_text("\n".join(content) + "\n", encoding="utf-8")


def _run_prefixed(cmd: List[str], prefix: str) -> int:
    result = subprocess.run(cmd, capture_output=True, text=True)
    if result.stdout:
        for line in result.stdout.splitlines():
            _print(prefix, line)
    if result.stderr:
        for line in result.stderr.splitlines():
            _print(prefix, line)
    return result.returncode


def _build_ray_steps(cfg: Dict[str, Any], mode: str) -> List[str]:
    port = _get_required(cfg, ["cluster", "ray", "port"])
    chief_ip = _get_required(cfg, ["cluster", "ray", "chief_ip"])
    worker_ips = _get_required(cfg, ["cluster", "ray", "worker_ips"])
    steps = []
    if mode == "single-node":
        steps.append(f"ray start --head --port={port}")
    else:
        steps.append(f"ray start --head --port={port}")
        steps.append(f"ray start --address={chief_ip}:{port}")
        for worker in worker_ips:
            steps.append(f"ray start --address={chief_ip}:{port}  # worker {worker}")
    return steps


def main() -> None:
    parser = argparse.ArgumentParser(description="RLVER launcher")
    parser.add_argument("--config", default=DEFAULT_CONFIG, help="Path to config YAML")
    parser.add_argument("--dry-run", action="store_true", help="Print actions without executing")
    args = parser.parse_args()

    repo_root = Path(__file__).resolve().parent
    config_path = Path(args.config).expanduser()

    cfg = _load_config(config_path)
    _validate_config(cfg)

    run_name = _get_required(cfg, ["run", "name"])
    output_root = Path(_get_required(cfg, ["data", "output_dir"])).expanduser()
    output_dir = (output_root / run_name).resolve()

    node_count, mode = _resolve_node_count(cfg)
    env_vars = _build_env_vars(cfg, repo_root)
    train_cmd = _build_training_command(cfg, run_name, output_dir, node_count)
    command_str = _format_command(train_cmd, env_vars)

    timestamp = dt.datetime.now().strftime("%Y%m%d_%H%M%S")
    log_path = output_dir / f"launch_{timestamp}.log"

    cluster_type = _get_required(cfg, ["cluster", "type"])

    if cluster_type == "slurm":
        import slurm_gen
        slurm_gen.generate(cfg)
        _print("[SLURM]", f"Generated: run_{run_name}.sbatch")
        _print("[SLURM]", f"To submit: sbatch run_{run_name}.sbatch")
        _write_launch_log(log_path, cfg, command_str, ["slurm: generated sbatch"], 0)
        sys.exit(0)

    # Ray path
    ray_steps = _build_ray_steps(cfg, mode)

    if args.dry_run:
        _print("[DRY-RUN]", "================================================================")
        _print("[DRY-RUN]", f"RLVER Launch Plan -- {run_name}")
        _print("[DRY-RUN]", "================================================================")
        _print("[DRY-RUN]", f"Cluster mode : ray / {mode}")
        _print("[DRY-RUN]", f"Model        : {_get_required(cfg, ['model', 'path'])}")
        _print("[DRY-RUN]", f"Algorithm    : {_get_required(cfg, ['algorithm', 'type'])}")
        _print("[DRY-RUN]", f"Think mode   : {_get_required(cfg, ['model', 'think_mode'])}")
        _print("[DRY-RUN]", "----------------------------------------------------------------")
        _print("[DRY-RUN]", f"Ray command  : {ray_steps[0]}")
        if mode == "multi-node":
            _print("[DRY-RUN]", f"Ray workers  : ray start --address={_get_required(cfg, ['cluster', 'ray', 'chief_ip'])}:{_get_required(cfg, ['cluster', 'ray', 'port'])}")
        _print("[DRY-RUN]", "----------------------------------------------------------------")
        _print("[DRY-RUN]", f"Training cmd : {' '.join(train_cmd)}")
        _print("[DRY-RUN]", "----------------------------------------------------------------")
        _print("[DRY-RUN]", "Env vars     :")
        for key, value in env_vars.items():
            _print("[DRY-RUN]", f"  {key}={value}")
        _print("[DRY-RUN]", "================================================================")
        _write_launch_log(log_path, cfg, command_str, ray_steps, 0)
        sys.exit(0)

    port = _get_required(cfg, ["cluster", "ray", "port"])
    chief_ip = _get_required(cfg, ["cluster", "ray", "chief_ip"])
    worker_ips = _get_required(cfg, ["cluster", "ray", "worker_ips"])

    def _ray_stop() -> None:
        _run_prefixed(["ray", "stop"], "[RAY]")

    if mode == "single-node":
        _print("[RAY]", f"Starting Ray head: ray start --head --port={port}")
        rc = _run_prefixed(["ray", "start", "--head", f"--port={port}"], "[RAY]")
        if rc != 0:
            _die("ray start --head failed")
        atexit.register(_ray_stop)
    else:
        worker_cmd = f"ray start --address={chief_ip}:{port}"
        _print("[RAY]", "Start workers by running on each worker node:")
        _print("[RAY]", worker_cmd)
        input("[RAY] Press Enter once workers are ready... ")
        _print("[RAY]", f"Starting Ray head: ray start --head --port={port}")
        rc = _run_prefixed(["ray", "start", "--head", f"--port={port}", f"--node-ip-address={chief_ip}"], "[RAY]")
        if rc != 0:
            _die("ray start --head failed")
        atexit.register(_ray_stop)

    env = os.environ.copy()
    env.update(env_vars)

    _print("[RLVER]", "Launching training...")
    result = subprocess.run(train_cmd, env=env, cwd=str(repo_root))
    exit_code = result.returncode
    _print("[RLVER]", f"Training finished with exit code {exit_code}")

    _write_launch_log(log_path, cfg, command_str, ray_steps, exit_code)
    sys.exit(exit_code)


if __name__ == "__main__":
    main()
