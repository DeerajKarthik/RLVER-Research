#!/usr/bin/env python3
"""Generate a SLURM sbatch file for RLVER training."""
from __future__ import annotations

import argparse
import datetime as dt
import sys
from pathlib import Path
from typing import Any, Dict, List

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


def _bool_str(value: bool) -> str:
    return "True" if value else "False"


def _load_config(config_path: Path) -> Dict[str, Any]:
    if not config_path.exists():
        _die(f"Config file not found: {config_path}")
    with config_path.open("r", encoding="utf-8") as f:
        data = yaml.safe_load(f)
    if not isinstance(data, dict):
        _die("Config file is empty or invalid YAML")
    return data


def _build_training_flags(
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

    return flags


def generate(cfg: Dict[str, Any]) -> Path:
    run_name = _get_required(cfg, ["run", "name"])
    output_root = Path(_get_required(cfg, ["data", "output_dir"])).expanduser()
    output_dir = (output_root / run_name).resolve()

    slurm_cfg = _get_required(cfg, ["cluster", "slurm"])
    nodes = _get_required(cfg, ["cluster", "slurm", "nodes"])
    gpus_per_node = _get_required(cfg, ["cluster", "slurm", "gpus_per_node"])
    cpus_per_task = _get_required(cfg, ["cluster", "slurm", "cpus_per_task"])
    mem = _get_required(cfg, ["cluster", "slurm", "mem"])
    time_limit = _get_required(cfg, ["cluster", "slurm", "time"])
    partition = _get_required(cfg, ["cluster", "slurm", "partition"])
    account = _get_required(cfg, ["cluster", "slurm", "account"])
    extra_flags = _get_required(cfg, ["cluster", "slurm", "extra_flags"])
    port = _get_required(cfg, ["cluster", "ray", "port"])

    if not _is_positive_int(nodes):
        _die("cluster.slurm.nodes must be a positive integer")
    if not _is_positive_int(gpus_per_node):
        _die("cluster.slurm.gpus_per_node must be a positive integer")
    if not _is_positive_int(cpus_per_task):
        _die("cluster.slurm.cpus_per_task must be a positive integer")
    if not isinstance(extra_flags, list):
        _die("cluster.slurm.extra_flags must be a list")

    flags = _build_training_flags(cfg, run_name, output_dir, nodes)

    sbatch_lines: List[str] = []
    sbatch_lines.append("# Generated by RLVER launcher -- slurm_gen.py")
    sbatch_lines.append(f"# Config: {DEFAULT_CONFIG}")
    sbatch_lines.append(f"# Generated at: {dt.datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
    sbatch_lines.append(f"# To submit: sbatch run_{run_name}.sbatch")
    sbatch_lines.append("")
    sbatch_lines.append(f"#SBATCH --partition={partition}")
    sbatch_lines.append(f"#SBATCH --nodes={nodes}")
    sbatch_lines.append(f"#SBATCH --gpus-per-node={gpus_per_node}")
    sbatch_lines.append(f"#SBATCH --cpus-per-task={cpus_per_task}")
    sbatch_lines.append(f"#SBATCH --mem={mem}")
    sbatch_lines.append(f"#SBATCH --time={time_limit}")
    sbatch_lines.append(f"#SBATCH --job-name={run_name}")
    sbatch_lines.append(f"#SBATCH --output={output_dir}/slurm_%j.out")
    if isinstance(account, str) and account.strip():
        sbatch_lines.append(f"#SBATCH --account={account}")
    for flag in extra_flags:
        sbatch_lines.append(f"#SBATCH {flag}")

    sbatch_lines.append("")
    sbatch_lines.append("# TODO: Load required modules for your cluster")
    sbatch_lines.append("# module load cuda/12.1")
    sbatch_lines.append("# module load python/3.10")
    sbatch_lines.append("")
    sbatch_lines.append("# TODO: Activate your conda/venv environment")
    sbatch_lines.append("# source activate rlver")
    sbatch_lines.append("# or: source /path/to/venv/bin/activate")
    sbatch_lines.append("")
    sbatch_lines.append("set -e")
    sbatch_lines.append("set -u")
    sbatch_lines.append("cd \"$(dirname \"$0\")\"")
    sbatch_lines.append("")
    sbatch_lines.append("trap 'ray stop; echo \"[SLURM] Ray stopped on $(hostname)\"' EXIT")
    sbatch_lines.append("")
    sbatch_lines.append("nodes=$(scontrol show hostnames \"$SLURM_JOB_NODELIST\")")
    sbatch_lines.append("nodes_array=($nodes)")
    sbatch_lines.append("head_node=${nodes_array[0]}")
    sbatch_lines.append("head_node_ip=$(srun --nodes=1 --ntasks=1 -w \"$head_node\" hostname --ip-address)")
    sbatch_lines.append(f"PORT={port}")
    sbatch_lines.append("")

    sbatch_lines.append("export IF_THINK=\"{}\"".format(_bool_str(_get_required(cfg, ["model", "think_mode"]))))
    sbatch_lines.append("export RAY_record_ref_creation_sites=1")
    sbatch_lines.append("export HYDRA_FULL_ERROR=1")
    sbatch_lines.append("export PYTHONUNBUFFERED=1")
    sbatch_lines.append("export PYTHONPATH=\"$PWD/code:${PYTHONPATH:-}\"")
    sbatch_lines.append("")

    sbatch_lines.append("echo \"[SLURM] Starting Ray head on ${head_node} (${head_node_ip})\"")
    sbatch_lines.append("srun --nodes=1 --ntasks=1 -w \"$head_node\" ray start --head --port=\"$PORT\" --node-ip-address=\"$head_node_ip\" --block &")
    sbatch_lines.append("sleep 5")
    sbatch_lines.append("")
    sbatch_lines.append("for node in \"${nodes_array[@]:1}\"; do")
    sbatch_lines.append("  echo \"[SLURM] Starting Ray worker on ${node}\"")
    sbatch_lines.append("  srun --nodes=1 --ntasks=1 -w \"$node\" ray start --address=\"$head_node_ip:$PORT\" --block &")
    sbatch_lines.append("done")
    sbatch_lines.append("sleep 5")
    sbatch_lines.append("")

    sbatch_lines.append(f"python -m {TRAIN_MODULE} \\")
    for idx, flag in enumerate(flags):
        suffix = " \\" if idx < len(flags) - 1 else ""
        sbatch_lines.append(f"  {flag}{suffix}")

    sbatch_path = Path(__file__).resolve().parent / f"run_{run_name}.sbatch"
    sbatch_path.write_text("\n".join(sbatch_lines) + "\n", encoding="utf-8")
    return sbatch_path


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate RLVER sbatch file")
    parser.add_argument("--config", default=DEFAULT_CONFIG, help="Path to config YAML")
    args = parser.parse_args()

    cfg = _load_config(Path(args.config).expanduser())
    sbatch_path = generate(cfg)
    _print("[SLURM]", f"Generated: {sbatch_path.name}")
    _print("[SLURM]", f"To submit: sbatch {sbatch_path.name}")


if __name__ == "__main__":
    main()
