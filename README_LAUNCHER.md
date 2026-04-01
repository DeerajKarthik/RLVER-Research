# RLVER Launcher

## Quickstart
1. Install dependencies: `pip install -r code/requirements.txt`.
2. Edit `rlver_config.yaml` with your model, cluster, and hardware values.
3. (Optional) Run a dry-run: `python launch.py --dry-run`.
4. Launch training: `python launch.py`.

## Running the launcher (detailed)
1. From the repo root, activate your Python environment.
2. Install dependencies: `pip install -r code/requirements.txt`.
3. Update `rlver_config.yaml`: set `model.path` (local path or HF ID like `org/model`), `data.train_profile` (e.g. `data/train_profile.jsonl`), and `hardware.*` so `tensor_parallel_size * data_parallel_size <= gpus_per_node`.
4. Choose cluster mode by setting `cluster.type` and filling in `cluster.ray.*` or `cluster.slurm.*`.
5. Run `python launch.py --dry-run --config rlver_config.yaml` and confirm the printed plan.
6. Run training: Ray uses `python launch.py`, SLURM uses `python slurm_gen.py --config rlver_config.yaml` then `sbatch run_<run_name>.sbatch`.

## Config reference
| Field | Type | Default | Description |
| --- | --- | --- | --- |
| run.name | string | rlver_run_001 | Experiment name used for output and logs. |
| run.mode | string | train | train or eval. |
| cluster.type | string | ray | ray or slurm. |
| cluster.ray.chief_ip | string | 127.0.0.1 | Ray head node IP. |
| cluster.ray.port | integer | 6379 | Ray head port. |
| cluster.ray.worker_ips | list | [] | Worker IPs for multi-node. |
| cluster.slurm.partition | string | gpu | SLURM partition name. |
| cluster.slurm.nodes | integer | 2 | Number of SLURM nodes. |
| cluster.slurm.gpus_per_node | integer | 8 | GPUs per node for SLURM allocation. |
| cluster.slurm.cpus_per_task | integer | 8 | CPUs per SLURM task. |
| cluster.slurm.mem | string | 256G | Memory per node. |
| cluster.slurm.time | string | 48:00:00 | Wall time limit. |
| cluster.slurm.account | string | "" | SLURM account or project. |
| cluster.slurm.extra_flags | list | [] | Extra SBATCH flags (raw). |
| hardware.gpus_per_node | integer | 8 | Total GPUs available per node. |
| hardware.tensor_parallel_size | integer | 4 | Tensor parallel size for rollout. |
| hardware.data_parallel_size | integer | 2 | Data parallel size per node. |
| model.path | string | /path/to/base/model | HF model ID or local path. |
| model.think_mode | boolean | false | Enable think-then-say scaffold. |
| algorithm.type | string | ppo | ppo or grpo. |
| algorithm.grpo_rollout_n | integer | 4 | Rollouts per prompt when using GRPO. |
| data.train_profile | string | data/test_profile.jsonl | Training profile file path. |
| data.output_dir | string | outputs/ | Base output directory. |
| training.total_epochs | integer | 3 | Total training epochs. |
| training.save_steps | integer | 100 | Checkpoint frequency in steps. |
| training.log_steps | integer | 10 | Validation/log frequency in steps. |

## Cluster modes
### Ray (single-node)
- Set `cluster.type: ray`, keep `chief_ip: 127.0.0.1`, and leave `worker_ips` empty.
- Run: `python launch.py --config rlver_config.yaml`.

### Ray (multi-node)
- Set `cluster.type: ray`, set `chief_ip` to the head node IP, and list worker IPs in `worker_ips`.
- On each worker node, run: `ray start --address=<chief_ip>:<port>`.
- On the head node, run: `python launch.py --config rlver_config.yaml` and press Enter when prompted.

### SLURM
- Set `cluster.type: slurm` and fill in `cluster.slurm.*` values.
- Generate sbatch: `python slurm_gen.py --config rlver_config.yaml`.
- Submit: `sbatch run_<run_name>.sbatch`.
- Check status: `squeue -u $USER`.

## Handoff checklist
1. Clone the repo.
2. Install dependencies from `code/requirements.txt`.
3. Fill in `rlver_config.yaml`: set `model.path`, `data.train_profile`, `cluster.type`, cluster fields, and `hardware.*`.
4. Run `python launch.py --dry-run` and verify the printed plan.
5. If SLURM: run `python slurm_gen.py --config rlver_config.yaml`, inspect the sbatch file, and submit it.
6. If Ray: start workers if multi-node, then run `python launch.py`.
7. Monitor outputs under `outputs/<run_name>/`.

## Troubleshooting
- Ray port already in use: Another Ray cluster is running. Fix by changing `cluster.ray.port` or stopping Ray with `ray stop`.
- model.path not found: The local path does not exist. Fix by updating `model.path` or using a valid HF ID (format: org/model).
- SLURM partition name wrong: The partition does not exist. Fix by setting `cluster.slurm.partition` to a valid partition.
- Worker nodes not connecting to Ray head: Worker address is wrong or blocked by firewall. Fix by checking `chief_ip`, `port`, and network rules.
- tensor_parallel_size * data_parallel_size > gpus_per_node: You are oversubscribing GPUs. Fix by lowering TP/DP or raising `hardware.gpus_per_node`.
- Training crashes immediately after Ray starts: Environment or deps are missing. Fix by verifying the Python env and installing `code/requirements.txt`.
