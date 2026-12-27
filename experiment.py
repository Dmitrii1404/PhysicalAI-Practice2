"""Встроенные config.py + train.py для Colab (без внешнего репозитория)."""

import json
import os
import time
from datetime import datetime
from types import SimpleNamespace

import jax
import torch
from mujoco_playground import registry, wrapper_torch
from mujoco_playground.config import manipulation_params
from rsl_rl.runners import OnPolicyRunner

jax.config.update("jax_default_matmul_precision", "highest")

# --- Параметры запуска (аналог аргументов CLI из train.py) ---
import sys, numpy as np
from pathlib import Path
name = sys.argv[1]
cpu = "--cpu" in sys.argv
test = "--test" in sys.argv
if cpu:
    torch.set_num_threads(4)
    torch.set_num_interop_threads(1)
variants = {"baseline":{}, "scale_2048": {"num_envs":2048},
            "box_target_strong":{"box_target":40.0},
            "qpos_strong":{"robot_target_qpos":30.0},
            "no_approach":{"gripper_box":0.0}}
if cpu:
    variants["scale_32"] = {"num_envs":32}
changes=variants[name]
NUM_ENVS = changes.get("num_envs",64 if cpu else 4096)
MAX_ITERS = 6 if test else 1001
SAVE_INTERVAL = 50
SEED = 1
EXP_NAME = name  # str или None → имя с датой
RESUME = None  # путь к чекпоинту или None
DEVICE = "cpu" if cpu else "cuda:0"

# --- config.py ---
ENV_NAME = "PandaPickCube"

ACTOR_HIDDEN_DIMS = [512, 256, 128]
CRITIC_HIDDEN_DIMS = [512, 256, 128]
ACTIVATION = "elu"
INIT_NOISE_STD = 1.0


def build_runner_cfg(obs_size) -> dict:
    cfg = manipulation_params.rsl_rl_config(ENV_NAME).to_dict()
    _policy = cfg.pop("policy", {})
    cfg["actor"] = {
        "class_name": "rsl_rl.models.mlp_model.MLPModel",
        "hidden_dims": ACTOR_HIDDEN_DIMS,
        "activation": ACTIVATION,
        "distribution_cfg": {
            "class_name": "rsl_rl.modules.distribution.GaussianDistribution",
            "init_std": INIT_NOISE_STD,
        },
    }
    cfg["critic"] = {
        "class_name": "rsl_rl.models.mlp_model.MLPModel",
        "hidden_dims": CRITIC_HIDDEN_DIMS,
        "activation": ACTIVATION,
    }
    if isinstance(obs_size, dict):
        cfg["obs_groups"] = {"actor": ["state"], "critic": ["privileged_state"]}
    else:
        cfg["obs_groups"] = {"actor": ["state"], "critic": ["state"]}
    return cfg


def resolve_log_dir(exp_name, resume) -> str:
    if exp_name:
        name = exp_name
    elif resume:
        name = os.path.basename(os.path.dirname(os.path.abspath(resume)))
    else:
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        name = f"{ENV_NAME}_{timestamp}"
    log_dir = os.path.join("logs", name)
    os.makedirs(log_dir, exist_ok=True)
    return log_dir


args = SimpleNamespace(
    exp_name=EXP_NAME,
    num_envs=NUM_ENVS,
    max_iters=MAX_ITERS,
    device=DEVICE,
    resume=RESUME,
    save_interval=SAVE_INTERVAL,
    seed=SEED,
)

device = args.device
device_rank = int(device.split(":")[-1]) if "cuda" in device else None

log_dir = resolve_log_dir(args.exp_name, args.resume)

print(f"Среда:            {ENV_NAME}")
print(f"Устройство:       {device}")
print(f"Параллельных сред: {args.num_envs}")
print(f"Итерации:         {args.max_iters}")
print(f"Лог/чекпоинты:    {log_dir}")
print()

env_cfg = registry.get_default_config(ENV_NAME)
torch.manual_seed(SEED)
if cpu:
    env_cfg.impl="jax"
else:
    assert torch.cuda.is_available() and jax.default_backend()=="gpu"
out=Path(log_dir)
for key,value in changes.items():
    if key!="num_envs":
        env_cfg.reward_config.scales[key]=value
settings=dict(num_envs=NUM_ENVS, seed=SEED, max_iters=MAX_ITERS, save_interval=SAVE_INTERVAL,
              scales=env_cfg.reward_config.scales.to_dict(), gpu="CPU" if cpu else torch.cuda.get_device_name())
(out/'settings.json').write_text(json.dumps(settings,indent=2))
raw_env = registry.load(ENV_NAME, config=env_cfg)

if cpu:
    from panda_cpu import PandaCPU, evaluate
    brax_env = PandaCPU(raw_env, NUM_ENVS, SEED, env_cfg.episode_length)
else:
    brax_env = wrapper_torch.RSLRLBraxWrapper(
        raw_env,
        num_actors=args.num_envs,
        seed=args.seed,
        episode_length=env_cfg.episode_length,
        action_repeat=1,
        device_rank=device_rank,
    )
brax_env.cfg = {}
brax_env.device=torch.device(device)

cfg_dict = build_runner_cfg(raw_env.observation_size)
cfg_dict["algorithm"].setdefault("rnd_cfg",None)
cfg_dict["seed"] = args.seed
cfg_dict["max_iterations"] = args.max_iters
cfg_dict["save_interval"] = args.save_interval

config_path = os.path.join(log_dir, "config.json")
with open(config_path, "w") as f:
    json.dump(cfg_dict, f, indent=2, default=str)
print(f"Конфиг сохранён: {config_path}")

runner = OnPolicyRunner(brax_env, cfg_dict, log_dir, device=device)

if args.resume:
    print(f"Загрузка чекпоинта: {args.resume}")
    runner.load(args.resume)

print("=" * 60)
print("  Начинаю обучение...")
print("=" * 60)
print()

finished = out / f"model_{MAX_ITERS-1}.pt"
if cpu and finished.exists() and (out/"seconds.txt").exists():
    runner.load(str(finished))
    elapsed = float((out/"seconds.txt").read_text())
else:
    t_start = time.time()
    runner.learn(
        num_learning_iterations=args.max_iters,
        init_at_random_ep_len=False,
    )
    elapsed = time.time() - t_start

    print()
    print("=" * 60)
    print(f"  Обучение завершено за {elapsed:.0f} с ({elapsed / 60:.1f} мин)")
    print(f"  Логи и чекпоинты: {log_dir}")
    print("=" * 60)
    (out/"seconds.txt").write_text(str(elapsed))
    runner.logger.writer.flush()
    runner.logger.writer.close()
(out/"seconds.txt").write_text(str(elapsed))
from tensorboard.backend.event_processing.event_accumulator import EventAccumulator
import matplotlib.pyplot as plt
events=EventAccumulator(log_dir,size_guidance={"scalars":0}).Reload()
curve=events.Scalars("Train/mean_reward")
assert curve[-1].step==MAX_ITERS-1
np.savetxt(out/"reward.csv",[(p.step,p.value) for p in curve],delimiter=",",header="iteration,mean_reward",comments="")
plt.plot([p.step for p in curve],[p.value for p in curve],lw=1)
plt.title(name)
plt.xlabel("Итерация PPO")
plt.ylabel("Средняя награда за эпизод")
plt.grid(alpha=.2)
plt.tight_layout()
plt.savefig(out/"reward.png",dpi=150)
plt.close()
GRASP_Z_THRESHOLD = 0.2

# Порог по евклидову расстоянию между кубом и целью: если в конце эпизода
# расстояние меньше порога, эпизод засчитывается как успешный (success rate).
SUCCESS_THRESHOLD = 0.05


def _maybe_add_obs_noise(obs_torch: torch.Tensor, obs_noise: float) -> torch.Tensor:
    if obs_noise > 0.0:
        obs_torch = obs_torch + torch.randn_like(obs_torch) * obs_noise
    return obs_torch


def _cube_z(state) -> float:
    return float(state.data.qpos[..., 11])


def _box_pos(state) -> np.ndarray:
    # Куб — freejoint после 9 DOF руки (7 arm + 2 gripper);
    # qpos[9:12] — это его x, y, z.
    qpos = state.data.qpos
    return np.array([
        float(qpos[..., 9]),
        float(qpos[..., 10]),
        float(qpos[..., 11]),
    ])


def _target_pos(state) -> np.ndarray:
    return np.array(state.info["target_pos"]).flatten()


def _pos_err(state) -> float:
    return float(np.linalg.norm(_target_pos(state) - _box_pos(state)))


def _override_cube_pos(state, cube_x, cube_y):
    """Переопределяет начальную позицию куба в состоянии среды.

    Куб — freejoint после 9 DOF руки (7 arm + 2 gripper).
    qpos индексы: 9 = x, 10 = y.
    """
    qpos = state.data.qpos
    if cube_x is not None:
        qpos = qpos.at[..., 9].set(cube_x)
    if cube_y is not None:
        qpos = qpos.at[..., 10].set(cube_y)
    data = state.data.replace(qpos=qpos)
    return state.replace(data=data)


def rollout_single_episode(env, policy, rng, episode_length, is_dict_obs,
                           jit_reset, jit_step,
                           cube_x=None, cube_y=None, obs_noise=0.0):
    """Прогоняет один эпизод и возвращает
    (trajectory, total_reward, grasped, success, final_pos_err)."""
    state = jit_reset(rng)
    if cube_x is not None or cube_y is not None:
        state = _override_cube_pos(state, cube_x, cube_y)

    trajectory = [state]
    total_reward = 0.0
    max_cube_z = _cube_z(state)
    final_pos_err = _pos_err(state)

    for _ in range(episode_length):
        obs = state.obs["state"] if is_dict_obs else state.obs
        obs_torch = wrapper_torch._jax_to_torch(obs)
        obs_torch = _maybe_add_obs_noise(obs_torch, obs_noise)

        with torch.no_grad():
            actions = policy({"state": obs_torch})
            actions = torch.clip(actions, -1.0, 1.0)

        state = jit_step(state, wrapper_torch._torch_to_jax(actions.flatten()))

        total_reward += float(state.reward)
        max_cube_z = max(max_cube_z, _cube_z(state))
        final_pos_err = _pos_err(state)

        if state.done:
            break

    grasped = max_cube_z > GRASP_Z_THRESHOLD
    success = final_pos_err < SUCCESS_THRESHOLD
    return trajectory, total_reward, grasped, success, final_pos_err



policy=runner.get_inference_policy(device=device)
if cpu:
    print("Inference: 10 episodes")
    episodes=evaluate(raw_env,policy,SEED,env_cfg.episode_length)
    (out/"episodes.json").write_text(json.dumps(episodes,indent=2))
else:
    reset,step=jax.jit(raw_env.reset),jax.jit(raw_env.step)
    episodes=[]
    for ep in range(10):
        print(f"Inference {ep+1}/10",flush=True)
        _,reward,grasp,success,error=rollout_single_episode(raw_env,policy,jax.random.PRNGKey(SEED+ep),
            env_cfg.episode_length,isinstance(raw_env.observation_size,dict),reset,step)
        episodes.append(dict(seed=SEED+ep,reward=reward,grasp=bool(grasp),success=bool(success),error_m=error))
        (out/"episodes.json").write_text(json.dumps(episodes,indent=2))
result=dict(name=name,**settings,mean_reward=curve[-1].value,seconds=elapsed,
            grasps=sum(x["grasp"] for x in episodes),SR=sum(x["success"] for x in episodes)/10,
            mean_error_m=float(np.mean([x["error_m"] for x in episodes])))
(out/"result.json").write_text(json.dumps(result,indent=2,allow_nan=False))
print(result)
