"""Native MuJoCo physics for the CPU, using Playground reset, reward and observations."""
from types import SimpleNamespace
import jax
import jax.numpy as jnp
import mujoco
import numpy as np
import torch
from tensordict import TensorDict


class PandaCPU:
    def __init__(self, env, count, seed, length, evaluation=False):
        self.env = env
        self.num_envs = count
        self.num_actions = env.action_size
        self.max_episode_length = length
        self.model = env.mj_model
        self.data = [mujoco.MjData(self.model) for _ in range(count)]
        self.eval = evaluation
        keys = (jax.vmap(jax.random.PRNGKey)(jnp.arange(seed, seed+count)) if evaluation
                else jax.random.split(jax.random.split(jax.random.PRNGKey(seed))[0], count))

        def initial(key):
            state = env.reset(key)
            d = state.data
            return d.qpos, d.ctrl, d.mocap_pos, d.mocap_quat, state.obs, state.info['target_pos']

        self.start = [np.asarray(v) for v in jax.jit(jax.vmap(initial))(keys)]
        self.targets = self.start[-1]
        scales = env._config.reward_config.scales

        def measure(data, target, reached):
            info = dict(target_pos=target, reached_box=reached)
            d = SimpleNamespace(**data)
            d.xmat = d.xmat.reshape(-1, 3, 3)
            d.site_xmat = d.site_xmat.reshape(-1, 3, 3)
            terms = env._get_reward(d, info)
            reward = jnp.clip(sum(v*scales[k] for k,v in terms.items()), -1e4, 1e4)
            box = d.xpos[env._obj_body]
            done = (jnp.any(jnp.abs(box)>1) | (box[2]<0) |
                    jnp.isnan(d.qpos).any() | jnp.isnan(d.qvel).any())
            return env._get_obs(d, info), reward, info['reached_box'], done

        self.measure = jax.jit(jax.vmap(measure))
        self.fields = {key: [getattr(d,key) for d in self.data] for key in
                       ('qpos','qvel','ctrl','xpos','xmat','site_xpos','site_xmat','sensordata','mocap_quat')}
        self.steps = np.zeros(count, dtype=int)
        self.reached = np.zeros(count, dtype=np.float32)

    def reset_one(self, i):
        d = self.data[i]
        mujoco.mj_resetData(self.model,d)
        d.qpos[:], d.ctrl[:], d.mocap_pos[:], d.mocap_quat[:] = [v[i] for v in self.start[:4]]
        self.steps[i] = 0

    def obs(self, x):
        return TensorDict({'state':torch.tensor(x,dtype=torch.float32)}, batch_size=[self.num_envs])

    def get_observations(self):
        for i in range(self.num_envs):
            self.reset_one(i)
        self.reached.fill(0)
        return self.obs(self.start[4])

    def step(self, actions):
        delta = np.clip(actions.detach().numpy(),-1,1)*self.env._action_scale
        controls = np.clip(np.asarray(self.fields['ctrl'])+delta, self.env._lowers,self.env._uppers)
        for d, ctrl in zip(self.data,controls):
            d.ctrl[:] = ctrl
            mujoco.mj_step(self.model,d,nstep=self.env.n_substeps)
        self.steps += 1
        data = {k:np.asarray(v,dtype=np.float32) for k,v in self.fields.items()}
        obs, rewards, reached, done = self.measure(data,self.targets,self.reached)
        self.reached = np.array(reached)
        obs = np.array(obs)
        timeout = (self.steps>=self.max_episode_length) & ~np.asarray(done)
        finished = timeout | np.asarray(done)
        if not self.eval:
            for i in np.flatnonzero(finished):
                self.reset_one(i)
                obs[i] = self.start[4][i]
        return (self.obs(obs), torch.tensor(np.asarray(rewards)), torch.from_numpy(finished).float(),
                {'time_outs':torch.from_numpy(timeout).float()})


def evaluate(env, policy, seed, length):
    sims = PandaCPU(env,10,seed,length,True)
    obs = sims.get_observations()
    active = np.ones(10,dtype=bool)
    highest = np.zeros(10)
    returns = np.zeros(10)
    error = np.zeros(10)
    for _ in range(length):
        with torch.no_grad():
            actions = policy(obs)
        obs, reward, done, _ = sims.step(actions)
        cube = np.asarray(sims.fields['qpos'])[:,9:12]
        highest[active] = np.maximum(highest[active],cube[active,2])
        returns[active] += reward.numpy()[active]
        error[active] = np.linalg.norm(sims.targets[active]-cube[active],axis=1)
        active &= ~done.numpy().astype(bool)
        if not active.any():
            break
    return [dict(seed=seed+i, reward=float(returns[i]), grasp=bool(highest[i]>.2),
                 success=bool(error[i]<.05),error_m=float(error[i])) for i in range(10)]
