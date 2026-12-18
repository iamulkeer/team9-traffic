import numpy as np
from gymnasium import spaces
from stable_baselines3.common.vec_env import VecEnv


class SharedPolicyVecEnv(VecEnv):
    """Makes the 12 traffic lights look like 12 small environments that share ONE brain.

    The learning library thinks it is training on 12 environments at once. In reality they are the
    12 lights of the same grid, each with its own observation (3 numbers) and its own reward.
    """

    def __init__(self, grid_env):
        self.grid = grid_env
        super().__init__(
            grid_env.n_agents, spaces.Box(0.0, 1.0, (3,), np.float32), spaces.Discrete(2)
        )

    def reset(self):
        obs, _ = self.grid.reset()
        return obs

    def step_async(self, actions):
        self._actions = actions

    def step_wait(self):
        obs, rewards, _, truncated, info = self.grid.step(self._actions)
        dones = np.full(self.num_envs, truncated, dtype=bool)
        infos = [{} for _ in range(self.num_envs)]
        if truncated:  # the hour is over: tell the library, then start a new hour
            for i in range(self.num_envs):
                infos[i]["terminal_observation"] = obs[i]
                infos[i]["TimeLimit.truncated"] = True
            infos[0]["episode_metrics"] = info["episode_metrics"]
            obs, _ = self.grid.reset()
        return obs, rewards, dones, infos

    def close(self):
        self.grid.close()

    # the library may call these; we have nothing to do for them
    def get_attr(self, attr_name, indices=None):
        return [None] * len(self._get_indices(indices))

    def set_attr(self, attr_name, value, indices=None):
        pass

    def env_method(self, method_name, *args, indices=None, **kwargs):
        return [None] * len(self._get_indices(indices))

    def env_is_wrapped(self, wrapper_class, indices=None):
        return [False] * len(self._get_indices(indices))
