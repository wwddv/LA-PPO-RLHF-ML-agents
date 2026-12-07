# ## ML-Agent Learning (SAC)
# Contains an implementation of SAC as described in https://arxiv.org/abs/1801.01290
# and implemented in https://github.com/hill-a/stable-baselines

from typing import cast

import numpy as np

from mlagents_envs.logging_util import get_logger
from mlagents_envs.base_env import BehaviorSpec
from mlagents.trainers.buffer import BufferKey
from mlagents.trainers.optimizer.torch_optimizer import TorchOptimizer
from mlagents.trainers.trainer.off_policy_trainer import OffPolicyTrainer
from mlagents.trainers.policy.torch_policy import TorchPolicy
from mlagents.trainers.policy.torch_policy_reward_model import TorchPolicy_R
from mlagents.trainers.policy.policy import Policy
from mlagents.trainers.sac.optimizer_torch import TorchSACOptimizer, SACSettings
from mlagents.trainers.trajectory import Trajectory, ObsUtil
from mlagents.trainers.behavior_id_utils import BehaviorIdentifiers
from mlagents.trainers.settings import TrainerSettings

from mlagents.trainers.torch_entities.networks import SimpleActor

logger = get_logger(__name__)

BUFFER_TRUNCATE_PERCENT = 0.8

TRAINER_NAME = "sac"


class SACTrainer(OffPolicyTrainer):
    """
    The SACTrainer is an implementation of the SAC algorithm, with support
    for discrete actions and recurrent networks.
    """
    '''
    这是 SACTrainer 的初始化方法。它接收了一系列参数，包括智能体名称、奖励缓冲区容量、训练器设置、是否训练、是否加载、种子以及工件路径。
    此外，它还调用了其父类 OffPolicyTrainer 的初始化方法
    '''
    def __init__(
        self,
        behavior_name: str,
        reward_buff_cap: int,
        trainer_settings: TrainerSettings,
        training: bool,
        load: bool,
        seed: int,
        artifact_path: str,
    ):
        """
        Responsible for collecting experiences and training SAC model.
        :param behavior_name: The name of the behavior associated with trainer config
        :param reward_buff_cap: Max reward history to track in the reward buffer
        :param trainer_settings: The parameters for the trainer.
        :param training: Whether the trainer is set for training.
        :param load: Whether the model should be loaded.
        :param seed: The seed the model will be initialized with
        :param artifact_path: The directory within which to store artifacts from this trainer.
        """

        super().__init__(
            behavior_name,
            reward_buff_cap,
            trainer_settings,
            training,
            load,
            seed,
            artifact_path,
        )
        '''
        这是 SACTrainer 的进一步初始化。它定义了一些属性，包括种子、策略（policy）和优化器（optimizer）。
        此外，它还定义了一些超参数，包括每个训练步骤（steps_per_update）和每个奖励信号更新步骤（reward_signal_steps_per_update）等。
        '''
        self.seed = seed
        self.policy: TorchPolicy = None  # type: ignore
        self.optimizer: TorchSACOptimizer = None  # type: ignore
        self.hyperparameters: SACSettings = cast(
            SACSettings, trainer_settings.hyperparameters
        )
        self._step = 0

        # Don't divide by zero
        self.update_steps = 1
        self.reward_signal_update_steps = 1

        self.steps_per_update = self.hyperparameters.steps_per_update
        self.reward_signal_steps_per_update = (
            self.hyperparameters.reward_signal_steps_per_update
        )

        self.checkpoint_replay_buffer = self.hyperparameters.save_replay_buffer
    '''
    这是 SACTrainer 的一个内部方法，用于处理一个轨迹。它接收一个 Trajectory 类型的对象，并不返回任何值。
    '''
    def _process_trajectory(self, trajectory: Trajectory) -> None:
        """
        Takes a trajectory and processes it, putting it into the replay buffer.
        处理一个轨迹并将其放入回放缓冲区。
        """
        super()._process_trajectory(trajectory)
        last_step = trajectory.steps[-1] # 获取轨迹的最后一步
        agent_id = trajectory.agent_id  # 所有智能体应该有相同的ID

        agent_buffer_trajectory = trajectory.to_agentbuffer() # 将轨迹转换为智能体缓冲区形式
        # 如果使用了组奖励，则发出警告。
        self._warn_if_group_reward(agent_buffer_trajectory)

        # 更新归一化参数
        if self.is_training:
            self.policy.actor.update_normalization(agent_buffer_trajectory)
            self.optimizer.critic.update_normalization(agent_buffer_trajectory)

        # 评估所有奖励函数以进行报告
        self.collected_rewards["environment"][agent_id] += np.sum(
            agent_buffer_trajectory[BufferKey.ENVIRONMENT_REWARDS]
        )
        for name, reward_signal in self.optimizer.reward_signals.items():
            evaluate_result = (
                reward_signal.evaluate(agent_buffer_trajectory) * reward_signal.strength
            )

            # 报告奖励信号
            self.collected_rewards[name][agent_id] += np.sum(evaluate_result)

        # 获取所有值的估计以进行报告
        (
            value_estimates,
            _,
            value_memories,
        ) = self.optimizer.get_trajectory_value_estimates(
            agent_buffer_trajectory, trajectory.next_obs, trajectory.done_reached
        )
        if value_memories is not None:
            agent_buffer_trajectory[BufferKey.CRITIC_MEMORY].set(value_memories)

        for name, v in value_estimates.items():
            # 将值的平均值添加到统计报告器中
            self._stats_reporter.add_stat(
                f"Policy/{self.optimizer.reward_signals[name].name.capitalize()} Value",
                np.mean(v),
            )

        # 如果达到了最大步数，使用最后一步而不是引导步骤进行引导。将最后一个元素设置为重复观测值并删除结束状态。
        if last_step.interrupted:
            last_step_obs = last_step.obs
            for i, obs in enumerate(last_step_obs):
                agent_buffer_trajectory[ObsUtil.get_name_at_next(i)][-1] = obs
            agent_buffer_trajectory[BufferKey.DONE][-1] = False

        self._append_to_update_buffer(agent_buffer_trajectory) # 将处理后的轨迹添加到更新缓冲区

        if trajectory.done_reached:
            self._update_end_episode_stats(agent_id, self.optimizer) # 更新结束状态的统计数据

    def create_optimizer(self) -> TorchOptimizer:
        # 返回 TorchSACOptimizer 类的实例，该类负责 SAC 算法的优化器
        return TorchSACOptimizer(
            cast(TorchPolicy, self.policy), self.trainer_settings
        )
    def create_policy(
        self, parsed_behavior_id: BehaviorIdentifiers, behavior_spec: BehaviorSpec
    ) -> TorchPolicy:
        """
        创建一个使用 PyTorch 的 SAC 策略。
        :param parsed_behavior_id: 经过解析的行为 ID
        :param behavior_spec: 策略构建的规范
        :return policy: TorchPolicy 类的实例
        """
        # 定义用于策略构建的 SimpleActor 类型的变量
        actor_cls = SimpleActor
        # 定义 actor_kwargs 参数
        actor_kwargs = {"conditional_sigma": True, "tanh_squash": True}
        # 创建 TorchPolicy 类的实例，返回 policy 对象
        policy = TorchPolicy_R(
            self.seed,
            behavior_spec,
            self.trainer_settings.network_settings,
            actor_cls,
            actor_kwargs,
        )
        self.maybe_load_replay_buffer()
        return policy

    def get_policy(self, name_behavior_id: str) -> Policy:
        """
        从训练器中获取与 name_behavior_id 相关的策略
        :param name_behavior_id: 策略的完整标识符
        """
        # 直接返回当前对象的 policy 属性，即 TorchPolicy 类的实例
        return self.policy

    @staticmethod
    def get_trainer_name() -> str:
        # 返回常量 TRAINER_NAME，该常量表示训练器的名称
        return TRAINER_NAME
