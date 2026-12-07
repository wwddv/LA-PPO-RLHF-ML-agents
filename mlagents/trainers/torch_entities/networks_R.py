from typing import Callable, List, Dict, Tuple, Optional, Union, Any
import abc

from mlagents.torch_utils import torch, nn

from mlagents_envs.base_env import ActionSpec, ObservationSpec, ObservationType
from mlagents.trainers.torch_entities.action_model import ActionModel
from mlagents.trainers.torch_entities.agent_action import AgentAction
from mlagents.trainers.settings import NetworkSettings, EncoderType, ConditioningType
from mlagents.trainers.torch_entities.utils import ModelUtils
from mlagents.trainers.torch_entities.decoders import ValueHeads
from mlagents.trainers.torch_entities.layers import LSTM, LinearEncoder
from mlagents.trainers.torch_entities.encoders import VectorInput
from mlagents.trainers.buffer import AgentBuffer
from mlagents.trainers.trajectory import ObsUtil
from mlagents.trainers.torch_entities.conditioning import ConditionalEncoder
from mlagents.trainers.torch_entities.attention import (
    EntityEmbedding,
    ResidualSelfAttention,
    get_zero_entities_mask,
)
from mlagents.trainers.exception import UnityTrainerException
import numpy as np
import enum
import os
import time
import torch.nn.functional as F
device = 'cuda'
ActivationFunction = Callable[[torch.Tensor], torch.Tensor]
EncoderFunction = Callable[
    [torch.Tensor, int, ActivationFunction, int, str, bool], torch.Tensor
]
EPSILON = 1e-7

class Cfg(enum.Enum):
    # AGENT= "ppo"

    # THIS NEEDS TO BE SPECIFIED MANUALLY
    EXPERIMENT= "PEBBLE"

    # REWARD LEARNING
    SEGMENT= 20
    # --- paper-alignment switches (env-overridable, see LA_docs/PAPER_ALIGN_CHANGES.md) ---
    # "linear" = paper's unconstrained scalar; "tanh" = previous behaviour.
    ACTIVATION= os.environ.get("LA_RM_ACTIVATION", "linear")
    # "paper" = uniform over all valid K-window end points (terminal is a candidate);
    # "legacy" = the old 2M / 30% / uniform(0.2, 1.0) heuristic.
    SEGMENT_MODE= os.environ.get("LA_SEGMENT_MODE", "paper")
    # "normalized" = label direction uses sum(r) / L_source (same as the LA loss);
    # "raw" = previous behaviour, label direction uses the raw K-window sum.
    LABEL_MODE= os.environ.get("LA_LABEL_MODE", "normalized")
    # "soft" = tie -> y in [0.5, 1) with soft CE; "skip" = drop tie pairs;
    # "random" = Bernoulli tie label.
    TIE_MODE= os.environ.get("LA_TIE_MODE", "soft")
    # On an exact tie, P(prefer the longer source trajectory). 0.5 = no prior.
    # v3: keep preferences neutral on ties; a survival prior belongs in an
    # explicit reward term, not in the preference label.
    TIE_LONGER_P= float(os.environ.get("LA_TIE_LONGER_P", "0.5"))
    # epsilon_n in the paper. Applied only to hard (0/1) labels.
    LABEL_FLIP= float(os.environ.get("LA_LABEL_FLIP", "0.1"))
    # Paper describes a single reward network; 3 is the PEBBLE-style ensemble.
    # Set LA_ENSEMBLE_SIZE=1 for a strict single-network reproduction.
    ENSEMBLE_SIZE= int(os.environ.get("LA_ENSEMBLE_SIZE", "3"))
    # NUM_SEED_STEPS= 5000
    NUM_SEED_STEPS= 0
    NUM_UNSUP_STEPS= 200000
    # NUM_UNSUP_STEPS= 10000
    NUM_INTERACT= 50
    REWARD_LR= 0.0003
    REWARD_BATCH= 128
    REWARD_UPDATE= 200
    FEED_TYPE= 0
    RESET_UPDATE= 100
    TOPK= 5
    # ENSEMBLE_SIZE is defined above (env-overridable)
    # MAX_FEEDBACK= 1400
    MAX_FEEDBACK= 14000000
    LARGE_BATCH= 10
    LABEL_MARGIN= 0.0
    TEACHER_BETA= -1
    TEACHER_GAMMA= 1
    TEACHER_EPS_MISTAKE= 0
    TEACHER_EPS_SKIP= 0
    TEACHER_EPS_EQUAL= 0
    # SCHEDULING
    REWARD_SCHEDULE= 0

    NUM_TRAIN_STEPS= 1E6
    # NUM_TRAIN_STEPS= 1E5
    REPLAY_BUFFER_CAPACITY= NUM_TRAIN_STEPS

    # EVALUATION CONFIG
    EVAL_FREQUENCY= 10000
    NUM_EVAL_EPISODES= 10
    DEVICE= "cuda"

    # LOGGER
    LOG_FREQUENCY= 10000
    LOG_SAVE_TB= True
    _MAX_EPISODE_STEPS = 1000
    # VIDEO RECORDER
    SAVE_VIDEO= False

    # SETUPS
    SEED= 1

    # ENVIRONMENT
    ENV= "dog_stand"
    GRADIENT_UPDATE= 1


def _la_make_label(
    s_raw: float,
    l_raw: float,
    s_len: int,
    l_len: int,
    label_mode: str = "normalized",
    tie_mode: str = "soft",
    flip_p: float = 0.1,
    longer_p: float = 0.65,
    rng=None,
):
    """Build one LA preference label.

    Returns a probability that the second (longer) segment wins, or None when
    the pair should be skipped.  A value of 1.0 means "second/longer wins".

    v4: tie detection is back to the original rule -- a pair is a tie whenever
    the raw K-window sums match (or the normalised scores match exactly).  This
    is the only difference w.r.t. v3, which detected ties on Z = sum(r)/L alone
    and so treated "same hits, different length" as an informative pair.
    Pass LA_TIE_RAW=0 to get the v3 behaviour back for the reverse ablation.
    On a tie the label is neutral (0.5) unless LA_TIE_LONGER_P != 0.5.
    """
    rng = np.random if rng is None else rng

    s_score = s_raw / float(s_len) if label_mode == "normalized" else s_raw
    l_score = l_raw / float(l_len) if label_mode == "normalized" else l_raw
    diff = s_score - l_score
    if os.environ.get("LA_TIE_RAW", "1") == "1":
        # legacy rule: raw-sum equality also counts as a tie
        is_tie = abs(s_raw - l_raw) <= 0.01 or abs(diff) <= 1e-12
    else:
        # v3 behaviour: only the length-normalised score decides
        is_tie = abs(diff) <= 1e-12

    if is_tie:
        if tie_mode == "skip":
            return None
        # `s` is the shorter (or equal) trajectory in get_queries, so
        # p_long = P(second/longer wins).
        p_long = longer_p if l_len > s_len else 0.5
        p_long = min(max(float(p_long), 0.0), 1.0)
        if tie_mode == "soft":
            # Soft target: no 10% flip, otherwise it would wash out the prior.
            return p_long
        u = rng.random()
        return 1.0 if u < p_long else 0.0

    label = 0 if diff > 0 else 1
    # epsilon_n: 10% symmetric flip, only for informative (non-tie) labels.
    if flip_p > 0 and rng.random() < flip_p:
        label = 1 - label
    return float(label)


# class ObservationEncoder(nn.Module):
#     ATTENTION_EMBEDDING_SIZE = 128  # 注意力嵌入大小固定为128

#     def __init__(
#         self,
#         observation_specs: List[ObservationSpec],  # 观察空间规格列表
#         h_size: int,  # 编码器的隐藏层大小
#         vis_encode_type: EncoderType,  # 视觉编码器类型
#         normalize: bool = False,  # 是否进行归一化
#     ):
#         """
#         构造函数，创建一个ObservationEncoder以处理和编码一组观测。
#         如果需要，将使用RSA处理变长观测。
#         """
#         super().__init__()
#         # 创建输入处理器及其对应的嵌入大小
#         self.processors, self.embedding_sizes = ModelUtils.create_input_processors(
#             observation_specs,
#             h_size,
#             vis_encode_type,
#             self.ATTENTION_EMBEDDING_SIZE,
#             normalize=normalize,
#         )
#         # 创建RSA和残差自注意力编码器
#         self.rsa, self.x_self_encoder = ModelUtils.create_residual_self_attention(
#             self.processors, self.embedding_sizes, self.ATTENTION_EMBEDDING_SIZE
#         )
#         # 如果需要RSA，则总编码大小包括各个嵌入大小之和及注意力嵌入大小；否则只包括各个嵌入大小之和
#         if self.rsa is not None:
#             total_enc_size = sum(self.embedding_sizes) + self.ATTENTION_EMBEDDING_SIZE
#         else:
#             total_enc_size = sum(self.embedding_sizes)
#         self.normalize = normalize
#         self._total_enc_size = total_enc_size

#         # 统计所有目标信号处理器的嵌入大小及其在processors中的下标
#         self._total_goal_enc_size = 0
#         self._goal_processor_indices: List[int] = []
#         for i in range(len(observation_specs)):
#             if observation_specs[i].observation_type == ObservationType.GOAL_SIGNAL:
#                 self._total_goal_enc_size += self.embedding_sizes[i]
#                 self._goal_processor_indices.append(i)

#     @property
#     def total_enc_size(self) -> int:
#         """
#         返回该ObservationEncoder的总编码大小。
#         """
#         return self._total_enc_size

#     @property
#     def total_goal_enc_size(self) -> int:
#         """
#         返回该ObservationEncoder所有目标信号处理器的总嵌入大小。
#         """
#         return self._total_goal_enc_size

#     def update_normalization(self, buffer: AgentBuffer) -> None:
#         # 从buffer中创建观测
#         obs = ObsUtil.from_buffer(buffer, len(self.processors))
#         # 更新向量处理器的归一化信息
#         for vec_input, enc in zip(obs, self.processors):
#             if isinstance(enc, VectorInput):
#                 enc.update_normalization(torch.as_tensor(vec_input.to_ndarray()))

#     def copy_normalization(self, other_encoder: "ObservationEncoder") -> None:
#         # 如果需要，复制向量处理器的归一化信息
#         if self.normalize:
#             for n1, n2 in zip(self.processors, other_encoder.processors):
#                 if isinstance(n1, VectorInput) and isinstance(n2, VectorInput):
#                     n1.copy_normalization(n2)

#     def forward(self, inputs: List[torch.Tensor]) -> torch.Tensor:
#         """
#         Encode observations using a list of processors and an RSA.
#         :param inputs: List of Tensors corresponding to a set of obs.
#         """
#         encodes = []
#         var_len_processor_inputs: List[Tuple[nn.Module, torch.Tensor]] = []

#         # 遍历输入处理器列表
#         for idx, processor in enumerate(self.processors):
#             if not isinstance(processor, EntityEmbedding):
#                 # 如果输入处理器不是实体嵌入，则可以直接编码输入
#                 obs_input = inputs[idx]
#                 processed_obs = processor(obs_input)
#                 encodes.append(processed_obs)
#             else:
#                 # 如果输入处理器是实体嵌入，则将输入和输入处理器保存在列表中以供后续处理
#                 var_len_processor_inputs.append((processor, inputs[idx]))
        
#         # 如果有编码结果，则将编码结果在第一个维度上拼接起来，构成自编码器的输入张量
#         if len(encodes) != 0:
#             encoded_self = torch.cat(encodes, dim=1)
#             input_exist = True
#         else:
#             # 如果没有编码结果，则构造一个大小为0的张量作为自编码器的输入张量，并将input_exist标记为False
#             encoded_self = torch.zeros((inputs[0].shape[0], 0)).to(inputs[0].device)
#             input_exist = False
        
#         # 如果存在变长输入处理器，并且有预处理自编码器，则需要用RSA对变长输入处理器的结果进行编码
#         if len(var_len_processor_inputs) > 0 and self.rsa is not None:
#             # 获取所有变长输入处理器的输入，并生成一个全零的掩码张量
#             masks = get_zero_entities_mask([p_i[1] for p_i in var_len_processor_inputs])
#             embeddings: List[torch.Tensor] = []
            
#             # 如果存在预处理自编码器，则将编码结果传入预处理自编码器中进行处理
#             processed_self = (
#                 self.x_self_encoder(encoded_self)
#                 if input_exist and self.x_self_encoder is not None
#                 else None
#             )
            
#             # 对所有变长输入处理器的输入使用对应的输入处理器进行编码，并将编码结果添加到一个列表中
#             for processor, var_len_input in var_len_processor_inputs:
#                 embeddings.append(processor(processed_self, var_len_input))
            
#             # 将所有编码结果在第二个维度上拼接起来，生成一个QKV张量，其中Q、K和V均为相同的张量
#             qkv = torch.cat(embeddings, dim=1)
            
#             # 对QKV张量使用掩码和注意力机制进行编码，得到注意力嵌入张量
#             attention_embedding = self.rsa(qkv, masks)
            
#             # 将注意力嵌入张量和编码结果在第二个维度上拼接起来，构成新的自编码器输入张量
#             if not input_exist:
#                 encoded_self = torch.cat([attention_embedding], dim=1)
#                 input_exist = True
#             else:
#                 encoded_self = torch.cat([encoded_self, attention_embedding], dim=1)
        
#         # 如果输入不存在，则抛出异常
#         if not input_exist:
#             raise UnityTrainerException(
#                 "The trainer was unable to process any of the provided inputs. "
#                 "Make sure the trained agents has at least one sensor attached to them."
#             )

#         return encoded_self
class ObservationEncoder(nn.Module):
    ATTENTION_EMBEDDING_SIZE = 128  # The embedding size of attention is fixed

    def __init__(
        self,
        observation_specs: List[ObservationSpec],
        h_size: int,
        vis_encode_type: EncoderType,
        normalize: bool = False,
    ):
        """
        Returns an ObservationEncoder that can process and encode a set of observations.
        Will use an RSA if needed for variable length observations.
        """
        '''
        这个类的构造函数初始化了一个编码器，接受一组 ObservationSpec，这些 ObservationSpec 描述了模型的输入，包括普通输入和可变长度输入。
        通过调用 ModelUtils.create_input_processors 方法，可以为每个输入类型创建相应的编码器，并返回用于编码输入的处理器和嵌入向量大小。
        最后，将它们分配给 processors 和 embedding_sizes 属性。
        '''
        super().__init__()
        self.processors, self.embedding_sizes = ModelUtils.create_input_processors(
            observation_specs,
            h_size,
            vis_encode_type,
            self.ATTENTION_EMBEDDING_SIZE,
            normalize=normalize,
        )
        self.rsa, self.x_self_encoder = ModelUtils.create_residual_self_attention(
            self.processors, self.embedding_sizes, self.ATTENTION_EMBEDDING_SIZE
        )
        '''
        如果存在可变长度输入，则创建一个残差自注意力网络（Residual Self Attention）来编码这些输入。
        调用 ModelUtils.create_residual_self_attention 方法，该方法返回一个残差自注意力网络和一个自我编码器（Self Encoder）。
        '''
        if self.rsa is not None:
            total_enc_size = sum(self.embedding_sizes) + self.ATTENTION_EMBEDDING_SIZE
        else:
            total_enc_size = sum(self.embedding_sizes)
        self.normalize = normalize
        self._total_enc_size = total_enc_size

        self._total_goal_enc_size = 0
        self._goal_processor_indices: List[int] = []
        for i in range(len(observation_specs)):
            if observation_specs[i].observation_type == ObservationType.GOAL_SIGNAL:
                self._total_goal_enc_size += self.embedding_sizes[i]
                self._goal_processor_indices.append(i)

    @property
    def total_enc_size(self) -> int:
        """
        Returns the total encoding size for this ObservationEncoder.
        """
        return self._total_enc_size

    @property
    def total_goal_enc_size(self) -> int:
        """
        Returns the total goal encoding size for this ObservationEncoder.
        """
        return self._total_goal_enc_size
    '''
    接下来是 ObservationEncoder 类的 update_normalization 和 copy_normalization 方法。这两个方法用于在训练过程中更新和复制归一化参数。
    update_normalization 方法用于更新归一化参数。它从 AgentBuffer 中提取观测值并将它们传递给相应的 VectorInput 处理器进行更新。
    其中，ObsUtil.from_buffer 方法用于从 AgentBuffer 中提取观测值，torch.as_tensor 方法将 numpy 数组转换为 tensor。
    copy_normalization 方法用于复制归一化参数。它将另一个 ObservationEncoder 实例中的归一化参数复制到当前实例中。
    如果当前实例是进行归一化的，则对于相应的 VectorInput 处理器，使用 copy_normalization 方法从另一个实例中复制其参数。
    最后是 ObservationEncoder 类的 forward 方法，用于对观测值进行编码。
    该方法使用了 ModelUtils.create_input_processors 和 ModelUtils.create_residual_self_attention 方法中生成的处理器和自注意力机制进行编码。
    对于非可变长度的观测值，使用相应的处理器将其编码。对于可变长度的观测值，将其传递给相应的处理器进行编码，然后使用自注意力机制对编码后的向量进行聚合。
    最后，将所有编码后的向量连接成一个向量返回。
    '''
    def update_normalization(self, buffer: AgentBuffer) -> None:
        obs = ObsUtil.from_buffer(buffer, len(self.processors))
        
        
        for vec_input, enc in zip(obs, self.processors):
            
            if isinstance(enc, VectorInput):
                enc.update_normalization(torch.as_tensor(vec_input.to_ndarray()))

    def copy_normalization(self, other_encoder: "ObservationEncoder") -> None:
        if self.normalize:
            for n1, n2 in zip(self.processors, other_encoder.processors):
                if isinstance(n1, VectorInput) and isinstance(n2, VectorInput):
                    n1.copy_normalization(n2)

    def forward(self, inputs: List[torch.Tensor]) -> torch.Tensor:
        """
        Encode observations using a list of processors and an RSA.
        :param inputs: List of Tensors corresponding to a set of obs.
        """
        '''
        这个forward方法是ObservationEncoder类中的一个函数，用于将一个输入列表inputs中的所有输入通过各自的processor进行处理和编码
        并将结果进行拼接和返回。具体来说，该函数执行以下步骤：
        遍历所有的输入inputs，使用对应的processor将输入进行处理和编码，将处理后的结果添加到一个列表encodes中；
        如果列表encodes中存在元素，则将它们沿着第1维进行拼接，得到一个张量encoded_self；
        对于所有需要用可变长度编码器进行编码的输入，使用对应的编码器和当前编码的encoded_self作为输入，得到编码后的张量，并将它们添加到一个列表embeddings中；
        对于所有需要用可变长度编码器进行编码的输入，创建一个张量masks，其中每个元素为0或1，表示对应位置上是否存在实体，
        用于将注意力机制应用到可变长度的输入中；
        如果之前得到的encoded_self不为空，将其输入到另一个可选的自注意力机制中（如果存在），得到另一个张量processed_self；
        将列表embeddings中的所有张量沿着第1维进行拼接，得到一个张量qkv；
        使用自注意力机制（如果存在）和注意力掩码将qkv编码成一个张量attention_embedding；
        如果之前得到的encoded_self为空，则将attention_embedding作为输出返回；否则将attention_embedding拼接到encoded_self后面，
        并将拼接后的张量作为输出返回。
        因此，ObservationEncoder的forward方法的作用是将多个输入进行编码和处理，并输出一个编码后的张量，以供神经网络的后续层进行处理。
        '''
        encodes = []
        var_len_processor_inputs: List[Tuple[nn.Module, torch.Tensor]] = []

        for idx, processor in enumerate(self.processors):
            if not isinstance(processor, EntityEmbedding):
                # The input can be encoded without having to process other inputs
                obs_input = inputs[idx]
                processed_obs = processor(obs_input)
                encodes.append(processed_obs)
            else:
                var_len_processor_inputs.append((processor, inputs[idx]))
        if len(encodes) != 0:
            encoded_self = torch.cat(encodes, dim=1)
            input_exist = True
        else:
            input_exist = False
        if len(var_len_processor_inputs) > 0 and self.rsa is not None:
            # Some inputs need to be processed with a variable length encoder
            masks = get_zero_entities_mask([p_i[1] for p_i in var_len_processor_inputs])
            embeddings: List[torch.Tensor] = []
            processed_self = (
                self.x_self_encoder(encoded_self)
                if input_exist and self.x_self_encoder is not None
                else None
            )
            for processor, var_len_input in var_len_processor_inputs:
                embeddings.append(processor(processed_self, var_len_input))
            qkv = torch.cat(embeddings, dim=1)
            attention_embedding = self.rsa(qkv, masks)
            if not input_exist:
                encoded_self = torch.cat([attention_embedding], dim=1)
                input_exist = True
            else:
                encoded_self = torch.cat([encoded_self, attention_embedding], dim=1)

        if not input_exist:
            raise UnityTrainerException(
                "The trainer was unable to process any of the provided inputs. "
                "Make sure the trained agents has at least one sensor attached to them."
            )

        return encoded_self

    def get_goal_encoding(self, inputs: List[torch.Tensor]) -> torch.Tensor:
        """
        Encode observations corresponding to goals using a list of processors.
        使用一组处理器对目标对应的观测进行编码。
        :param inputs: List of Tensors corresponding to a set of obs.
        输入：与一组观测对应的张量列表。
        """
        encodes = []
        for idx in self._goal_processor_indices:
            # 遍历目标处理器的索引，获取目标处理器
            processor = self.processors[idx]
            if not isinstance(processor, EntityEmbedding):
                # 如果目标处理器不是实体嵌入器，则可以直接对输入进行编码
                obs_input = inputs[idx]  # 获取输入
                processed_obs = processor(obs_input)  # 对输入进行处理
                encodes.append(processed_obs)  # 将处理后的结果添加到编码列表中
            else:
                raise UnityTrainerException(
                    "The one of the goals uses variable length observations. This use "
                    "case is not supported."
                )
        if len(encodes) != 0:
            # 如果编码列表不为空，则将编码列表中的结果按行连接起来
            encoded = torch.cat(encodes, dim=1)
        else:
            raise UnityTrainerException(
                "Trainer was unable to process any of the goals provided as input."
            )
        return encoded  # 返回编码结果

# 产生网络结构类
class NetworkBody(nn.Module):
    '''
    这个类的初始化方法，接受三个参数。第一个参数是一个 List 类型的 ObservationSpec 对象，第二个参数是 NetworkSettings 类型的对象，
    第三个参数是一个整数。这个方法中首先调用了父类的初始化方法 super().__init__()。
    '''
    def __init__(
        self,
        observation_specs: List[ObservationSpec],
        network_settings: NetworkSettings,
        encoded_act_size: int = 0,
    ):
        '''
        这些语句定义了几个成员变量。normalize 变量是一个布尔类型，表示是否对输入进行规范化；use_lstm 变量是一个布尔类型，
        表示是否使用 LSTM（长短时记忆网络）；h_size 变量是一个整数，表示隐藏层单元的数量；m_size 变量是一个整数，表示 LSTM 中记忆单元的数量。
        '''
        super().__init__()
        self.normalize = network_settings.normalize
        self.use_lstm = network_settings.memory is not None
        self.h_size = network_settings.hidden_units
        self.m_size = (
            network_settings.memory.memory_size
            if network_settings.memory is not None
            else 0
        )
        '''
        这一句定义了一个名为 observation_encoder 的成员变量，它是一个 ObservationEncoder 对象。在创建 ObservationEncoder 对象时，
        它接受了一些参数，包括 observation_specs、self.h_size、network_settings.vis_encode_type 和 self.normalize。
        这个语句的作用是创建一个用于对输入进行编码的神经网络。
        '''
        self.observation_encoder = ObservationEncoder(
            observation_specs,
            self.h_size,
            network_settings.vis_encode_type,
            self.normalize,
        )
        '''
        这三句语句用于计算编码器的输出维度。processors 是一个列表，它包含编码器的各个处理器，这里将其赋给了 processors 成员变量。
        total_enc_size 是编码器输出的总维度，其初始值等于 observation_encoder 对象的 total_enc_size 属性值。
        然后将 encoded_act_size 加到 total_enc_size 上，encoded_act_size 表示动作的编码维度。
        '''
        self.processors = self.observation_encoder.processors
        total_enc_size = self.observation_encoder.total_enc_size
        total_enc_size += encoded_act_size
        '''

        紧接着，根据编码向量的长度和动作编码向量的长度，决定使用哪种类型的编码器。
        如果 total_goal_enc_size 大于 0 并且 goal_conditioning_type 是 ConditioningType.HYPER 类型，则使用 ConditionalEncoder；
        否则使用 LinearEncoder。最后，根据是否使用 LSTM，设置相应的 LSTM 层或将其置为 None。
        '''
        if (
            self.observation_encoder.total_goal_enc_size > 0
            and network_settings.goal_conditioning_type == ConditioningType.HYPER
        ):
            self._body_endoder = ConditionalEncoder(
                total_enc_size,
                self.observation_encoder.total_goal_enc_size,
                self.h_size,
                network_settings.num_layers,
                1,
            )
        else:
            self._body_endoder = LinearEncoder(
                total_enc_size, network_settings.num_layers, self.h_size
            )

        if self.use_lstm:
            self.lstm = LSTM(self.h_size, self.m_size)
        else:
            self.lstm = None  # type: ignore
    '''
    除了构造函数之外，还定义了 update_normalization 和 copy_normalization 两个方法。
    其中，update_normalization 方法接受一个 AgentBuffer 类型的对象作为参数，用于更新观测数据的归一化信息。
    copy_normalization 方法接受另一个 NetworkBody 类型的对象作为参数，用于将该对象的归一化信息拷贝到当前对象中。
    '''
    def update_normalization(self, buffer: AgentBuffer) -> None:
        self.observation_encoder.update_normalization(buffer)

    def copy_normalization(self, other_network: "NetworkBody") -> None:
        self.observation_encoder.copy_normalization(other_network.observation_encoder)

    @property
    def memory_size(self) -> int:
        return self.lstm.memory_size if self.use_lstm else 0
    '''
    forward 方法的输入参数包括：
    inputs，类型为 List[torch.Tensor]，表示输入的观测列表；
    actions，类型为 Optional[torch.Tensor]，表示输入的动作，可以为 None；
    memories，类型为 Optional[torch.Tensor]，表示网络的记忆状态，可以为 None；
    sequence_length，类型为 int，表示输入序列的长度，缺省值为 1。
    forward 方法的输出结果为一个元组，包括两个元素：
    第一个元素是 encoding，类型为 torch.Tensor，表示经过编码器编码后的特征向量；
    第二个元素是 memories，类型为 torch.Tensor，表示编码器的记忆状态。   
    '''
    def forward(
        self,
        inputs: List[torch.Tensor],
        actions: Optional[torch.Tensor] = None,
        memories: Optional[torch.Tensor] = None,
        sequence_length: int = 1,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        # 调用 ObservationEncoder 对象的 __call__ 方法，对输入的观测列表进行编码，得到编码后的结果 encoded_self。
        encoded_self = self.observation_encoder(inputs)
        # 如果输入的动作不为 None，则将其与编码后的结果 encoded_self 在第 1 个维度上拼接起来。
        if actions is not None:
            encoded_self = torch.cat([encoded_self, actions], dim=1)
        '''
        判断 self._body_endoder 的类型，如果是 ConditionalEncoder，则调用 ObservationEncoder 对象的 get_goal_encoding 方法，得到目标的编码 goal，并将其传给 ConditionalEncoder 对象的 __call__ 方法，对拼接后的结果进行进一步编码得到 encoding。
        如果 self._body_endoder 不是 ConditionalEncoder，则将拼接后的结果 encoded_self 传给 LinearEncoder 对象的 __call__ 方法，对其进行线性变换得到 encoding。
        '''
        if isinstance(self._body_endoder, ConditionalEncoder):
            goal = self.observation_encoder.get_goal_encoding(inputs)
            encoding = self._body_endoder(encoded_self, goal)
        else:
            encoding = self._body_endoder(encoded_self)

        '''
        判断网络是否使用 LSTM，如果是，则将 encoding 在第 1 个维度上 reshape 成 [batch_size, sequence_length, self.h_size] 的形状，然后调用 LSTM 对象的 __call__ 方法，对序列进行处理，并返回新的编码结果 encoding 和记忆状态 memories。
        最后将 encoding 再次 reshape 成 [batch_size, self.m_size // 2] 的形状，并返回编码结果和记
        '''
        if self.use_lstm:
            # Resize to (batch, sequence length, encoding size)
            encoding = encoding.reshape([-1, sequence_length, self.h_size])
            encoding, memories = self.lstm(encoding, memories)
            encoding = encoding.reshape([-1, self.m_size // 2])
        return encoding, memories


class MultiAgentNetworkBody(torch.nn.Module):
    """
    A network body that uses a self attention layer to handle state
    and action input from a potentially variable number of agents that
    share the same observation and action space.
    """

    def __init__(
        self,
        observation_specs: List[ObservationSpec],
        network_settings: NetworkSettings,
        action_spec: ActionSpec,
    ):
        super().__init__()
        self.normalize = network_settings.normalize
        self.use_lstm = network_settings.memory is not None
        self.h_size = network_settings.hidden_units
        self.m_size = (
            network_settings.memory.memory_size
            if network_settings.memory is not None
            else 0
        )
        self.action_spec = action_spec
        self.observation_encoder = ObservationEncoder(
            observation_specs,
            self.h_size,
            network_settings.vis_encode_type,
            self.normalize,
        )
        self.processors = self.observation_encoder.processors

        # Modules for multi-agent self-attention
        obs_only_ent_size = self.observation_encoder.total_enc_size
        q_ent_size = (
            obs_only_ent_size
            + sum(self.action_spec.discrete_branches)
            + self.action_spec.continuous_size
        )

        attention_embeding_size = self.h_size
        self.obs_encoder = EntityEmbedding(
            obs_only_ent_size, None, attention_embeding_size
        )
        self.obs_action_encoder = EntityEmbedding(
            q_ent_size, None, attention_embeding_size
        )

        self.self_attn = ResidualSelfAttention(attention_embeding_size)

        self.linear_encoder = LinearEncoder(
            attention_embeding_size,
            network_settings.num_layers,
            self.h_size,
            kernel_gain=(0.125 / self.h_size) ** 0.5,
        )

        if self.use_lstm:
            self.lstm = LSTM(self.h_size, self.m_size)
        else:
            self.lstm = None  # type: ignore
        self._current_max_agents = torch.nn.Parameter(
            torch.as_tensor(1), requires_grad=False
        )

    @property
    def memory_size(self) -> int:
        return self.lstm.memory_size if self.use_lstm else 0

    def update_normalization(self, buffer: AgentBuffer) -> None:
        self.observation_encoder.update_normalization(buffer)

    def copy_normalization(self, other_network: "MultiAgentNetworkBody") -> None:
        self.observation_encoder.copy_normalization(other_network.observation_encoder)

    def _get_masks_from_nans(self, obs_tensors: List[torch.Tensor]) -> torch.Tensor:
        """
        Get attention masks by grabbing an arbitrary obs across all the agents
        Since these are raw obs, the padded values are still NaN
        """
        only_first_obs = [_all_obs[0] for _all_obs in obs_tensors]
        # Just get the first element in each obs regardless of its dimension. This will speed up
        # searching for NaNs.
        only_first_obs_flat = torch.stack(
            [_obs.flatten(start_dim=1)[:, 0] for _obs in only_first_obs], dim=1
        )
        # Get the mask from NaNs
        attn_mask = only_first_obs_flat.isnan().float()
        return attn_mask

    def _copy_and_remove_nans_from_obs(
        self, all_obs: List[List[torch.Tensor]], attention_mask: torch.Tensor
    ) -> List[List[torch.Tensor]]:
        """
        Helper function to remove NaNs from observations using an attention mask.
        """
        obs_with_no_nans = []
        for i_agent, single_agent_obs in enumerate(all_obs):
            no_nan_obs = []
            for obs in single_agent_obs:
                new_obs = obs.clone()
                new_obs[attention_mask.bool()[:, i_agent], ::] = 0.0  # Remove NaNs fast
                no_nan_obs.append(new_obs)
            obs_with_no_nans.append(no_nan_obs)
        return obs_with_no_nans

    def forward(
        self,
        obs_only: List[List[torch.Tensor]],
        obs: List[List[torch.Tensor]],
        actions: List[AgentAction],
        memories: Optional[torch.Tensor] = None,
        sequence_length: int = 1,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Returns sampled actions.
        If memory is enabled, return the memories as well.
        :param obs_only: Observations to be processed that do not have corresponding actions.
            These are encoded with the obs_encoder.
        :param obs: Observations to be processed that do have corresponding actions.
            After concatenation with actions, these are processed with obs_action_encoder.
        :param actions: After concatenation with obs, these are processed with obs_action_encoder.
        :param memories: If using memory, a Tensor of initial memories.
        :param sequence_length: If using memory, the sequence length.
        """
        self_attn_masks = []
        self_attn_inputs = []
        concat_f_inp = []
        if obs:
            obs_attn_mask = self._get_masks_from_nans(obs)
            obs = self._copy_and_remove_nans_from_obs(obs, obs_attn_mask)
            for inputs, action in zip(obs, actions):
                encoded = self.observation_encoder(inputs)
                cat_encodes = [
                    encoded,
                    action.to_flat(self.action_spec.discrete_branches),
                ]
                concat_f_inp.append(torch.cat(cat_encodes, dim=1))
            f_inp = torch.stack(concat_f_inp, dim=1)
            self_attn_masks.append(obs_attn_mask)
            self_attn_inputs.append(self.obs_action_encoder(None, f_inp))

        concat_encoded_obs = []
        if obs_only:
            obs_only_attn_mask = self._get_masks_from_nans(obs_only)
            obs_only = self._copy_and_remove_nans_from_obs(obs_only, obs_only_attn_mask)
            for inputs in obs_only:
                encoded = self.observation_encoder(inputs)
                concat_encoded_obs.append(encoded)
            g_inp = torch.stack(concat_encoded_obs, dim=1)
            self_attn_masks.append(obs_only_attn_mask)
            self_attn_inputs.append(self.obs_encoder(None, g_inp))

        encoded_entity = torch.cat(self_attn_inputs, dim=1)
        encoded_state = self.self_attn(encoded_entity, self_attn_masks)

        flipped_masks = 1 - torch.cat(self_attn_masks, dim=1)
        num_agents = torch.sum(flipped_masks, dim=1, keepdim=True)
        if torch.max(num_agents).item() > self._current_max_agents:
            self._current_max_agents = torch.nn.Parameter(
                torch.as_tensor(torch.max(num_agents).item()), requires_grad=False
            )

        # num_agents will be -1 for a single agent and +1 when the current maximum is reached
        num_agents = num_agents * 2.0 / self._current_max_agents - 1

        encoding = self.linear_encoder(encoded_state)
        if self.use_lstm:
            # Resize to (batch, sequence length, encoding size)
            encoding = encoding.reshape([-1, sequence_length, self.h_size])
            encoding, memories = self.lstm(encoding, memories)
            encoding = encoding.reshape([-1, self.m_size // 2])
        encoding = torch.cat([encoding, num_agents], dim=1)
        return encoding, memories


class Critic(abc.ABC):
    @abc.abstractmethod
    def update_normalization(self, buffer: AgentBuffer) -> None:
        """
        Updates normalization of Actor based on the provided List of vector obs.
        :param vector_obs: A List of vector obs as tensors.
        """
        pass

    def critic_pass(
        self,
        inputs: List[torch.Tensor],
        memories: Optional[torch.Tensor] = None,
        sequence_length: int = 1,
    ) -> Tuple[Dict[str, torch.Tensor], torch.Tensor]:
        """
        Get value outputs for the given obs.
        :param inputs: List of inputs as tensors.
        :param memories: Tensor of memories, if using memory. Otherwise, None.
        :returns: Dict of reward stream to output tensor for values.
        """
        pass


class ValueNetwork(nn.Module, Critic):
    def __init__(
        self,
        stream_names: List[str],
        observation_specs: List[ObservationSpec],
        network_settings: NetworkSettings,
        encoded_act_size: int = 0,
        outputs_per_stream: int = 1,
    ):

        # This is not a typo, we want to call __init__ of nn.Module
        nn.Module.__init__(self)
        self.network_body = NetworkBody(
            observation_specs, network_settings, encoded_act_size=encoded_act_size
        )
        if network_settings.memory is not None:
            encoding_size = network_settings.memory.memory_size // 2
        else:
            encoding_size = network_settings.hidden_units
        self.value_heads = ValueHeads(stream_names, encoding_size, outputs_per_stream)

    def update_normalization(self, buffer: AgentBuffer) -> None:
        self.network_body.update_normalization(buffer)

    @property
    def memory_size(self) -> int:
        return self.network_body.memory_size

    def critic_pass(
        self,
        inputs: List[torch.Tensor],
        memories: Optional[torch.Tensor] = None,
        sequence_length: int = 1,
    ) -> Tuple[Dict[str, torch.Tensor], torch.Tensor]:
        value_outputs, critic_mem_out = self.forward(
            inputs, memories=memories, sequence_length=sequence_length
        )
        return value_outputs, critic_mem_out

    def forward(
        self,
        inputs: List[torch.Tensor],
        actions: Optional[torch.Tensor] = None,
        memories: Optional[torch.Tensor] = None,
        sequence_length: int = 1,
    ) -> Tuple[Dict[str, torch.Tensor], torch.Tensor]:
        encoding, memories = self.network_body(
            inputs, actions, memories, sequence_length
        )
        output = self.value_heads(encoding)
        return output, memories


class Actor(abc.ABC):
    @abc.abstractmethod
    def update_normalization(self, buffer: AgentBuffer) -> None:
        """
        Updates normalization of Actor based on the provided List of vector obs.
        :param vector_obs: A List of vector obs as tensors.
        """
        pass

    def get_action_and_stats(
        self,
        inputs: List[torch.Tensor],
        masks: Optional[torch.Tensor] = None,
        memories: Optional[torch.Tensor] = None,
        sequence_length: int = 1,
    ) -> Tuple[AgentAction, Dict[str, Any], torch.Tensor]:
        """
        Returns sampled actions.
        If memory is enabled, return the memories as well.
        :param inputs: A List of inputs as tensors.
        :param masks: If using discrete actions, a Tensor of action masks.
        :param memories: If using memory, a Tensor of initial memories.
        :param sequence_length: If using memory, the sequence length.
        :return: A Tuple of AgentAction, ActionLogProbs, entropies, and memories.
            Memories will be None if not using memory.
        """
        pass

    def get_stats(
        self,
        inputs: List[torch.Tensor],
        actions: AgentAction,
        masks: Optional[torch.Tensor] = None,
        memories: Optional[torch.Tensor] = None,
        sequence_length: int = 1,
    ) -> Dict[str, Any]:
        """
        Returns log_probs for actions and entropies.
        If memory is enabled, return the memories as well.
        :param inputs: A List of inputs as tensors.
        :param actions: AgentAction of actions.
        :param masks: If using discrete actions, a Tensor of action masks.
        :param memories: If using memory, a Tensor of initial memories.
        :param sequence_length: If using memory, the sequence length.
        :return: A Tuple of AgentAction, ActionLogProbs, entropies, and memories.
            Memories will be None if not using memory.
        """

        pass

    @abc.abstractmethod
    def forward(
        self,
        inputs: List[torch.Tensor],
        masks: Optional[torch.Tensor] = None,
        memories: Optional[torch.Tensor] = None,
    ) -> Tuple[Union[int, torch.Tensor], ...]:
        """
        Forward pass of the Actor for inference. This is required for export to ONNX, and
        the inputs and outputs of this method should not be changed without a respective change
        in the ONNX export code.
        """
        pass


class RewardModel:
    def __init__(self, observation_specs: List[ObservationSpec], action_spec: ActionSpec, network_settings : NetworkSettings, 
                 ensemble_size=3, lr=3e-4, mb_size = 128, size_segment=1, 
                 env_maker=None, max_size=10000, activation='tanh', capacity=1e4,  
                 large_batch=1, label_margin=0.0, 
                 teacher_beta=-1, teacher_gamma=1, 
                 teacher_eps_mistake=0, 
                 teacher_eps_skip=0, 
                 teacher_eps_equal=0,
                 ):
        
        # train data is trajectories, must process to sa and s..   
        self.observation_encoder = ObservationEncoder(
            observation_specs,
            256,
            network_settings.vis_encode_type,
            network_settings.normalize,
        )
        self.ds = self.observation_encoder.total_enc_size
        self.da = (action_spec.continuous_size
                    + sum(action_spec.discrete_branches))
        # self.ds = ds
        # self.da = da
        self.de = ensemble_size
        self.lr = lr
        self.ensemble = []
        self.paramlst = []
        self.opt = None
        self.model = None
        self.max_size = max_size
        self.activation = activation
        self.size_segment = size_segment
        
        self.capacity = int(capacity)
        # self.buffer_seg1 = np.empty((self.capacity, size_segment, self.ds+self.da), dtype=np.float32)
        # self.buffer_seg2 = np.empty((self.capacity, size_segment, self.ds+self.da), dtype=np.float32)
        self.buffer_seg1 = [0] * self.capacity
        self.buffer_seg2 = [0] * self.capacity
        # self.buffer_label = np.empty((self.capacity, 1), dtype=np.float32)
        self.buffer_label = [0] * self.capacity
        self.buffer_index = 0
        self.buffer_full = False
                
        self.construct_ensemble()
        self.inputs = []
        self.targets = []
        self.raw_actions = []
        self.img_inputs = []
        self.mb_size = mb_size
        self.origin_mb_size = mb_size
        self.train_batch_size = 128
        self.CEloss = nn.CrossEntropyLoss()
        # LA: source-trajectory lengths for the most recent get_queries() batch.
        self._la_L1 = None
        self._la_L2 = None
        # Number of hard (0/1) labels in the last train_reward() batch.
        self._last_n_hard = 0
        self.running_means = []
        self.running_stds = []
        self.best_seg = []
        self.best_label = []
        self.best_action = []
        self.large_batch = large_batch
        
        # new teacher
        self.teacher_beta = teacher_beta
        self.teacher_gamma = teacher_gamma
        self.teacher_eps_mistake = teacher_eps_mistake
        self.teacher_eps_equal = teacher_eps_equal
        self.teacher_eps_skip = teacher_eps_skip
        self.teacher_thres_skip = 0
        self.teacher_thres_equal = 0
        
        self.label_margin = label_margin
        self.label_target = 1 - 2*self.label_margin

        
    
    def softXEnt_loss(self, input, target):
        logprobs = torch.nn.functional.log_softmax (input, dim = 1)
        return  -(target * logprobs).sum() / input.shape[0]
    
    def change_batch(self, new_frac):
        self.mb_size = int(self.origin_mb_size*new_frac)
    
    def set_batch(self, new_batch):
        self.mb_size = int(new_batch)
        
    def set_teacher_thres_skip(self, new_margin):
        self.teacher_thres_skip = new_margin * self.teacher_eps_skip
        
    def set_teacher_thres_equal(self, new_margin):
        self.teacher_thres_equal = new_margin * self.teacher_eps_equal
        
    def construct_ensemble(self):
        for i in range(self.de):
            model = nn.Sequential(*self.gen_net(in_size=self.ds+self.da, 
                                           out_size=1, H=256, n_layers=3, 
                                           activation=self.activation)).float().to(device)
            self.ensemble.append(model)
            self.paramlst.extend(model.parameters())
            
        self.opt = torch.optim.Adam(self.paramlst, lr = self.lr)
            
    def add_data(self, obs, act, rew, done):
        sa_t = np.concatenate([obs, act], axis=-1)
        r_t = rew
        
        
        flat_input = sa_t.reshape(1, self.da+self.ds)
        # print("sa_t", sa_t)
        # print("flat_input", flat_input)
        r_t = np.array(r_t)
        flat_target = r_t.reshape(1, 1)
        # print("len(self.inputs)", len(self.inputs), done)

        init_data = len(self.inputs) == 0
        if init_data:
            self.inputs.append(flat_input)
            self.targets.append(flat_target)
        elif done > 0.5:
            if len(self.inputs[-1]) == 0:
                self.inputs[-1] = flat_input
                self.targets[-1] = flat_target
            else:
                self.inputs[-1] = np.concatenate([self.inputs[-1], flat_input])
                self.targets[-1] = np.concatenate([self.targets[-1], flat_target])
            # FIFO
            if len(self.inputs) > self.max_size:
                # print("max_size")
                self.inputs = self.inputs[1:]
                self.targets = self.targets[1:]
            self.inputs.append([])
            self.targets.append([])
        else:
            if len(self.inputs[-1]) == 0:
                self.inputs[-1] = flat_input
                self.targets[-1] = flat_target
            else:
                self.inputs[-1] = np.concatenate([self.inputs[-1], flat_input])
                self.targets[-1] = np.concatenate([self.targets[-1], flat_target])

        # print("self.inputs", self.inputs)
    def clear_data(self):
        self.inputs = []
        self.targets = []       

    def add_data_batch_R(self, obses, acts, rewards, term):
        num_env = len(obses)
        # rewards = np.array(rewards)[:, np.newaxis]
        # print(obses.shape, len(rewards[0]))
        for index in range(num_env):
            done = 0
            if index == num_env - 1 and term:
                done = 1
            self.add_data(obses[index], acts[index], rewards[index], done)

    def add_data_batch(self, obses, rewards):
        num_env = obses.shape[0]
        # rewards = np.array(rewards)[:, np.newaxis]
        # print(obses.shape, len(rewards[0]))
        for index in range(num_env):
            self.inputs.append(obses[index])
            self.targets.append(rewards[index])    
    def get_rank_probability(self, x_1, x_2):
        # get probability x_1 > x_2
        probs = []
        for member in range(self.de):
            probs.append(self.p_hat_member(x_1, x_2, member=member).cpu().numpy())
        probs = np.array(probs)
        
        return np.mean(probs, axis=0), np.std(probs, axis=0)
    
    def get_entropy(self, x_1, x_2):
        # get probability x_1 > x_2
        probs = []
        for member in range(self.de):
            probs.append(self.p_hat_entropy(x_1, x_2, member=member).cpu().numpy())
        probs = np.array(probs)
        return np.mean(probs, axis=0), np.std(probs, axis=0)

    def p_hat_member(self, x_1, x_2, member=-1):
        # softmaxing to get the probabilities according to eqn 1
        with torch.no_grad():
            r_hat1 = self.r_hat_member(x_1, member=member)
            r_hat2 = self.r_hat_member(x_2, member=member)
            r_hat1 = r_hat1.sum(axis=1)
            r_hat2 = r_hat2.sum(axis=1)
            r_hat = torch.cat([r_hat1, r_hat2], axis=-1)
        
        # taking 0 index for probability x_1 > x_2
        return F.softmax(r_hat, dim=-1)[:,0]
    
    def p_hat_entropy(self, x_1, x_2, member=-1):
        # softmaxing to get the probabilities according to eqn 1
        with torch.no_grad():
            r_hat1 = self.r_hat_member(x_1, member=member)
            r_hat2 = self.r_hat_member(x_2, member=member)
            r_hat1 = r_hat1.sum(axis=1)
            r_hat2 = r_hat2.sum(axis=1)
            r_hat = torch.cat([r_hat1, r_hat2], axis=-1)
        
        ent = F.softmax(r_hat, dim=-1) * F.log_softmax(r_hat, dim=-1)
        ent = ent.sum(axis=-1).abs()
        return ent

    # def r_hat_member(self, x, member=-1):
    #     result_member = []
    #     for xx in x:
    #         # 1. 安全检查：如果数据是空的，或者维度为0，跳过或补零
    #         if len(xx) == 0:
    #             # 遇到空数据，返回一个零值作为默认奖励，防止报错
    #             # 这里的 device 变量需要确保在你的上下文里能访问到
    #             result_member.append(torch.tensor([0.0], device=device, requires_grad=True))
    #             continue

    #         # 2. 强制类型转换 (解决 object 类型报错)
    #         # 先转 float32 确保 PyTorch 能认
    #         try:
    #             tensor_input = torch.from_numpy(np.asarray(xx).astype(np.float32)).float().to(device)
                
    #             # 3. 再次检查 tensor 形状
    #             if tensor_input.shape[-1] == 0:
    #                  result_member.append(torch.tensor([0.0], device=device, requires_grad=True))
    #                  continue
                     
    #             # 4. 前向传播
    #             result_member.append(self.ensemble[member](tensor_input))
    #         except Exception as e:
    #             print(f"Error processing trajectory segment: {e}")
    #             print(f"Segment shape: {np.asarray(xx).shape}")
    #             # 出错时返回 0，保证训练不中断
    #             result_member.append(torch.tensor([0.0], device=device, requires_grad=True))
            
    #     return result_member

    def r_hat_member(self, x, member=-1):
        # x 已经是 GPU 上的 Tensor
        return self.ensemble[member](x)

    def r_hat(self, x):
        # they say they average the rewards from each member of the ensemble, but I think this only makes sense if the rewards are already normalized
        # but I don't understand how the normalization should be happening right now :(
        r_hats = []
        for member in range(self.de):
            r_hats.append(self.r_hat_member(x, member=member).detach().cpu().numpy())
        r_hats = np.array(r_hats)
        return np.mean(r_hats)
    
    def r_hat_batch(self, x):
        # they say they average the rewards from each member of the ensemble, but I think this only makes sense if the rewards are already normalized
        # but I don't understand how the normalization should be happening right now :(
        # print("x", x)
        r_hats = []
        for member in range(self.de):
            r_hats.append(self.r_hat_member_ori(x, member=member).detach().cpu().numpy())
        r_hats = np.array(r_hats)

        return np.mean(r_hats, axis=0)
    
    def r_hat_member_ori(self, x, member=-1):

        # the network parameterizes r hat in eqn 1 from the paper

        # the network parameterizes r hat in eqn 1 from the paper

        return self.ensemble[member](torch.from_numpy(x).float().to(device))

    def save(self, model_dir, step):
        for member in range(self.de):
            torch.save(
                self.ensemble[member].state_dict(), '%s/reward_model_%s_%s.pt' % (model_dir, step, member)
            )
            
    def load(self, model_dir, step):
        for member in range(self.de):
            self.ensemble[member].load_state_dict(
                torch.load('%s/reward_model_%s_%s.pt' % (model_dir, step, member))
            )
    
    def get_train_acc(self):
        ensemble_acc = np.array([0 for _ in range(self.de)])
        max_len = self.capacity if self.buffer_full else self.buffer_index
        total_batch_index = np.random.permutation(max_len)
        batch_size = 256
        num_epochs = int(np.ceil(max_len/batch_size))
        
        total = 0
        for epoch in range(num_epochs):
            last_index = (epoch+1)*batch_size
            if (epoch+1)*batch_size > max_len:
                last_index = max_len
                
            sa_t_1 = self.buffer_seg1[epoch*batch_size:last_index]
            sa_t_2 = self.buffer_seg2[epoch*batch_size:last_index]
            labels = self.buffer_label[epoch*batch_size:last_index]
            labels = torch.from_numpy(labels.flatten()).long().to(device)
            total += labels.size(0)
            for member in range(self.de):
                # get logits
                r_hat1 = self.r_hat_member(sa_t_1, member=member)
                r_hat2 = self.r_hat_member(sa_t_2, member=member)
                r_hat1 = r_hat1.sum(axis=1)
                r_hat2 = r_hat2.sum(axis=1)
                r_hat = torch.cat([r_hat1, r_hat2], axis=-1)                
                _, predicted = torch.max(r_hat.data, 1)
                # print("predicted", predicted)
                # print("labels", labels)
                correct = (predicted == labels).sum().item()
                ensemble_acc[member] += correct
                
        ensemble_acc = ensemble_acc / total
        return np.mean(ensemble_acc)
    
    def get_queries(self, mb_size=20, total_steps=0):       
        # --- 1. 严格过滤 ---
        # 这一步是定长的根基：必须保证所有轨迹都比片段长
        max_len = len(self.inputs)
        valid_indices = [i for i in range(max_len) if len(self.inputs[i]) >= self.size_segment]
        
        if len(valid_indices) < 2:
            return None, None, None, None, None 

        batch_indices = np.random.choice(valid_indices, size=mb_size * 2, replace=True)
        
        indices_1 = batch_indices[:mb_size]
        indices_2 = batch_indices[mb_size:]
        
        traj_pair_1 = [self.inputs[i] for i in indices_1]
        traj_pair_2 = [self.inputs[i] for i in indices_2]
        rew_pair_1 = [self.targets[i] for i in indices_1]
        rew_pair_2 = [self.targets[i] for i in indices_2]

        aligned_sa_1, aligned_sa_2 = [], []
        aligned_r_1, aligned_r_2 = [], []
        aligned_L_1, aligned_L_2 = [], []
        generated_labels = [] 
        
        segment_len = self.size_segment 

        # --- 2. 逐条处理 ---
        for t1, t2, r1, r2 in zip(traj_pair_1, traj_pair_2, rew_pair_1, rew_pair_2):
            len1, len2 = len(t1), len(t2)
            
            # A. 确定长短
            if len1 < len2:
                s_len, l_len = len1, len2
                s_traj, l_traj = t1, t2
                s_rew, l_rew = r1, r2
                swapped = False
            else:
                s_len, l_len = len2, len1
                s_traj, l_traj = t2, t1
                s_rew, l_rew = r2, r1
                swapped = True

            # B. 选择短轨迹窗口的结束点
            if Cfg.SEGMENT_MODE.value == "legacy":
                # 旧启发式：前 2M 只取 terminal；之后 30% terminal + uniform(0.2, 1)
                if total_steps < 2000000:
                    rel_percent = 1.0
                else:
                    if np.random.random() < 0.3:
                        rel_percent = 1.0
                    else:
                        rel_percent = np.random.uniform(0.2, 1.0)
                s_target_end = int(rel_percent * s_len)
                s_target_end = max(segment_len, s_target_end)
                s_target_end = min(s_len, s_target_end)
            else:
                # paper 模式：在合法结束点 [K, L_S] 上均匀采样。
                # terminal (L_S) 只是候选之一，不再强制 2M/30% 加权。
                s_target_end = int(np.random.randint(segment_len, s_len + 1))
            
            # 直接减，不要加 if < 0 的判断，相信数学
            s_start = s_target_end - segment_len
            
            s_seg = s_traj[s_start : s_target_end]
            s_r_seg = s_rew[s_start : s_target_end]

            # [2. 长轨迹] LA paper Eq. (relative_end_position_ref / target_end_index_corr):
            #     k_end = j_S / L_S
            #     j_L   = round(k_end * L_L)
            # Use the actual (clamped) shorter endpoint, not the raw rel_percent.
            k_end = s_target_end / float(s_len)
            l_target_end = int(round(k_end * l_len))
            
            # 这里的 len(s_seg) 必定等于 segment_len
            l_target_end = max(segment_len, l_target_end) 
            l_target_end = min(l_len, l_target_end)
            
            l_start = l_target_end - segment_len
            
            l_seg = l_traj[l_start : l_target_end]
            l_r_seg = l_rew[l_start : l_target_end]

            # --- D. LA label generation ---
            # LABEL_MODE decides the direction (raw vs length-normalised),
            # TIE_MODE decides what to do with exact raw-score ties.
            s_raw = float(np.sum(s_r_seg))
            l_raw = float(np.sum(l_r_seg))
            label_s_vs_l = _la_make_label(
                s_raw,
                l_raw,
                s_len,
                l_len,
                label_mode=Cfg.LABEL_MODE.value,
                tie_mode=Cfg.TIE_MODE.value,
                flip_p=Cfg.LABEL_FLIP.value,
                longer_p=Cfg.TIE_LONGER_P.value,
            )
            if label_s_vs_l is None:
                continue

            # --- E. 存储 ---
            if not swapped:
                final_label = label_s_vs_l
                aligned_sa_1.append(s_seg)
                aligned_r_1.append(s_r_seg)
                aligned_L_1.append(s_len)
                aligned_sa_2.append(l_seg)
                aligned_r_2.append(l_r_seg)
                aligned_L_2.append(l_len)
            else:
                final_label = 1 - label_s_vs_l
                aligned_sa_1.append(l_seg)
                aligned_r_1.append(l_r_seg)
                aligned_L_1.append(l_len)
                aligned_sa_2.append(s_seg)
                aligned_r_2.append(s_r_seg)
                aligned_L_2.append(s_len)
            # print("len(t1)", len(t1))
            # print("len(t2)", len(t2))
            # print("sum(r1)", sum(r1))
            # print("sum(r2)", sum(r2))
            # print("s_score", s_score)
            # print("l_score", l_score)
            # print("final_label", final_label)
            generated_labels.append(final_label)

        # --- 3. 强制类型转换 (The Moment of Truth) ---
        # 如果这里报错 ValueError，说明切片长度确实不一致
        # 如果通过，说明长度严格一致，PyTorch 那边也就不会报错了
        if len(generated_labels) == 0:
            return None, None, None, None, None
        self._la_L1 = np.array(aligned_L_1, dtype=np.float32)
        self._la_L2 = np.array(aligned_L_2, dtype=np.float32)
        return (np.array(aligned_sa_1, dtype=np.float32), 
                np.array(aligned_sa_2, dtype=np.float32), 
                np.array(aligned_r_1, dtype=np.float32), 
                np.array(aligned_r_2, dtype=np.float32),
                np.array(generated_labels))



    def put_queries(self, sa_t_1, sa_t_2, labels):
        total_sample = sa_t_1.shape[0]
        total_sample2 = sa_t_2.shape[0]
        # print("sa_t_1", sa_t_1)
        next_index = self.buffer_index + total_sample
        if next_index >= self.capacity:
            self.buffer_full = True
            maximum_index = self.capacity - self.buffer_index
            for i in range(0, len(sa_t_1)):
                # np.copyto(self.buffer_seg1[self.buffer_index + i], sa_t_1[i])
                if self.buffer_index + i < self.capacity:
                    self.buffer_seg1[self.buffer_index + i] = sa_t_1[i]
            for i in range(0, len(sa_t_2)):
                # np.copyto(self.buffer_seg2[self.buffer_index + i], sa_t_2[i])
                if self.buffer_index + i < self.capacity:
                    self.buffer_seg2[self.buffer_index + i] = sa_t_2[i]
            # np.copyto(self.buffer_label[self.buffer_index:self.capacity], labels[:maximum_index])
            self.buffer_label[self.buffer_index:self.capacity] = labels[:maximum_index]

            remain = min(total_sample - (maximum_index), total_sample2 - (maximum_index))
            if remain > 0:
                for i in range(0, remain):
                    # np.copyto(self.buffer_seg1[self.buffer_index + i], sa_t_1[i])
                    if maximum_index + i < total_sample:
                        self.buffer_seg1[i] = sa_t_1[maximum_index + i]
                for i in range(0, remain):
                    # np.copyto(self.buffer_seg2[self.buffer_index + i], sa_t_2[i])
                    if maximum_index + i < total_sample2:
                        self.buffer_seg2[i] = sa_t_2[maximum_index + i]
                # np.copyto(self.buffer_label[0:remain], labels[maximum_index:])
                self.buffer_label[0:remain] = labels[maximum_index:]

            self.buffer_index = remain
        else:

            for i in range(0, len(sa_t_1)):
                # np.copyto(self.buffer_seg1[self.buffer_index + i], sa_t_1[i])
                if self.buffer_index + i < self.capacity:
                    self.buffer_seg1[self.buffer_index + i] = sa_t_1[i]
            for i in range(0, len(sa_t_2)):
                # np.copyto(self.buffer_seg2[self.buffer_index + i], sa_t_2[i])
                if self.buffer_index + i < self.capacity:
                    self.buffer_seg2[self.buffer_index + i] = sa_t_2[i]
            # np.copyto(self.buffer_seg1[self.buffer_index:next_index], sa_t_1)
            # np.copyto(self.buffer_seg2[self.buffer_index:next_index], sa_t_2
            # np.copyto(self.buffer_label[self.buffer_index:next_index], labels)
            self.buffer_label[self.buffer_index:next_index] = labels
            self.buffer_index = next_index
        # debug time
        # print(" self.buffer_index = next_index")   
            
    def get_label(self, sa_t_1, sa_t_2, r_t_1, r_t_2):
        
        sum_r_t_ = []
        for r in r_t_1[0]:
            sum_r_t_.append(float(sum(r)))
        sum_r_t_1 = np.array(sum_r_t_)
        # print("sum_r_t_1", sum_r_t_1)
        sum_r_t_ = []
        for r in r_t_2[0]:
            sum_r_t_.append(float(sum(r)))
        sum_r_t_2 = np.array(sum_r_t_)
        # sum_r_t_1 = np.sum(r_t_1, axis=1)
        # sum_r_t_2 = np.sum(r_t_2, axis=1)
        
        # skip the query
        if self.teacher_thres_skip > 0:
            max_r_t = np.maximum(sum_r_t_1, sum_r_t_2)
            # print("max_r_t, max_index", max_r_t, max_index)
            max_index = (max_r_t > self.teacher_thres_skip).reshape(-1)
            if sum(max_index) == 0:
                return None, None, None, None, []

            sa_t_1 = sa_t_1[max_index]
            sa_t_2 = sa_t_2[max_index]
            r_t_1 = r_t_1[max_index]
            r_t_2 = r_t_2[max_index]
            sum_r_t_1 = np.sum(r_t_1, axis=1)
            sum_r_t_2 = np.sum(r_t_2, axis=1)
        
        # equally preferable
        # print("sum_r_t_",sum_r_t_1.shape[0],sum_r_t_2.shape[0])
        margin_index = (np.abs(sum_r_t_1 - sum_r_t_2) < self.teacher_thres_equal).reshape(-1)
        
        # perfectly rational
        # seg_size = r_t_1.shape[1]
        # temp_r_t_1 = r_t_1.copy()
        # temp_r_t_2 = r_t_2.copy()
        # for index in range(seg_size-1):
        #     temp_r_t_1[:,:index+1] *= self.teacher_gamma
        #     temp_r_t_2[:,:index+1] *= self.teacher_gamma
        # sum_r_t_1 = np.sum(temp_r_t_1, axis=1)
        # sum_r_t_2 = np.sum(temp_r_t_2, axis=1)
            
        rational_labels = 1*(sum_r_t_1 < sum_r_t_2)
        if self.teacher_beta > 0: # Bradley-Terry rational model
            r_hat = torch.cat([torch.Tensor(sum_r_t_1), 
                               torch.Tensor(sum_r_t_2)], axis=-1)
            r_hat = r_hat*self.teacher_beta
            ent = F.softmax(r_hat, dim=-1)[:, 1]
            labels = torch.bernoulli(ent).int().numpy().reshape(-1, 1)
        else:
            labels = rational_labels
        
        # making a mistake
        len_labels = labels.shape[0]
        rand_num = np.random.rand(len_labels)
        noise_index = rand_num <= self.teacher_eps_mistake
        labels[noise_index] = 1 - labels[noise_index]

        # equally preferable
        labels[margin_index] = -1 
        # debug time
        # print("labels[margin_index] = -1 ") 
        return sa_t_1, sa_t_2, r_t_1, r_t_2, labels
    
    def kcenter_sampling(self):
        
        # get queries
        num_init = self.mb_size*self.large_batch
        sa_t_1, sa_t_2, r_t_1, r_t_2, _ =  self.get_queries(
            mb_size=num_init)
        
        # get final queries based on kmeans clustering
        temp_sa_t_1 = sa_t_1[:,:,:self.ds]
        temp_sa_t_2 = sa_t_2[:,:,:self.ds]
        temp_sa = np.concatenate([temp_sa_t_1.reshape(num_init, -1),  
                                  temp_sa_t_2.reshape(num_init, -1)], axis=1)
        
        max_len = self.capacity if self.buffer_full else self.buffer_index
        
        tot_sa_1 = self.buffer_seg1[:max_len, :, :self.ds]
        tot_sa_2 = self.buffer_seg2[:max_len, :, :self.ds]
        tot_sa = np.concatenate([tot_sa_1.reshape(max_len, -1),  
                                 tot_sa_2.reshape(max_len, -1)], axis=1)
        
        selected_index = self.KCenterGreedy(temp_sa, tot_sa, self.mb_size)

        r_t_1, sa_t_1 = r_t_1[selected_index], sa_t_1[selected_index]
        r_t_2, sa_t_2 = r_t_2[selected_index], sa_t_2[selected_index]
        
        # get labels
        sa_t_1, sa_t_2, r_t_1, r_t_2, labels = self.get_label(
            sa_t_1, sa_t_2, r_t_1, r_t_2)
        
        if len(labels) > 0:
            self.put_queries(sa_t_1, sa_t_2, labels)
        
        return len(labels)
    
    def kcenter_disagree_sampling(self):
        
        num_init = self.mb_size*self.large_batch
        num_init_half = int(num_init*0.5)
        
        # get queries
        sa_t_1, sa_t_2, r_t_1, r_t_2, _ =  self.get_queries(
            mb_size=num_init)
        
        # get final queries based on uncertainty
        _, disagree = self.get_rank_probability(sa_t_1, sa_t_2)
        top_k_index = (-disagree).argsort()[:num_init_half]
        r_t_1, sa_t_1 = r_t_1[top_k_index], sa_t_1[top_k_index]
        r_t_2, sa_t_2 = r_t_2[top_k_index], sa_t_2[top_k_index]
        
        # get final queries based on kmeans clustering
        temp_sa_t_1 = sa_t_1[:,:,:self.ds]
        temp_sa_t_2 = sa_t_2[:,:,:self.ds]
        
        temp_sa = np.concatenate([temp_sa_t_1.reshape(num_init_half, -1),  
                                  temp_sa_t_2.reshape(num_init_half, -1)], axis=1)
        
        max_len = self.capacity if self.buffer_full else self.buffer_index
        
        tot_sa_1 = self.buffer_seg1[:max_len, :, :self.ds]
        tot_sa_2 = self.buffer_seg2[:max_len, :, :self.ds]
        tot_sa = np.concatenate([tot_sa_1.reshape(max_len, -1),  
                                 tot_sa_2.reshape(max_len, -1)], axis=1)
        
        selected_index = self.KCenterGreedy(temp_sa, tot_sa, self.mb_size)
        
        r_t_1, sa_t_1 = r_t_1[selected_index], sa_t_1[selected_index]
        r_t_2, sa_t_2 = r_t_2[selected_index], sa_t_2[selected_index]

        # get labels
        sa_t_1, sa_t_2, r_t_1, r_t_2, labels = self.get_label(
            sa_t_1, sa_t_2, r_t_1, r_t_2)
        
        if len(labels) > 0:
            self.put_queries(sa_t_1, sa_t_2, labels)
        
        return len(labels)
    
    def kcenter_entropy_sampling(self):
        
        num_init = self.mb_size*self.large_batch
        num_init_half = int(num_init*0.5)
        
        # get queries
        sa_t_1, sa_t_2, r_t_1, r_t_2, _ = self.get_queries(
            mb_size=num_init)
        
        
        # get final queries based on uncertainty
        entropy, _ = self.get_entropy(sa_t_1, sa_t_2)
        top_k_index = (-entropy).argsort()[:num_init_half]
        r_t_1, sa_t_1 = r_t_1[top_k_index], sa_t_1[top_k_index]
        r_t_2, sa_t_2 = r_t_2[top_k_index], sa_t_2[top_k_index]
        
        # get final queries based on kmeans clustering
        temp_sa_t_1 = sa_t_1[:,:,:self.ds]
        temp_sa_t_2 = sa_t_2[:,:,:self.ds]
        
        temp_sa = np.concatenate([temp_sa_t_1.reshape(num_init_half, -1),  
                                  temp_sa_t_2.reshape(num_init_half, -1)], axis=1)
        
        max_len = self.capacity if self.buffer_full else self.buffer_index
        
        tot_sa_1 = self.buffer_seg1[:max_len, :, :self.ds]
        tot_sa_2 = self.buffer_seg2[:max_len, :, :self.ds]
        tot_sa = np.concatenate([tot_sa_1.reshape(max_len, -1),  
                                 tot_sa_2.reshape(max_len, -1)], axis=1)
        
        selected_index = self.KCenterGreedy(temp_sa, tot_sa, self.mb_size)
        
        r_t_1, sa_t_1 = r_t_1[selected_index], sa_t_1[selected_index]
        r_t_2, sa_t_2 = r_t_2[selected_index], sa_t_2[selected_index]

        # get labels
        sa_t_1, sa_t_2, r_t_1, r_t_2, labels = self.get_label(
            sa_t_1, sa_t_2, r_t_1, r_t_2)
        
        if len(labels) > 0:
            self.put_queries(sa_t_1, sa_t_2, labels)
        
        return len(labels)
    
    def uniform_sampling(self):
        max_len = len(self.inputs)
        if max_len < 2:
            return 0
        # get queries
        sa_t_1, sa_t_2, r_t_1, r_t_2, labels = self.get_queries(
            mb_size=self.mb_size)
        if sa_t_1 is None:
            return 0.0 # 数据不足，跳过本次训练
        # get_queries already generated the labels with the current
        # LABEL_MODE / TIE_MODE / LABEL_FLIP settings.
        if len(labels) > 0:
            self.put_queries(sa_t_1, sa_t_2, labels)
        
        return len(labels)
    
    def disagreement_sampling(self):
        
        # get queries
        sa_t_1, sa_t_2, r_t_1, r_t_2, labels_all = self.get_queries(
            mb_size=self.mb_size*self.large_batch)
        if sa_t_1 is None:
            return 0.0 # 数据不足，跳过本次训练
        # get final queries based on uncertainty
        _, disagree = self.get_rank_probability(sa_t_1, sa_t_2)
        top_k_index = (-disagree).argsort()[:self.mb_size]
        r_t_1, sa_t_1 = r_t_1[top_k_index], sa_t_1[top_k_index]
        r_t_2, sa_t_2 = r_t_2[top_k_index], sa_t_2[top_k_index]
        labels = labels_all[top_k_index]
        if len(labels) > 0:
            self.put_queries(sa_t_1, sa_t_2, labels)
        
        return len(labels)
    
    def entropy_sampling(self):
        
        # get queries
        sa_t_1, sa_t_2, r_t_1, r_t_2, labels_all =  self.get_queries(
            mb_size=self.mb_size*self.large_batch)
        if sa_t_1 is None:
            return 0.0 # 数据不足，跳过本次训练
        # get final queries based on uncertainty
        entropy, _ = self.get_entropy(sa_t_1, sa_t_2)
        
        top_k_index = (-entropy).argsort()[:self.mb_size]
        r_t_1, sa_t_1 = r_t_1[top_k_index], sa_t_1[top_k_index]
        r_t_2, sa_t_2 = r_t_2[top_k_index], sa_t_2[top_k_index]
        labels = labels_all[top_k_index]
        
        if len(labels) > 0:
            self.put_queries(sa_t_1, sa_t_2, labels)
        
        return len(labels)

    def debug_visualize_queries(sa_t_1, sa_t_2, labels, step_count=0):
        """
        可视化查看对比切片的详细信息
        sa_t_1/2: [Batch, Segment, Dim] 或 List of np.ndarray
        labels: [Batch]
        """
        import numpy as np
        
        # 随机选一个样本查看，而不是全看（全看会刷屏）
        idx = np.random.randint(0, len(sa_t_1))
        
        seg1 = np.asarray(sa_t_1[idx])
        seg2 = np.asarray(sa_t_2[idx])
        label = labels[idx]
        
        print("\n" + "="*50)
        print(f" DEBUG: Trajectory Pair Inspection (Step: {step_count}) ")
        print("="*50)
        
        # 打印基本维度信息
        print(f"Segment 1 Shape: {seg1.shape} | Mean Val: {seg1.mean():.4f}")
        print(f"Segment 2 Shape: {seg2.shape} | Mean Val: {seg2.mean():.4f}")
        
        # 解释标签含义
        # 假设 0 代表 1 赢，1 代表 2 赢
        winner_text = "Segment 1 (Left)" if label == 0 else "Segment 2 (Right)"
        if label == -1: winner_text = "TIE (Equal)"
        
        print(f">>> WINNER LABEL: {label} ({winner_text}) <<<")
        
        # 打印关键物理状态（假设你的 22维观察值前 3 维是位置或速度）
        # 你可以根据你的 ObservationSpec 修改这里的索引
        print("-" * 30)
        print("Sample State Values (First 3 dims of last step):")
        print(f"  Seg 1: {seg1[-1, :3]}")
        print(f"  Seg 2: {seg2[-1, :3]}")
        
        # 检查是否有全零数据
        if not np.any(seg1): print("!! WARNING: Segment 1 is all ZEROs !!")
        if not np.any(seg2): print("!! WARNING: Segment 2 is all ZEROs !!")
        
        print("="*50 + "\n")

    def train_reward(self, total_steps=0):
        ensemble_acc = np.array([0.0 for _ in range(self.de)])
        
        # 1. 获取定长数据
        # sa_t_1 shape: [Batch, Segment_Len, Dim]
        sa_t_1, sa_t_2, r_t_1, r_t_2, labels = self.get_queries(mb_size=self.train_batch_size, total_steps=total_steps)
        # if np.random.random() < 0.1: 
            # self.debug_visualize_queries(sa_t_1, sa_t_2, labels)
            # print("len(sa_t_1)", len(sa_t_1[0]))
            # print("len(sa_t_2)", len(sa_t_2[0]))
            # print("sum(r_t_1)", sum(r_t_1[0]))
            # print("sum(r_t_2)", sum(r_t_2[0]))
            # print("labels", labels[0])
            
        if sa_t_1 is None: return 0.0

        # 转为 Tensor
        sa_t_1 = torch.from_numpy(sa_t_1).float().to(device)
        sa_t_2 = torch.from_numpy(sa_t_2).float().to(device)
        labels_np = np.asarray(labels, dtype=np.float32)
        labels_tensor = torch.from_numpy(labels_np).to(device)
        # 0/1 -> one-hot; 0.5 -> [0.5, 0.5]. For 0/1 this is exactly CE.
        soft_target = torch.stack([1.0 - labels_tensor, labels_tensor], dim=1)
        hard_mask_np = (labels_np == 0.0) | (labels_np == 1.0)
        hard_mask = torch.from_numpy(hard_mask_np).to(device)
        self._last_n_hard = int(hard_mask_np.sum())
        # LA length-normalised BT: divide by source trajectory length, not K.
        L1_tensor = torch.as_tensor(
            self._la_L1, dtype=torch.float32, device=device
        ).unsqueeze(1)
        L2_tensor = torch.as_tensor(
            self._la_L2, dtype=torch.float32, device=device
        ).unsqueeze(1)
        
        self.opt.zero_grad()
        total_loss = 0.0
        
        for member in range(self.de):
            # A. 前向传播 (并行计算)
            # 输出 shape: [Batch, Segment_Len, 1]
            r_hat1 = self.r_hat_member(sa_t_1, member=member)
            r_hat2 = self.r_hat_member(sa_t_2, member=member)
            
            # B. LA length-normalised sum over time dimension
            r_sum_1 = r_hat1.sum(dim=1) / L1_tensor
            r_sum_2 = r_hat2.sum(dim=1) / L2_tensor
            
            # C. 拼接 Logits -> [Batch, 2]
            r_hat = torch.cat([r_sum_1, r_sum_2], dim=-1)

            # D. Soft-target CE (hard 0/1 reduces to the old CE)
            curr_loss = -(soft_target * F.log_softmax(r_hat, dim=1)).sum(dim=1).mean()
            total_loss += curr_loss

            # E. Acc: only hard labels have a correct side; skip soft ties.
            if hard_mask.any():
                predicted = torch.max(r_hat.data, 1)[1]
                correct = (
                    predicted[hard_mask] == labels_tensor[hard_mask].long()
                ).sum().item()
                ensemble_acc[member] += correct

        total_loss.backward()
        self.opt.step()

        denom = float(hard_mask_np.sum())
        if denom == 0:
            return 0.5
        return np.mean(ensemble_acc) / denom
    


    # def train_soft_reward(self):
    #     ensemble_losses = [[] for _ in range(self.de)]
    #     ensemble_acc = np.array([0 for _ in range(self.de)])
        
    #     max_len = self.capacity if self.buffer_full else self.buffer_index
    #     total_batch_index = []
    #     for _ in range(self.de):
    #         total_batch_index.append(np.random.permutation(max_len))
    #     # 四舍五入
    #     num_epochs = int(np.ceil(max_len/self.train_batch_size))
    #     list_debug_loss1, list_debug_loss2 = [], []
    #     total = 0
        
    #     for epoch in range(num_epochs):
    #         self.opt.zero_grad()
    #         loss = 0.0
            
    #         last_index = (epoch+1)*self.train_batch_size
    #         if last_index > max_len:
    #             last_index = max_len
                
    #         for member in range(self.de):
                
    #             # get random batch
    #             idxs = total_batch_index[member][epoch*self.train_batch_size:last_index]
    #             # sa_t_1 = self.buffer_seg1[idxs]
    #             # sa_t_2 = self.buffer_seg2[idxs]
    #             # labels = self.buffer_label[idxs]
    #             sa_t_1 = [self.buffer_seg1[i] for i in idxs]
    #             sa_t_2 = [self.buffer_seg2[i] for i in idxs]
    #             labels = [self.buffer_label[i] for i in idxs]
    #             labels = torch.from_numpy(labels.flatten()).long().to(device)
                
    #             if member == 0:
    #                 total += labels.size(0)
                
    #             # get logits
    #             r_hat1 = self.r_hat_member(sa_t_1, member=member)
    #             r_hat2 = self.r_hat_member(sa_t_2, member=member)
    #             r_hat1 = r_hat1.sum(axis=1)
    #             r_hat2 = r_hat2.sum(axis=1)
    #             r_hat = torch.cat([r_hat1, r_hat2], axis=-1)

    #             # compute loss
    #             uniform_index = labels == -1
    #             labels[uniform_index] = 0
    #             target_onehot = torch.zeros_like(r_hat).scatter(1, labels.unsqueeze(1), self.label_target)
    #             target_onehot += self.label_margin
    #             if sum(uniform_index) > 0:
    #                 target_onehot[uniform_index] = 0.5
    #             curr_loss = self.softXEnt_loss(r_hat, target_onehot)
    #             loss += curr_loss
    #             ensemble_losses[member].append(curr_loss.item())
                
    #             # compute acc
    #             _, predicted = torch.max(r_hat.data, 1)
    #             correct = (predicted == labels).sum().item()
    #             ensemble_acc[member] += correct
                
    #         loss.backward()
    #         self.opt.step()
        
    #     ensemble_acc = ensemble_acc / total
        
    #     return ensemble_acc
    
    def gen_net(self, in_size=1, out_size=1, H=128, n_layers=3, activation='tanh'):
        net = []
        for i in range(n_layers):
            net.append(nn.Linear(in_size, H))
            net.append(nn.LeakyReLU())
            in_size = H
        net.append(nn.Linear(in_size, out_size))
        if activation == 'tanh':
            net.append(nn.Tanh())
        elif activation == 'sig':
            net.append(nn.Sigmoid())
        elif activation == 'linear':
            # Paper: "a single unconstrained scalar value"
            net.append(nn.Identity())
        else:
            net.append(nn.ReLU())

        return net

    def KCenterGreedy(self, obs, full_obs, num_new_sample):
        selected_index = []
        current_index = list(range(obs.shape[0]))
        new_obs = obs
        new_full_obs = full_obs
        start_time = time.time()
        for count in range(num_new_sample):
            dist = self.compute_smallest_dist(new_obs, new_full_obs)
            max_index = torch.argmax(dist)
            max_index = max_index.item()
            
            if count == 0:
                selected_index.append(max_index)
            else:
                selected_index.append(current_index[max_index])
            current_index = current_index[0:max_index] + current_index[max_index+1:]
            
            new_obs = obs[current_index]
            new_full_obs = np.concatenate([
                full_obs, 
                obs[selected_index]], 
                axis=0)
        return selected_index

    def compute_smallest_dist(self, obs, full_obs):
        obs = torch.from_numpy(obs).float()
        full_obs = torch.from_numpy(full_obs).float()
        batch_size = 100
        with torch.no_grad():
            total_dists = []
            for full_idx in range(len(obs) // batch_size + 1):
                full_start = full_idx * batch_size
                if full_start < len(obs):
                    full_end = (full_idx + 1) * batch_size
                    dists = []
                    for idx in range(len(full_obs) // batch_size + 1):
                        start = idx * batch_size
                        if start < len(full_obs):
                            end = (idx + 1) * batch_size
                            dist = torch.norm(
                                obs[full_start:full_end, None, :].to(device) - full_obs[None, start:end, :].to(device), dim=-1, p=2
                            )
                            dists.append(dist)
                    dists = torch.cat(dists, dim=1)
                    small_dists = torch.torch.min(dists, dim=1).values
                    total_dists.append(small_dists)
                    
            total_dists = torch.cat(total_dists)
        return total_dists.unsqueeze(1)


class SimpleActor_R(nn.Module, Actor):
    MODEL_EXPORT_VERSION = 3  # Corresponds to ModelApiVersion.MLAgents2_0
    
    def __init__(
        self,
        observation_specs: List[ObservationSpec],
        network_settings: NetworkSettings,
        action_spec: ActionSpec,
        conditional_sigma: bool = False,
        tanh_squash: bool = False,
    ):
        super().__init__()
        self.action_spec = action_spec
        self.version_number = torch.nn.Parameter(
            torch.Tensor([self.MODEL_EXPORT_VERSION]), requires_grad=False
        )
        self.is_continuous_int_deprecated = torch.nn.Parameter(
            torch.Tensor([int(self.action_spec.is_continuous())]), requires_grad=False
        )
        self.continuous_act_size_vector = torch.nn.Parameter(
            torch.Tensor([int(self.action_spec.continuous_size)]), requires_grad=False
        )
        self.discrete_act_size_vector = torch.nn.Parameter(
            torch.Tensor([self.action_spec.discrete_branches]), requires_grad=False
        )
        self.act_size_vector_deprecated = torch.nn.Parameter(
            torch.Tensor(
                [
                    self.action_spec.continuous_size
                    + sum(self.action_spec.discrete_branches)
                ]
            ),
            requires_grad=False,
        )
        self.network_body = NetworkBody(observation_specs, network_settings)
        if network_settings.memory is not None:
            self.encoding_size = network_settings.memory.memory_size // 2
        else:
            self.encoding_size = network_settings.hidden_units
        self.memory_size_vector = torch.nn.Parameter(
            torch.Tensor([int(self.network_body.memory_size)]), requires_grad=False
        )

        self.action_model = ActionModel(
            self.encoding_size,
            action_spec,
            conditional_sigma=conditional_sigma,
            tanh_squash=tanh_squash,
            deterministic=network_settings.deterministic,
        )
        # cfg = Cfg()
        # self.reward_model = RewardModel(
        #     observation_specs,
        #     action_spec,
        #     network_settings,
        #     ensemble_size=Cfg.ENSEMBLE_SIZE.value,
        #     lr=Cfg.REWARD_LR.value,
        #     mb_size=Cfg.REWARD_BATCH.value, 
        #     size_segment=Cfg.SEGMENT.value,
        #     env_maker=None, 
        #     max_size=10000,
        #     activation=Cfg.ACTIVATION.value, 
        #     capacity=200000,
        #     large_batch=Cfg.LARGE_BATCH.value, 
        #     label_margin=Cfg.LABEL_MARGIN.value, 
        #     teacher_beta=Cfg.TEACHER_BETA.value, 
        #     teacher_gamma=Cfg.TEACHER_GAMMA.value, 
        #     teacher_eps_mistake=Cfg.TEACHER_EPS_MISTAKE.value, 
        #     teacher_eps_skip=Cfg.TEACHER_EPS_SKIP.value,
        #     teacher_eps_equal = Cfg.TEACHER_EPS_EQUAL.value,
        #     )
        self.reward_model = RewardModel(
            observation_specs,
            action_spec,
            network_settings,
            ensemble_size=Cfg.ENSEMBLE_SIZE.value,
            lr=Cfg.REWARD_LR.value,
            mb_size=Cfg.REWARD_BATCH.value, 
            size_segment=Cfg.SEGMENT.value,
            env_maker=None, 
            max_size=10000,
            activation=Cfg.ACTIVATION.value, 
            capacity=10000,
            large_batch=Cfg.LARGE_BATCH.value, 
            label_margin=Cfg.LABEL_MARGIN.value, 
            teacher_beta=Cfg.TEACHER_BETA.value, 
            teacher_gamma=Cfg.TEACHER_GAMMA.value, 
            teacher_eps_mistake=Cfg.TEACHER_EPS_MISTAKE.value, 
            teacher_eps_skip=Cfg.TEACHER_EPS_SKIP.value,
            teacher_eps_equal = Cfg.TEACHER_EPS_EQUAL.value,
            )

    @property
    def memory_size(self) -> int:
        return self.network_body.memory_size

    def update_normalization(self, buffer: AgentBuffer) -> None:
        self.network_body.update_normalization(buffer)

    def get_action_and_stats(
        self,
        inputs: List[torch.Tensor],
        masks: Optional[torch.Tensor] = None,
        memories: Optional[torch.Tensor] = None,
        sequence_length: int = 1,
    ) -> Tuple[AgentAction, Dict[str, Any], torch.Tensor]:

        encoding, memories = self.network_body(
            inputs, memories=memories, sequence_length=sequence_length
        )
        action, log_probs, entropies = self.action_model(encoding, masks)
        run_out = {}
        # This is the clipped action which is not saved to the buffer
        # but is exclusively sent to the environment.
        run_out["env_action"] = action.to_action_tuple(
            clip=self.action_model.clip_action
        )
        run_out["log_probs"] = log_probs
        run_out["entropy"] = entropies

        return action, run_out, memories

    def get_stats(
        self,
        inputs: List[torch.Tensor],
        actions: AgentAction,
        masks: Optional[torch.Tensor] = None,
        memories: Optional[torch.Tensor] = None,
        sequence_length: int = 1,
    ) -> Dict[str, Any]:
        encoding, actor_mem_outs = self.network_body(
            inputs, memories=memories, sequence_length=sequence_length
        )

        log_probs, entropies = self.action_model.evaluate(encoding, masks, actions)
        run_out = {}
        run_out["log_probs"] = log_probs
        run_out["entropy"] = entropies
        return run_out

    def get_action_dist(
        self,
        inputs: List[torch.Tensor],
        masks: Optional[torch.Tensor] = None,
        memories: Optional[torch.Tensor] = None,
        sequence_length: int = 1,
    ) -> Any:
        """Return the action distribution (used for the LA reference-policy KL).

        This is intentionally a thin wrapper around ActionModel._get_dists so
        the trainer can compute KL(pi_theta || pi_ref) at visited states.
        """
        encoding, _ = self.network_body(
            inputs, memories=memories, sequence_length=sequence_length
        )
        return self.action_model._get_dists(encoding, masks)

    def forward(
        self,
        inputs: List[torch.Tensor],
        masks: Optional[torch.Tensor] = None,
        memories: Optional[torch.Tensor] = None,
    ) -> Tuple[Union[int, torch.Tensor], ...]:
        """
        Note: This forward() method is required for exporting to ONNX. Don't modify the inputs and outputs.

        At this moment, torch.onnx.export() doesn't accept None as tensor to be exported,
        so the size of return tuple varies with action spec.
        """
        encoding, memories_out = self.network_body(
            inputs, memories=memories, sequence_length=1
        )

        (
            cont_action_out,
            disc_action_out,
            action_out_deprecated,
            deterministic_cont_action_out,
            deterministic_disc_action_out,
        ) = self.action_model.get_action_out(encoding, masks)
        export_out = [self.version_number, self.memory_size_vector]
        if self.action_spec.continuous_size > 0:
            export_out += [
                cont_action_out,
                self.continuous_act_size_vector,
                deterministic_cont_action_out,
            ]
        if self.action_spec.discrete_size > 0:
            export_out += [
                disc_action_out,
                self.discrete_act_size_vector,
                deterministic_disc_action_out,
            ]
        if self.network_body.memory_size > 0:
            export_out += [memories_out]
        return tuple(export_out)



class SharedActorCritic(SimpleActor_R, Critic):
    def __init__(
        self,
        observation_specs: List[ObservationSpec],
        network_settings: NetworkSettings,
        action_spec: ActionSpec,
        stream_names: List[str],
        conditional_sigma: bool = False,
        tanh_squash: bool = False,
    ):
        self.use_lstm = network_settings.memory is not None
        super().__init__(
            observation_specs,
            network_settings,
            action_spec,
            conditional_sigma,
            tanh_squash,
        )
        self.stream_names = stream_names
        self.value_heads = ValueHeads(stream_names, self.encoding_size)

    def critic_pass(
        self,
        inputs: List[torch.Tensor],
        memories: Optional[torch.Tensor] = None,
        sequence_length: int = 1,
    ) -> Tuple[Dict[str, torch.Tensor], torch.Tensor]:
        encoding, memories_out = self.network_body(
            inputs, memories=memories, sequence_length=sequence_length
        )
        return self.value_heads(encoding), memories_out


class GlobalSteps(nn.Module):
    def __init__(self):
        super().__init__()
        self.__global_step = nn.Parameter(
            torch.Tensor([0]).to(torch.int64), requires_grad=False
        )

    @property
    def current_step(self):
        return int(self.__global_step.item())

    @current_step.setter
    def current_step(self, value):
        self.__global_step[:] = value

    def increment(self, value):
        self.__global_step += value


class LearningRate(nn.Module):
    def __init__(self, lr):
        # Todo: add learning rate decay
        super().__init__()
        self.learning_rate = torch.Tensor([lr])

