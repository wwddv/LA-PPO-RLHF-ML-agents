from mlagents.torch_utils import torch
from typing import List
import math

from mlagents.trainers.torch_entities.layers import (
    linear_layer,
    Swish,
    Initialization,
    LayerNorm,
)

'''
以上代码定义了一个条件编码器（ConditionalEncoder）的神经网络模块，它是一个全连接网络，其中某些权重是由目标条件生成的。这个模块使用了HyperNetwork模块来生成网络的权重。该编码器的设计使用了一种称为条件层（conditional layer）的特殊层，只有最后的“num_conditional_layers”层使用HyperNetworks生成，其他层则使用常规参数。条件编码器的输入包括输入张量和目标张量。具体来说，输入张量是输入的数据，而目标张量是一个表示所需输出的目标信息的张量。

构造函数的参数包括：

input_size：输入数据的特征数（输入张量的大小）
goal_size：目标张量的特征数
hidden_size：编码器的隐藏层神经元数量
num_layers：编码器的总层数（包括常规层和HyperNetwork生成的层）
num_conditional_layers：HyperNetwork生成的层数
kernel_init：权重的初始化方式
kernel_gain：权重的缩放比例
__init__ 方法中，根据给定的参数，循环创建编码器的层，如果是最后的 num_conditional_layers 层，则使用 HyperNetwork 模块来生成权重，
否则，使用 linear_layer 函数生成层。所有的层都会接一个 Swish 激活函数。创建完成后，将它们封装在一个 torch.nn.ModuleList 容器中。

forward 方法中，循环编码器的每个层，如果当前层是 HyperNetwork 类型，则调用它的 __call__ 方法生成新的权重，否则，调用当前层的 __call__ 方法计算输出。
最后，返回计算结果。
'''
class ConditionalEncoder(torch.nn.Module):
    def __init__(
        self,
        input_size: int,
        goal_size: int,
        hidden_size: int,
        num_layers: int,
        num_conditional_layers: int,
        kernel_init: Initialization = Initialization.KaimingHeNormal,
        kernel_gain: float = 1.0,
    ):

        super().__init__()
        layers: List[torch.nn.Module] = []
        prev_size = input_size
        for i in range(num_layers):
            if num_layers - i <= num_conditional_layers:
                # This means layer i is a conditional layer since the conditional
                # leyers are the last num_conditional_layers
                layers.append(
                    HyperNetwork(prev_size, hidden_size, goal_size, hidden_size, 2)
                )
            else:
                layers.append(
                    linear_layer(
                        prev_size,
                        hidden_size,
                        kernel_init=kernel_init,
                        kernel_gain=kernel_gain,
                    )
                )
            layers.append(Swish())
            prev_size = hidden_size
        self.layers = torch.nn.ModuleList(layers)

    def forward(
        self, input_tensor: torch.Tensor, goal_tensor: torch.Tensor
    ) -> torch.Tensor:  # type: ignore
        activation = input_tensor
        for layer in self.layers:
            if isinstance(layer, HyperNetwork):
                activation = layer(activation, goal_tensor)
            else:
                activation = layer(activation)
        return activation


class HyperNetwork(torch.nn.Module):
    '''
    定义了一个 HyperNetwork 类，继承自 torch.nn.Module，并初始化了 input_size、output_size 等实例属性。
    '''
    def __init__(
        self, input_size, output_size, hyper_input_size, layer_size, num_layers
    ):
        """
        Hyper Network module. This module will use the hyper_input tensor to generate
        the weights of the main network. The main network is a single fully connected
        layer.
        :param input_size: The size of the input of the main network
        :param output_size: The size of the output of the main network
        :param hyper_input_size: The size of the input of the hypernetwork that will
        generate the main network.
        :param layer_size: The number of hidden units in the layers of the hypernetwork
        :param num_layers: The number of layers of the hypernetwork
        """
        super().__init__()
        self.input_size = input_size
        self.output_size = output_size
        '''
        定义了一个由线性层和 Swish 激活函数构成的层序列，并将其保存在列表 layers 中。其中，线性层的输入大小为 layer_in_size，
        输出大小为 layer_size，权重和偏置的初始化方法分别为 KaimingHeNormal 和 Zero。
        '''
        layer_in_size = hyper_input_size
        layers = []
        for _ in range(num_layers):
            layers.append(
                linear_layer(
                    layer_in_size,
                    layer_size,
                    kernel_init=Initialization.KaimingHeNormal,
                    kernel_gain=1.0,
                    bias_init=Initialization.Zero,
                )
            )
            layers.append(Swish())
            layer_in_size = layer_size
        '''
        定义了一个线性层，输入大小为 layer_size，输出大小为 input_size * output_size，权重和偏置的初始化方法分别为 KaimingHeNormal 和 Zero。
        '''        
        flat_output = linear_layer(
            layer_size,
            input_size * output_size,
            kernel_init=Initialization.KaimingHeNormal,
            kernel_gain=0.1,
            bias_init=Initialization.Zero,
        )
        '''
        重新初始化上面定义的线性层的权重，使其服从均匀分布。
        '''
        # Re-initializing the weights of the last layer of the hypernetwork
        bound = math.sqrt(1 / (layer_size * self.input_size))
        flat_output.weight.data.uniform_(-bound, bound)
        '''
        将定义的层序列和上面初始化的线性层连接在一起，构成一个 torch.nn.Sequential 对象，并将其保存在实例属性 hypernet 中。
        同时，创建一个用于生成主网络偏置的可训练张量，并将其保存在实例属性 bias 中。
        '''
        self.hypernet = torch.nn.Sequential(*layers, LayerNorm(), flat_output)

        # The hypernetwork will not generate the bias of the main network layer
        self.bias = torch.nn.Parameter(torch.zeros(output_size))
        '''
        定义了 forward 方法，实现了前向传播操作。给定输入激活 input_activation 和超网络输入 hyper_input，
        首先通过超网络 self.hypernet 生成主网络的权重。
        然后，将这些权重变形为大小为 (batch_size, input_size, output_size) 的张量，
        并将其与输入激活张量 input_activation 进行批矩阵乘法操作，最终加上偏置项
        '''
    def forward(self, input_activation, hyper_input):
        output_weights = self.hypernet(hyper_input)

        output_weights = output_weights.view(-1, self.input_size, self.output_size)

        result = (
            torch.bmm(input_activation.unsqueeze(1), output_weights).squeeze(1)
            + self.bias
        )
        return result
