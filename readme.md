# LA-RLHF (paper-alignv4c)

基于 Unity ML-Agents 0.30.0 修改的 LA-RLHF 训练代码，包含 PPO 策略训练、学习奖励模型和偏好标签处理，以及 SAC / PEBBLE 训练器与配置。

本仓库提供 Python 训练端代码和通信依赖，不包含仿真程序、训练日志、模型权重或实验结果。运行训练前需要自行准备兼容的环境可执行文件。

## 工程结构

```text
.
├── learn.py                    # 推荐的训练入口，包含随机种子初始化
├── trainer_config_LA.yaml      # LA-RLHF / PPO 训练配置
├── trainer_config_pebble.yaml  # PEBBLE 训练配置
├── trainer_config_sac.yaml     # SAC 训练配置
├── mlagents/                   # 修改后的训练器、策略和奖励模型
├── mlagents_envs/              # 训练端所需的 Python 通信依赖
├── requirements.txt            # Python 运行依赖
├── setup.py                    # 本地安装与默认训练器插件注册
├── THIRD_PARTY_LICENSES/       # 上游许可文本
└── readme.md
```

核心代码位置：

- `mlagents/trainers/ppo/trainer.py`：PPO 训练及参考策略 KL 项。
- `mlagents/trainers/ppo/optimizer_torch.py`：PPO 优化器。
- `mlagents/trainers/torch_entities/networks_R.py`：奖励网络、偏好标签和奖励学习参数 `Cfg`。
- `mlagents/trainers/trainer/on_policy_trainer_PEBBLE.py`：LA 配置实际使用的 on-policy 训练流程。

## 安装

使用独立的 Python 3.9 或 3.10 环境。NumPy 和 Protobuf 沿用原工程的 `1.23.5` 与 `3.20.3` 固定版本；旧训练框架依赖 `distutils` 和 `pkg_resources`，不适合直接使用 Python 3.12 或更新版本。

奖励模型当前固定使用 `cuda`，训练需要可用的 NVIDIA GPU 及与其兼容的 CUDA 版 PyTorch。`requirements.txt` 中的 PyTorch 最低版本声明并不保证所安装的构建支持你的 GPU；请先在独立环境中配置合适的 CUDA 版 PyTorch。

在仓库根目录执行：

```powershell
python -m pip install "setuptools==59.5.0"
python -m pip install -r requirements.txt
python -m pip install --no-deps --no-build-isolation -e .
python -c "import torch; print(torch.__version__); print('CUDA available:', torch.cuda.is_available())"
python learn.py --help
```

确认 `CUDA available: True` 后再开始训练。请使用本仓库内的 `mlagents` / `mlagents_envs` 源码；本地安装会注册默认训练器与统计输出插件。

## 启动训练

以下命令均在仓库根目录运行。将 `PATH_TO_ENV_EXECUTABLE` 替换成你已有的环境程序路径；配置中的 behavior 名称必须与该程序一致，当前配置使用 `AttackBalloon`。

LA-RLHF：

```powershell
python learn.py trainer_config_LA.yaml --env "PATH_TO_ENV_EXECUTABLE" --run-id la_seed0 --seed 0 --results-dir results
```

该入口会初始化 Python、NumPy 和 PyTorch 的随机种子；指定种子不意味着所有硬件及运行条件下都能得到完全一致的结果。

其他训练器配置：

```powershell
python learn.py trainer_config_sac.yaml --env "PATH_TO_ENV_EXECUTABLE" --run-id sac_seed0 --seed 0 --results-dir results
python learn.py trainer_config_pebble.yaml --env "PATH_TO_ENV_EXECUTABLE" --run-id pebble_seed0 --seed 0 --results-dir results
```

这些命令切换训练器配置，但仍使用本仓库修改后的共用模块；本仓库未对它们给出独立的基线复现保证。

从已有结果恢复时，沿用原配置、`--run-id`、`--seed` 和结果目录，并添加 `--resume`。训练结果默认写入 `results/<run-id>/`。查看 TensorBoard：

```powershell
tensorboard --logdir results
```

## LA 参数

PPO 的批大小、学习率、网络结构和训练步数位于 `trainer_config_LA.yaml`。奖励学习参数还定义在 `mlagents/trainers/torch_entities/networks_R.py` 的 `Cfg` 中，并非全部由 YAML 控制。

下列环境变量必须在启动 Python **之前**设置；默认值按当前代码列出：

| 变量 | 默认值 | 用途 |
| --- | --- | --- |
| `LA_RM_ACTIVATION` | `linear` | 奖励网络输出激活，可选 `tanh` |
| `LA_SEGMENT_MODE` | `paper` | 片段采样模式，可选 `legacy` |
| `LA_LABEL_MODE` | `normalized` | 标签比较使用长度归一化分数，可选 `raw` |
| `LA_TIE_MODE` | `soft` | 平局标签处理，可选 `skip` / `random` |
| `LA_TIE_LONGER_P` | `0.5` | 平局时偏好较长来源轨迹的概率 |
| `LA_LABEL_FLIP` | `0.1` | 硬标签翻转概率 |
| `LA_ENSEMBLE_SIZE` | `3` | 奖励网络集成数量 |
| `LA_TIE_RAW` | `1` | 将原始片段回报和相等也判为平局；`0` 仅按归一化分数判断 |
| `LA_KL_BETA` | `0.0` | 参考策略 KL 项系数 |

例如，在 PowerShell 中将奖励网络数量设为 1：

```powershell
$env:LA_ENSEMBLE_SIZE = "1"
python learn.py trainer_config_LA.yaml --env "PATH_TO_ENV_EXECUTABLE" --run-id la_single_seed0 --seed 0
```

版本名中的 `paper-align` 不表示默认参数已经构成完整的论文复现设置。请结合实验设定检查 YAML、`Cfg` 与环境变量，并随实验记录这些设置。

## 验证范围

发布整理仅调整目录和安装元数据，保留训练算法与配置内容。训练入口和配置解析经过本机现有 Python 环境的检查；未在全新环境中完成依赖安装验证，也未运行完整训练。

## 第三方代码

`mlagents/` 和 `mlagents_envs/` 基于 Unity Technologies 的 ML-Agents Toolkit，并含本项目修改。上游 Apache-2.0 许可文本及版权声明见 [THIRD_PARTY_LICENSES/ML-Agents.txt](THIRD_PARTY_LICENSES/ML-Agents.txt)。该文件说明上游代码许可，不替本项目新增代码另行指定许可。
