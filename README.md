# 辅助喂食机器人密集奖励机制优化研究

## 📌 项目概述

本项目基于 [Assistive Gym](https://github.com/Healthcare-Robotics/assistive-gym) 框架，研究**密集奖励机制**在辅助喂食机器人任务中的性能提升。通过系统性实验对比稀疏奖励与密集奖励两种机制，发现密集奖励在充分训练后能显著提升任务成功率、轨迹平滑度和路径效率。

### 核心发现

**密集奖励机制展现出"先慢后快"的学习特性：**
- 早期训练（20K迭代）：稀疏奖励占优（成功率6% vs 2%）
- 充分训练（100K迭代）：密集奖励大幅超越（成功率22% vs 4%，提升450%）

---

## 🎯 研究亮点

### 1. 学习曲线对比

| 训练阶段 | 稀疏奖励成功率 | 密集奖励成功率 | 变化趋势 |
|---------|--------------|--------------|---------|
| **20K迭代** | 6% | 2% | 稀疏占优 ✓ |
| **100K迭代** | 4% ⬇️ | 22% ⬆️ | **密集逆转** 🚀 |
| **增长率** | -33% | **+1000%** | 密集胜出 |

**关键洞察：** 密集奖励虽然起步慢，但通过细粒度反馈学习到更优策略，而稀疏奖励容易陷入局部最优。

---

### 2. 多维度性能对比（100K迭代）

| 评估指标 | 稀疏奖励 | 密集奖励 | 提升幅度 |
|---------|---------|---------|---------|
| **任务成功率** | 4% | **22%** | **+450%** ⭐ |
| **平均奖励** | -6.64 | **786.61** | 显著提升 |
| **轨迹平滑度** | 0.0093 | **0.0095** | +2.2% |
| **路径效率** | 0.2488 | **0.2597** | +4.4% |
| **完成时间** | 2.39秒 | **2.12秒** | 快11% |
| **能源消耗** | 0.3886 | **0.3918** | 相近 |
| **食物掉落** | **0.20次** | 0.39次 | 需优化 |
| **碰撞次数** | 0.16次 | 0.28次 | 需优化 |

---

## 🔬 技术创新

### 密集奖励机制设计

在原始 Assistive Gym 框架基础上，我们实现了多维度密集奖励函数：

```python
# 核心奖励组成
reward = (
    action_weight * reward_action +           # 动作平滑度
    food_reward_weight * reward_food +        # 食物处理
    preferences_score                         # 人体偏好
)

# 实时评估指标
- 轨迹平滑度（通过加速度RMS计算）
- 路径效率（直线距离/实际距离）
- 能源消耗（关节角度变化平方和）
- 食物掉落和碰撞统计
- 任务完成时间
```

### 新增高级评估指标

相比原始框架，新增了以下实时跟踪指标：

1. **轨迹平滑度**：通过计算加速度均方根评估运动质量
2. **路径效率**：对比直线距离与实际移动距离
3. **能源消耗**：累计关节角度变化的能量模型
4. **安全性指标**：食物掉落次数、碰撞次数统计
5. **时间效率**：任务完成时间记录

---

## 📂 项目结构

```
AssistiveV1.0/
├── README.md                          # 本文件（项目说明）
├── feeding.py                         # 改进的喂食环境（核心贡献）
├── 123.py                            # 指标聚合脚本
├── 456.py                            # 训练性能可视化
├── 789.py                            # 稀疏vs密集对比分析
│
├── trained_models2w/                 # 稀疏奖励20K迭代模型
├── trained_models10w/                # 稀疏奖励100K迭代模型
├── trained_models50w/                # 稀疏奖励500K迭代模型
├── trained_models_dense_reward-new2w/   # 密集奖励20K模型
├── trained_models_dense_reward-new10w/  # 密集奖励100K模型
├── trained_models_dense_reward-new50w/  # 密集奖励500K模型
│
├── trained_models10w.txt             # 模型评估结果（50次测试）
├── trained_models_dense_reward-new10w.txt
├── ... (其他评估日志)
│
├── *.png                             # 性能对比可视化图表
│
└── assistive-gym/                    # 原始Assistive Gym框架
    ├── assistive_gym/
    │   ├── envs/
    │   │   ├── feeding.py           # 原始喂食环境
    │   │   ├── env.py               # 基础环境类
    │   │   └── ...
    │   ├── learn.py                 # PPO/SAC训练脚本
    │   └── ...
    ├── setup.py
    └── README.md                     # 原始框架文档
```

---

## 🚀 快速开始

### 环境要求

- Windows 10/11
- Python 3.6 或 3.7
- Git（已安装）
- PyBullet、OpenAI Gym、Ray[rllib]、NumPy、Matplotlib

---

### 方法一：完整安装（用于训练和复现实验）

#### 0. 前置准备（首次安装必须完成）

在开始之前，请先安装以下必需软件：

**1. 安装 Python 3.6.8**
- 下载地址：https://www.python.org/ftp/python/3.6.8/python-3.6.8-amd64.exe
- 安装时勾选 "Add Python to PATH"

**2. 安装 Git**
- 下载地址：https://git-scm.com/download/win
- 使用默认设置安装即可

**3. 安装 Microsoft Visual C++ 生成工具**
- 下载地址：https://www.microsoft.com/en-us/download/details.aspx?id=48159
- PyBullet 编译需要此工具

**4. 安装 Visual Studio 的 C++ 生成工具**
- 下载地址：https://visualstudio.microsoft.com/downloads/#build-tools-for-visual-studio-2019
- ⚠️ **重要**：安装过程中，点击 "C++ 生成工具" 复选框

> **说明**：这些是一次性安装，完成后可用于所有类似项目。

---

#### 1. 克隆项目

打开 PowerShell 或 CMD，执行：

```bash
git clone https://github.com/boerbute317/Assistive-feeding-dense-reward.git
cd Assistive-feeding-dense-reward
git submodule update --init --recursive
```

> **说明**：`git submodule` 命令会自动下载 Assistive Gym 框架

#### 2. 创建虚拟环境

```bash
python -m pip install --user virtualenv
python -m venv env
.\env\Scripts\Activate.ps1
pip install --upgrade pip
```

> **注意**：如果 PowerShell 提示权限错误，运行：`Set-ExecutionPolicy -ExecutionPolicy RemoteSigned -Scope CurrentUser`

#### 3. 安装依赖

```bash
cd assistive-gym
pip install -e .
cd ..
```

#### 4. 测试环境（可选）

```bash
cd assistive-gym
python test_env.py
```

如果看到环境窗口弹出，说明安装成功！

---

### 方法二：仅查看代码和结果（无需安装环境）

如果只想查看研究成果和代码：

```bash
git clone https://github.com/boerbute317/Assistive-feeding-dense-reward.git
cd Assistive-feeding-dense-reward
```

然后直接查看：
- `README.md` - 项目文档
- `feeding.py` - 改进的环境代码
- `*.png` - 性能对比图表
- `*.txt` - 评估结果日志
- `123.py`, `456.py`, `789.py` - 数据分析脚本

---

### ⚠️ 重要：关于训练模型文件

**模型文件未包含在仓库中**（因为体积太大，~200MB+）

如果需要预训练模型：

**选项1：自己训练新模型（推荐）**

```bash
# 1. 将改进的feeding.py复制到框架中
copy feeding.py assistive-gym\assistive_gym\envs\feeding.py

# 2. 开始训练（约需要几小时）
cd assistive-gym
python assistive_gym/learn.py --env FeedingSawyer-v1 --algo ppo --train --train-timesteps 100000 --save-dir ../trained_models_custom
```

**选项2：联系获取预训练模型**

如需下载预训练模型权重文件，请：
- 提交 Issue：https://github.com/boerbute317/Assistive-feeding-dense-reward/issues
- 说明需要哪个版本（2w/10w/50w 迭代）

---

### 🎨 可视化结果

如果您有模型评估日志（`*.txt`文件），可以重新生成图表：

```bash
# 生成性能对比图
python 789.py

# 生成训练趋势图
python 456.py

# 计算平均指标（需要修改脚本中的日志路径）
python 123.py
```

---

### 🔧 评估已有模型（如果有模型文件）

```bash
cd assistive-gym
python assistive_gym/learn.py --env FeedingSawyer-v1 --algo ppo --evaluate --load-policy-path ../trained_models_dense_reward-new10w --eval-episodes 50 --verbose
```

---

### 📌 常见问题

**Q1: PowerShell 无法运行脚本？**
```bash
Set-ExecutionPolicy -ExecutionPolicy RemoteSigned -Scope CurrentUser
```

**Q2: 找不到 Python 命令？**
- 使用 `python` 或 `py` 命令
- 确保已安装 Python 3.6-3.7

**Q3: 子模块下载失败？**
```bash
# 手动下载 assistive-gym
cd assistive-gym
git clone https://github.com/Healthcare-Robotics/assistive-gym.git .
```

**Q4: 模型文件在哪里？**
- 模型文件未上传到GitHub（太大）
- 可以自己训练或联系作者获取

---

## 📊 实验设置

### 训练配置

- **算法**: Proximal Policy Optimization (PPO)
- **机器人**: Sawyer (7-DOF manipulator)
- **环境**: FeedingSawyer-v1
- **训练迭代数**: 20K, 100K, 500K
- **评估次数**: 每个模型50次独立测试

### 对比实验

| 实验组 | 奖励类型 | 迭代次数 | 模型目录 |
|-------|---------|---------|---------|
| 组1 | 稀疏 | 20K | `trained_models2w` |
| 组2 | 稀疏 | 100K | `trained_models10w` |
| 组3 | 稀疏 | 500K | `trained_models50w` |
| 组4 | **密集** | 20K | `trained_models_dense_reward-new2w` |
| 组5 | **密集** | 100K | `trained_models_dense_reward-new10w` |
| 组6 | **密集** | 500K | `trained_models_dense_reward-new50w` |

---

## 💡 为什么密集奖励后期更优？

### 稀疏奖励的局限

```python
# 稀疏奖励：只在成功/失败时给信号
if food_in_mouth:
    reward = +20  # 成功
elif food_dropped:
    reward = -5   # 失败
else:
    reward = 0    # 无指导 ❌
```

**问题：**
- ✅ 早期容易通过随机探索获得"侥幸成功"
- ❌ 无法理解为什么成功，难以复现
- ❌ 缺乏细粒度反馈，陷入局部最优

### 密集奖励的优势

```python
# 密集奖励：每一步都提供多维度反馈
reward = (
    -|action|                    # 学习平滑控制
    + distance_improvement       # 学习接近目标
    + path_efficiency           # 学习高效路径
    + safety_bonus              # 学习安全操作
    + final_success             # 最终成功奖励
)
```

**优势：**
- ❌ 早期信号复杂，需要更多探索
- ✅ 每步都学习有用的子技能
- ✅ 后期整合所有技能，达到更优策略
- ✅ 更好的样本效率和泛化能力

---

## 📈 可视化结果

项目包含以下对比图表：

1. **`dense_vs_sparse_reward_models_comparison.png`**  
   6子图布局，对比奖励、成功率、力控制、平滑度、食物处理、效率指标

2. **`dense_vs_sparse_detailed_metrics.png`**  
   9子图布局，更详细的单指标对比

3. **`training_performance_metrics.png`**  
   训练过程中各指标的变化趋势

4. **`training_performance_metrics_with_std.png`**  
   带标准差的性能指标图

---

## 🔗 原始框架引用

本项目基于 **Assistive Gym v1.0** 框架进行研究：

- **GitHub**: https://github.com/Healthcare-Robotics/assistive-gym
- **论文**: Erickson et al., "Assistive Gym: A Physics Simulation Framework for Assistive Robotics", ICRA 2020
- **论文链接**: https://arxiv.org/pdf/1910.04700.pdf

### 引用格式

如果您使用本项目的研究成果，请同时引用原始框架：

```bibtex
@article{erickson2020assistivegym,
  title={Assistive Gym: A Physics Simulation Framework for Assistive Robotics},
  author={Erickson, Zackory and Gangaram, Vamsee and Kapusta, Ariel and Liu, C. Karen and Kemp, Charles C.},
  journal={IEEE International Conference on Robotics and Automation (ICRA)},
  year={2020}
}
```

---

## 🎓 研究贡献

### 核心贡献

1. **密集奖励机制设计**  
   为辅助喂食任务设计了多维度密集奖励函数，包含平滑度、效率、安全性等细粒度反馈

2. **学习动态分析**  
   首次系统性地对比了稀疏与密集奖励在不同训练阶段的性能差异，揭示"先慢后快"特性

3. **高级评估体系**  
   扩展了原始框架的评估指标，增加轨迹平滑度、路径效率、能源消耗等实时跟踪

4. **实验验证**  
   通过300次独立测试（6组模型×50次）验证了密集奖励的长期优势

### 实际意义

- **辅助机器人安全性**: 通过学习平滑轨迹和力控制，降低对使用者的风险
- **任务效率**: 更快的完成时间和更高的成功率
- **训练策略**: 为复杂辅助任务提供奖励设计参考

---

## 📝 文件说明

### 核心代码

- **`feeding.py`**: 改进的喂食环境实现（主要贡献）
  - 新增轨迹跟踪
  - 多维度奖励计算
  - 实时评估指标输出

### 分析脚本

- **`123.py`**: 从日志文件提取并计算平均指标
- **`456.py`**: 生成训练性能可视化图表
- **`789.py`**: 生成稀疏vs密集对比图表

### 训练日志

- **`trained_models*.txt`**: 包含50次测试的详细评估数据
  - 每次测试的奖励、力、成功率
  - 高级指标：平滑度、效率、安全性
  - 统计摘要：均值和标准差

---

## 🔧 自定义训练

### 训练新模型

**使用密集奖励训练（需要先将改进的`feeding.py`替换到框架中）：**

```bash
cd assistive-gym
python assistive_gym/learn.py \
    --env FeedingSawyer-v1 \
    --algo ppo \
    --train \
    --train-timesteps 100000 \
    --save-dir ../trained_models_custom \
    --seed 42
```

### 修改奖励权重

编辑 `assistive-gym/assistive_gym/config.ini`:

```ini
[feeding]
action_weight = 0.01
food_reward_weight = 1.0
```

---



## 🙏 致谢

感谢 Georgia Tech Healthcare Robotics Lab 开发的 Assistive Gym 框架，为本研究提供了坚实的基础。

---

**最后更新**: 2025年12月31日

