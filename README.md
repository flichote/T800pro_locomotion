# T800 Pro Locomotion — Isaac Lab 强化学习训练项目

基于 [NVIDIA Isaac Lab](https://github.com/isaac-sim/IsaacLab)（`v2.3.2` / Isaac Sim 5.0）实现 **众擎（ENGINEAI）T800 Pro** 人形机器人的速度跟踪 locomotion 强化学习训练环境。模型、关节命名、电机限位与 PD 参数均对齐众擎官方开源仓库，开箱即用，支持平地与崎岖地形训练、RSL-RL PPO 训练、策略评估以及 TorchScript / ONNX 导出。

> **安全提示**：T800 Pro 为约 85.3 kg、腿部峰值扭矩 450 N·m 的全尺寸人形机器人。仿真训练得到的策略**不可直接上真机**，必须经过 Sim2Sim 验证、限幅/急停保护与逐级真机调试。

---

## 1. 参考资料与致谢

| 资源 | 用途 |
| --- | --- |
| [NVIDIA Isaac Lab](https://github.com/isaac-sim/IsaacLab)（BSD-3-Clause） | `manager_based/locomotion/velocity` 任务框架、RSL-RL 训练与导出流程 |
| [ENGINEAI 机器人描述仓库](https://github.com/engineai-robotics/engineai_robotics_description) | T800 Pro 官方 URDF / USD / mesh（`t800pro/t800pro_25dof`、`t800pro/t800pro_43dof`） |
| [ENGINEAI RL Lab](https://github.com/engineai-robotics/engineai_rl_lab) | T800 关节电机参数、PD 增益、奖励权重与站立姿态参考 |
| [众擎 T800 官方规格文档](https://www.engineai.com.cn/open/docs/t800/05/02?entry=docs) | 自由度、速度、坡度与扭矩等硬件包络 |

### T800 Pro 关键硬件参数

| 参数 | 数值 |
| --- | --- |
| 带电重量 | 约 85.3 kg |
| 身高 / 腿长（大腿+小腿） | 173 cm / 91 cm |
| 总自由度 | 29 本体 + 14 灵巧手（43 DOF）；25 DOF 版本固定手腕与手指 |
| 腿部自由度 | 单腿 6（髋 3 + 膝 1 + 踝 2） |
| 行走速度 | 前进 0~1.5 m/s，后退 0~0.8 m/s，侧移 0~0.5 m/s |
| 转向速度 | 0~20°/s（≈0.35 rad/s） |
| 腿关节最大峰值扭矩 | 450 N·m（仿真中使用 URDF 逐关节 effort 限位：415 / 370 / 222 / 160 / 52 N·m） |
| 板载算力 | NVIDIA Jetson AGX Orin 64 GB + NeZha 基础算力模组 |

---

## 2. 项目结构

```text
t800pro-locomotion/
├── README.md
├── LICENSE
├── pyproject.toml                      # pytest / ruff 配置
├── scripts/
│   ├── fetch_assets.py                 # 拉取众擎官方 USD/URDF 并生成 SHA256 清单
│   ├── convert_urdf_to_usd.py          # 43DOF URDF -> USD（调用 Isaac Lab 转换器）
│   ├── verify_config.py                # 不依赖 Isaac Sim 的静态配置校验
│   ├── cli_args.py                     # RSL-RL CLI 参数
│   ├── train.py                        # RSL-RL PPO 训练入口
│   └── play.py                         # 策略评估 + policy.pt / policy.onnx 导出
├── source/t800pro_locomotion/
│   ├── config/extension.toml           # Isaac Lab 扩展描述
│   ├── setup.py
│   └── t800pro_locomotion/
│       ├── assets/
│       │   ├── joint_spec.py           # 纯 Python 关节/镜像/动作缩放/PD 常量
│       │   ├── vram_profile.py         # 16 GB 显存资源预设（环境数/PhysX/地形/PPO）
│       │   └── t800pro.py              # ArticulationCfg（25DOF / 43DOF）
│       └── tasks/locomotion/velocity/
│           ├── __init__.py             # Gym 任务注册
│           ├── velocity_env_cfg.py     # 通用场景、命令、观测、事件、奖励、终止
│           ├── mdp/rewards.py          # 左右对称性奖励
│           └── config/t800pro/
│               ├── flat_env_cfg.py     # 平地训练 / 评估配置
│               ├── rough_env_cfg.py    # 崎岖地形训练 / 评估配置
│               └── agents/rsl_rl_ppo_cfg.py
└── tests/test_joint_spec.py            # 无 Isaac Sim 依赖的单元测试
```

> 官方资产（约 80 MB+）不入库，通过 `scripts/fetch_assets.py` 下载至 `assets/t800pro/`，已在 `.gitignore` 中排除。

---

## 3. 环境安装

要求：Ubuntu 22.04 / Python 3.11 / NVIDIA GPU。**默认配置已针对 RTX 4090 Laptop（16 GB 显存）调优**，无需额外改参数；24 GB 及以上显卡可适当提高并行环境数（见第 4 节）。

```bash
# 1) 安装 Isaac Lab v2.3.2（详见官方安装指南）
git clone https://github.com/isaac-sim/IsaacLab.git
cd IsaacLab
git checkout v2.3.2
./isaaclab.sh --install        # 会自动安装 Isaac Sim 5.0 与 rsl-rl-lib
cd ..

# 2) 克隆本项目并安装为 Isaac Lab 扩展
git clone https://github.com/<your-account>/t800pro-locomotion.git
cd t800pro-locomotion
# 激活 Isaac Lab 环境后（例如 conda activate env_isaaclab）：
pip install -e source/t800pro_locomotion

# 3) 下载众擎官方 T800 Pro 模型资产
python scripts/fetch_assets.py --variant 25dof      # 含官方 USD，推荐
# 如需完整 43DOF（仅 URDF）：
python scripts/fetch_assets.py --variant 43dof --ref master
export ISAACLAB_PATH=/path/to/IsaacLab
python scripts/convert_urdf_to_usd.py --variant 43dof --headless

# 4) 静态自检（无需启动 Isaac Sim）
python scripts/verify_config.py
pytest -q
```

---

## 4. 训练与评估

```bash
# 查看已注册任务
python <IsaacLab>/scripts/environments/list_envs.py | grep T800Pro

# 平地速度跟踪训练（16 GB 默认：1024 个并行环境，务必使用 --headless 省显存）
python scripts/train.py \
  --task Isaac-Velocity-Flat-T800Pro-v0 \
  --headless --max_iterations 3000

# 崎岖地形 + 地形课程训练（课程从平地 checkpoint 续训效果更好）
python scripts/train.py \
  --task Isaac-Velocity-Rough-T800Pro-v0 \
  --headless \
  --resume --load_run <flat_run_dir> --checkpoint model_3000.pt

# 评估并导出策略（policy.pt 与 policy.onnx 位于日志目录的 exported/，默认 16 个环境）
python scripts/play.py \
  --task Isaac-Velocity-Flat-T800Pro-Play-v0 \
  --headless \
  --load_run <run_dir> --checkpoint model_3000.pt

# 可视化回放 / 录制视频（去掉 --headless，可用 --num_envs 1 进一步省显存）
python scripts/play.py --task Isaac-Velocity-Flat-T800Pro-Play-v0 --num_envs 1 --video
```

日志与模型保存在 `logs/rsl_rl/t800pro_flat/<timestamp>/`；可用 TensorBoard 查看曲线：

```bash
tensorboard --logdir logs/rsl_rl
```

### 16 GB 显存调优说明（RTX 4090 Laptop）

所有显存相关参数集中在 `assets/vram_profile.py`（纯 Python，可离线校验），默认取值如下：

| 项目 | 原 24 GB 配置 | 16 GB 默认 | 说明 |
| --- | --- | --- | --- |
| 并行训练环境 | 4096 | **1024** | 关节状态、接触传感器、观测与 PPO 样本缓存均线性下降；最大显存项 |
| 评估环境 | 50 | **16** | 评估/导出阶段留出余量 |
| 崎岖地形子块 | 10×20 = 200 | **6×8 = 48** | 保留 6 级课程，地形网格显存约降 76% |
| 高度扫描射线 | 0.1 m → 16×10 = 160 | **0.2 m → 8×5 = 40** | 射线缓冲和观测维度同步降 75% |
| PhysX GPU 缓冲 | 默认最大 `2**25` 聚合对 | **逐项封顶 ≤ `2**21`** | 避免 PhysX 预申请数 GB 锁页/GPU 内存 |
| PPO 网络隐层 | `[512, 256, 128]` | **`[256, 128, 64]`** | rollout 24 步 × 1024 环境，训练更轻量 |
| 策略观测维度 | 87（平地）/ 247（崎岖） | **87（平地）/ 127（崎岖）** | 崎岖地形含 40 维高度扫描 |

显存调整建议：

- **首次运行报 OOM**：依次尝试 `--num_envs 768`、`512`，并保持 `--headless`；笔记本上建议关闭浏览器/其他 GPU 程序。
- **训练稳定后想提速**：显存允许时试 `--num_envs 2048`；若 PhysX 报 `buffer overflow`，说明 `PHYSX_GPU_BUFFERS` 偏小，可按比例调大 `gpu_max_rigid_patch_count` / `gpu_found_lost_aggregate_pairs_capacity`。
- **24 GB 及以上显卡**：把 `vram_profile.py` 中 `NUM_ENVS_TRAIN` 改回 4096、`HEIGHT_SCANNER_RESOLUTION` 改回 0.1、`ACTOR_HIDDEN_DIMS` 改回 `[512, 256, 128]` 即可恢复大规模训练。

### 已注册任务

| Task ID | 场景 | 用途 |
| --- | --- | --- |
| `Isaac-Velocity-Flat-T800Pro-v0` | 平面 | 平地训练 |
| `Isaac-Velocity-Flat-T800Pro-Play-v0` | 平面 | 固定命令评估 / 导出 |
| `Isaac-Velocity-Rough-T800Pro-v0` | 程序化崎岖地形 + 课程 | 鲁棒性训练 |
| `Isaac-Velocity-Rough-T800Pro-Play-v0` | 崎岖地形 | 评估 / 导出 |

---

## 5. MDP 设计

### 观测与动作

- **动作维度：25**（关节位置增量，单位 rad；经 `scale` 缩放后叠加到官方站立默认关节角）
  - 顺序固定为 `T800PRO_25DOF_JOINT_NAMES`，与官方 URDF 一致：`J00_HIP_PITCH_L ... J17_ELBOW_YAW_L, J27_SHOULDER_PITCH_R ... J31_ELBOW_YAW_R, J41_HEAD_PITCH, J42_HEAD_YAW`。
  - 动作缩放：髋俯仰/膝/踝俯仰 0.5；髋滚转/偏航、踝滚转、躯干、肩俯仰/滚转、肘俯仰 0.2；肩偏航、肘偏航、头部 0.05。
- **策略观测：87 维（平地）/ 127 维（崎岖）** = 基座线速度(3) + 角速度(3) + 重力投影(3) + 速度命令(3) + 关节位置相对量(25) + 关节速度(25) + 上一步动作(25)；崎岖地形额外拼接 8×5 = 40 维 2D 高度扫描图（0.2 m 分辨率，16 GB 预设）。
- **Critic 观测**：与策略同结构但无噪声，构成非对称 Actor-Critic。
- **控制频率**：仿真步长 0.005 s，`decimation = 4` → 策略频率 200 Hz。

### 执行器与域随机化

- 使用 `ImplicitActuatorCfg`，刚度/阻尼/电枢/摩擦参数参考 ENGINEAI 原生 SDK 的 T800 运控配置（如髋俯仰/膝 `Kp=180, Kd=5`，踝 `Kp=40, Kd=0.3`）。
- 域随机化：地面静/动摩擦、躯干附加质量（−3~+5 kg）、质心偏移、观测噪声、随机推力、随机初始姿态与偏航角。

### 奖励项

| 类别 | 奖励项 | 说明 |
| --- | --- | --- |
| 任务 | `track_lin_vel_xy_exp` / `track_ang_vel_z_exp` | 体坐标系平面速度 + 世界系偏航角速度跟踪 |
| 步态 | `feet_air_time_positive_biped` / `feet_slide` | 双足腾空时间（仅在前进命令下生效）+ 触地打滑惩罚 |
| 姿态 | `flat_orientation_l2` / `lin_vel_z_l2` / `ang_vel_xy_l2` | 躯干保持竖直、抑制垂直弹跳与滚转/俯仰 |
| 对称 | `symmetry_joint_deviation_l2` | 左右镜像关节角差的 L2 惩罚（含滚转/偏航镜像符号） |
| 正则 | `dof_torques_l2` / `dof_acc_l2` / `action_rate_l2` / `joint_deviation_*` | 抑制力矩、加速度、动作抖动与非必要关节摆动 |
| 安全 | `undesired_contacts` / `dof_pos_limits` / `termination_penalty` | 禁止膝/躯干/手臂触地、踝关节限位、跌倒惩罚 |

终止条件：超时、非足部接触、平地跌倒（基座高度 < 0.65 m）。

---

## 6. Sim2Real 部署说明

1. **Sim2Sim 验证**：先用 [ENGINEAI Native SDK](https://github.com/engineai-robotics/engineai_robotics_native_sdk) 的 MuJoCo 环境加载导出的 `policy.pt` / `policy.onnx`，验证步态稳定性与命令响应；T800 Pro 25DOF 模型的关节顺序与真机 25DOF 控制接口一致。
2. **真机部署**：将 ONNX 转为板端推理格式（如 MNN，参考 `engineai_rl_lab` 的导出流程），在 Jetson AGX Orin / NeZha 上以 200 Hz 运行；严格保留动作限幅、关节限位、看门狗与硬件急停。
3. **落地调参**：若出现打滑/前倾，优先检查 USD 足底碰撞体与摩擦系数、质心位置与 PD 增益；再逐步增加 `add_base_mass` / `base_com` / 摩擦随机化范围。

---

## 7. 常见问题

- **`T800 Pro USD asset not found`**：先执行 `python scripts/fetch_assets.py --variant 25dof`。
- **`USD` 关节名与 URDF 不一致**：运行 Isaac Lab 内的关节列表检查（`import_packages` 后打印 `robot.joint_names`），并在 `joint_spec.py` 中同步名称。
- **训练初期立刻跌倒**：确认 `init_state.pos=(0,0,1.02)` 与站立姿态合理；可适当降低初始命令范围或增大 `feet_air_time` 权重。
- **显存不足**：默认已按 16 GB 调优；仍 OOM 时将 `--num_envs` 降到 768 或 512，并确认使用 `--headless`。详见第 4 节的显存调优表。

---

## 8. 许可证

本项目代码采用 [BSD-3-Clause](LICENSE)。机器人 URDF/USD 与 mesh 版权归众擎机器人所有，请遵守其官方仓库许可；Isaac Lab 相关参考代码版权归 NVIDIA 及 Isaac Lab 贡献者所有。
