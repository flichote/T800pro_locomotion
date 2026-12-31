# T800 Pro Locomotion — Isaac Lab 强化学习训练项目

本项目基于 [NVIDIA Isaac Lab](https://github.com/isaac-sim/IsaacLab)（`v3.1.0` 的 API）搭建 **众擎（ENGINEAI）T800 Pro** 的速度跟踪 locomotion 训练配置，包含平地/崎岖地形环境、多物理后端预设、RSL-RL PPO 参数、资产拉取、评估/导出脚本，以及把导出策略放到 MuJoCo 中复查的 Sim2Sim 验证代码。

关节名称与顺序、关节限位取自众擎官方 URDF 并已离线比对；PD 增益、奖励权重和站立姿态参考 `engineai_rl_lab` 的 **T800** 配置，属于起步参考值，并非 T800 Pro 官方实测调校参数。**本项目尚未在 Isaac Sim / GPU 上实际运行训练或做过 Sim2Sim、真机验证**，16 GB 显存预设也是按缓冲与张量规模做的保守估算（详见第 9 节真实状态）。

> **安全提示**：T800 Pro 为约 85.3 kg、腿部峰值扭矩 450 N·m 的全尺寸人形机器人。仿真训练得到的策略**不可直接上真机**，必须经过 Sim2Sim 验证、限幅/急停保护与逐级真机调试。

---

## 1. 参考资料与致谢

| 资源 | 用途 |
| --- | --- |
| [NVIDIA Isaac Lab](https://github.com/isaac-sim/IsaacLab)（BSD-3-Clause） | `core/velocity` 任务框架、多物理后端预设、统一 RSL-RL 训练与导出入口 |
| [ENGINEAI 机器人描述仓库](https://github.com/engineai-robotics/engineai_robotics_description) | T800 Pro 官方 URDF / USD / mesh（`t800pro/t800pro_25dof`、`t800pro/t800pro_43dof`） |
| [ENGINEAI RL Lab](https://github.com/engineai-robotics/engineai_rl_lab) | T800 关节电机参数、PD 增益、奖励权重与站立姿态参考 |
| [众擎 T800 官方规格文档](https://www.engineai.com.cn/open/docs/t800/05/02?entry=docs) | T800 自由度、速度、扭矩等公开硬件包络（T800 Pro 的具体数值以官方 URDF 与实机铭牌为准） |

### 参考硬件参数（来自公开资料，非本项目实测）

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
│   ├── urdf_to_mjcf.py                 # 25DOF 官方 URDF -> MuJoCo MJCF（纯标准库）
│   ├── sim2sim_mujoco.py               # 在 MuJoCo 中验证导出的策略
│   ├── verify_config.py                # 不依赖 Isaac Sim 的静态配置校验
│   ├── cli_args.py                     # 3.1 统一 CLI 参数适配（任务回调/checkpoint/旧参数兼容）
│   ├── train.py                        # 3.1 统一训练入口的薄封装
│   └── play.py                         # 3.1 统一评估入口的薄封装（自动导出 policy.pt / policy.onnx）
├── source/t800pro_locomotion/
│   ├── config/extension.toml           # Isaac Lab 扩展描述
│   ├── setup.py
│   └── t800pro_locomotion/
│       ├── assets/
│       │   ├── joint_spec.py           # 纯 Python 关节/镜像/动作缩放/PD 常量
│       │   ├── vram_profile.py         # 16 GB 显存预设（环境数/PhysX/Newton/地形/PPO）
│       │   └── t800pro.py              # ArticulationCfg（25DOF / 43DOF）
│       ├── deploy/
│       │   ├── config.py               # Sim2Sim 观测/动作/PD 契约（与 joint_spec 同源）
│       │   ├── mujoco_env.py           # MuJoCo 87 维观测 + 25 维 PD 控制环境
│       │   └── policy.py               # ONNX / TorchScript 策略加载器
│       └── tasks/locomotion/velocity/
│           ├── __init__.py             # Gym 任务注册
│           ├── velocity_env_cfg.py     # 通用场景、命令、观测、事件、奖励、终止
│           ├── mdp/rewards.py          # 左右对称性奖励
│           └── config/t800pro/
│               ├── flat_env_cfg.py     # 平地训练 / 评估配置
│               ├── rough_env_cfg.py    # 崎岖地形训练 / 评估配置
│               └── agents/rsl_rl_ppo_cfg.py
├── tests/
│   ├── test_joint_spec.py              # 关节规范与 16 GB 预设单元测试
│   ├── test_sim2sim_contract.py        # Sim2Sim 契约与 URDF->MJCF 转换测试
│   └── test_isaaclab31_api.py          # 3.1 API 对齐与 CLI 兼容测试
```

> 官方资产不入库，通过 `scripts/fetch_assets.py` 下载至 `assets/t800pro/`（已写入 `.gitignore`）。25DOF 含官方 USD 与 mesh 约 350 MB，需要联网和足够磁盘空间。

---

## 3. 环境安装

要求：按 Isaac Lab v3.1.0 的官方安装条件准备环境——**Python 3.12、Isaac Sim 6.3、PyTorch 2.11 + CUDA 13.0、NVIDIA Warp 1.20.1、Newton 1.9.0**，且仅支持 `uv` 安装（`isaaclab.sh` 已移除）。**默认配置按 RTX 4090 Laptop（16 GB 显存）做了保守收敛**，但该显存设置未在实际硬件上实测，首次运行可能需要按第 4 节的 OOM 建议下调 `--num_envs`；24 GB 及以上显卡可提高并行环境数。

```bash
# 1) 安装 Isaac Lab v3.1.0（详见官方安装指南）
git clone --branch v3.1.0 --depth 1 https://github.com/isaac-sim/IsaacLab.git
cd IsaacLab
uv sync --extra isaacsim       # 完整后端（含 PhysX/Isaac Sim 6.3）；仅用 Newton 可只跑 uv sync
cd ..

# 2) 克隆本项目并安装到 Isaac Lab 的 uv 环境
git clone https://github.com/flichote/T800pro_locomotion.git
cd T800pro_locomotion
uv pip install --python /path/to/IsaacLab/.venv/bin/python -e source/t800pro_locomotion

# 3) 下载众擎官方 T800 Pro 模型资产
python scripts/fetch_assets.py --variant 25dof      # 含官方 USD，推荐
# 如需完整 43DOF（仅 URDF）：
python scripts/fetch_assets.py --variant 43dof --ref master
export ISAACLAB_PATH=/path/to/IsaacLab
python scripts/convert_urdf_to_usd.py --variant 43dof

# 4) 静态自检（无需启动 Isaac Sim）
python scripts/verify_config.py
pytest -q
```

---

## 4. 训练与评估

下列命令需在 Isaac Lab 3.1 的 Python 环境中运行（例如先 `source /path/to/IsaacLab/.venv/bin/activate`，或用 `uv run --directory /path/to/IsaacLab --extra isaacsim python <本项目>/scripts/train.py ...`）：

```bash
# 查看已注册任务
uv run --directory /path/to/IsaacLab --extra isaacsim isaaclab list_envs | grep T800Pro

# 平地速度跟踪训练（16 GB 默认：1024 个并行环境；3.1 默认无可视化即 headless）
python scripts/train.py \
  --task Isaac-Velocity-Flat-T800Pro \
  --max_iterations 3000

# 崎岖地形 + 地形课程训练（课程从平地 checkpoint 续训效果更好）
python scripts/train.py \
  --task Isaac-Velocity-Rough-T800Pro \
  --checkpoint <flat_run_dir>/model_3000.pt

# 切换到 Newton MJWarp 物理后端（实验路径，尚未在本机器人上验证）
python scripts/train.py \
  --task Isaac-Velocity-Flat-T800Pro \
  physics=newton_mjwarp

# 评估并导出策略（自动输出 policy.pt 与 policy.onnx 到 <run_dir>/exported/，默认 16 个环境）
python scripts/play.py \
  --task Isaac-Velocity-Flat-T800Pro-Play \
  --checkpoint <run_dir>/model_3000.pt

# 可视化回放 / 录制视频（3.1 用 --viz newton 打开视口；--num_envs 1 更省显存）
python scripts/play.py --task Isaac-Velocity-Flat-T800Pro-Play --num_envs 1 --viz newton --video
```

`scripts/train.py` / `scripts/play.py` 是 Isaac Lab 3.1 统一入口 `run_train_cli` / `run_play_cli` 的薄封装，会自动注入 `--rl_library rsl_rl`（3.1 的 CLI 要求显式给出该参数）与 `--external_callback t800pro_locomotion.register_tasks` 完成 Gym 任务注册，并兼容旧参数 `--headless`、`--resume`、`--load_run`、`--real_time`。若要用其他后端，显式传入 `--rl_library skrl` 等即可覆盖默认值。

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
| Newton MJWarp 缓冲 | `njmax=1000, nconmax=300, max_triangle_pairs=2.5M` | **`njmax=200, nconmax=100, max_triangle_pairs=1M`** | `physics=newton_mjwarp` 时生效；同为保守估算 |
| PPO 网络隐层 | `[512, 256, 128]` | **`[256, 128, 64]`** | rollout 24 步 × 1024 环境，训练更轻量 |
| 策略观测维度 | 87（平地）/ 247（崎岖） | **87（平地）/ 127（崎岖）** | 崎岖地形含 40 维高度扫描 |

**物理后端选择**：默认 `isaacsim_physx`（对齐官方 USD 的 PhysX 属性与上述缓冲预设）；传 `physics=newton_mjwarp` 可切到 Newton MJWarp 后端。注意 Isaac Lab 3.1 已弃用 Isaac Sim/Kit 执行路径，并计划于 3.2 移除，长期应迁移至 Newton 后端，但该路径尚未在本机器人上实测。

显存调整建议：

- **首次运行报 OOM**：依次尝试 `--num_envs 768`、`512`；不要加 `--viz`；笔记本上建议关闭浏览器/其他 GPU 程序。
- **训练稳定后想提速**：显存允许时试 `--num_envs 2048`；若 PhysX 报 `buffer overflow`，说明 `PHYSX_GPU_BUFFERS` 偏小，可按比例调大 `gpu_max_rigid_patch_count` / `gpu_found_lost_aggregate_pairs_capacity`。
- **24 GB 及以上显卡**：把 `vram_profile.py` 中 `NUM_ENVS_TRAIN` 改回 4096、`HEIGHT_SCANNER_RESOLUTION` 改回 0.1、`ACTOR_HIDDEN_DIMS` 改回 `[512, 256, 128]` 即可恢复大规模训练。

> 表中的显存降幅按环境数、网格和射线数量等比例推算，**不是实测显存占用**；实际峰值受 Isaac Sim 版本、渲染开关和驱动影响。

### 已注册任务

| Task ID | 场景 | 用途 |
| --- | --- | --- |
| `Isaac-Velocity-Flat-T800Pro` | 平面 | 平地训练 |
| `Isaac-Velocity-Flat-T800Pro-Play` | 平面 | 固定命令评估 / 导出 |
| `Isaac-Velocity-Rough-T800Pro` | 程序化崎岖地形 + 课程 | 鲁棒性训练 |
| `Isaac-Velocity-Rough-T800Pro-Play` | 崎岖地形 | 评估 / 导出 |

---

## 5. MDP 设计

### 观测与动作

- **动作维度：25**（关节位置增量，单位 rad；经 `scale` 缩放后叠加到官方站立默认关节角）
  - 顺序固定为 `T800PRO_25DOF_JOINT_NAMES`，与官方 URDF 一致：`J00_HIP_PITCH_L ... J17_ELBOW_YAW_L, J27_SHOULDER_PITCH_R ... J31_ELBOW_YAW_R, J41_HEAD_PITCH, J42_HEAD_YAW`。
  - 动作缩放：髋俯仰/膝/踝俯仰 0.5；髋滚转/偏航、踝滚转、躯干、肩俯仰/滚转、肘俯仰 0.2；肩偏航、肘偏航、头部 0.05。
- **策略观测：87 维（平地）/ 127 维（崎岖）** = 基座线速度(3) + 角速度(3) + 重力投影(3) + 速度命令(3) + 关节位置相对量(25) + 关节速度(25) + 上一步动作(25)；崎岖地形额外拼接 8×5 = 40 维 2D 高度扫描图（0.2 m 分辨率，16 GB 预设）。
- **Critic 观测**：与策略同结构但无噪声，构成非对称 Actor-Critic。
- **控制频率**：仿真步长 0.005 s，`decimation = 4` → 策略频率 **50 Hz**（0.02 s/步）。

### 执行器与域随机化

- 使用 `ImplicitActuatorCfg`，刚度/阻尼/电枢/摩擦参数参考 ENGINEAI 原生 SDK 的 **T800**（非 T800 Pro 专用）运控配置（如髋俯仰/膝 `Kp=180, Kd=5`，踝 `Kp=40, Kd=0.3`）；上机前须按实机辨识结果重新校核。
- 域随机化：地面静/动摩擦、躯干附加质量（−3~+5 kg）、质心偏移、观测噪声、随机推力、随机初始姿态与偏航角。

### 奖励项

以下权重为参考 `engineai_rl_lab` 与 Isaac Lab G1 模板设定的**起步值**，未经本项目的训练收敛验证，需按实际曲线调整。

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

## 6. MuJoCo Sim2Sim 验证（训练后策略跨引擎检查）

众擎官方模型仓库只提供 URDF / USD、没有 MJCF。本项目提供 `scripts/urdf_to_mjcf.py`，从官方 25DOF URDF 生成物理参数一致的 MJCF，再用 `scripts/sim2sim_mujoco.py` 加载 Isaac Lab 导出的策略，在 MuJoCo 中验证步态与命令响应。

**在独立的 Sim2Sim Python 环境中安装依赖**（不要装进 `env_isaaclab`，避免 MuJoCo 与 Isaac Sim 依赖冲突）：

```bash
python -m pip install "mujoco>=4.0" onnxruntime

# 1) 从官方 URDF 生成 MJCF（若缺失，sim2sim_mujoco.py 也会自动生成）
python scripts/fetch_assets.py --variant 25dof
python scripts/urdf_to_mjcf.py     # -> assets/t800pro/t800pro_25dof/mjcf/t800pro_25dof.xml

# 2) 用 play.py 导出的策略在 MuJoCo 中跑 20 秒（50 Hz，1000 步）
python scripts/sim2sim_mujoco.py \
  --policy logs/rsl_rl/t800pro_flat/<run>/exported/policy.onnx \
  --headless --steps 1000 --vx 1.0 --log sim2sim.csv

# 可视化回放（去掉 --headless）；也支持 --policy ...policy.pt
python scripts/sim2sim_mujoco.py --policy <policy.pt> --steps 500
```

**契约一致性**：`deploy/config.py` 与 `joint_spec.py` 同源，观测为 87 维（基座线速度 3 + 角速度 3 + 重力投影 3 + 速度命令 3 + 关节相对位置 25 + 关节速度 25 + 上一步动作 25，无噪声），动作为 25 维关节位置增量；`deploy/mujoco_env.py` 按 `sim_dt=0.005 s`、4 个子步、`control_dt=0.02 s`（**50 Hz**，与 Isaac Lab `decimation=4` 一致）执行 PD 力矩并限位。脚本输出起始/最低/最终高度、实际平均速度、最大力矩、跌倒步数及可选 CSV 遥测；`[PASS]` 仅表示在该 MuJoCo 模型中未跌倒。

**MJCF 近似的真实边界**（影响 Sim2Sim 可信度，请逐项核对）：

- 官方 URDF 的视觉与踝滚转碰撞网格为 COLLADA `.dae`，MuJoCo 不支持，转换器跳过这 2 个 mesh 碰撞，仅使用 URDF 的 22 个碰撞原语（球/盒/圆柱）；足底接触形状可能与 Isaac Lab 的 USD 不同。
- Isaac Lab 中的电机摩擦、粘性摩擦、电枢惯量未写入 URDF，MJCF 使用理想 PD 执行器（`kp/kd` 与训练配置一致）。
- MuJoCo 与 PhysX 在接触求解、摩擦模型上存在差异；Sim2Sim 通过**不能**替代真机验证。

---

## 7. Sim2Real 部署说明

1. **Sim2Sim 之后**：先用上面的 MuJoCo 流程验证步态与命令响应；也可再用 [ENGINEAI Native SDK](https://github.com/engineai-robotics/engineai_robotics_native_sdk) 的官方 MuJoCo 环境交叉核对。本项目的 25DOF 关节顺序按官方 URDF 固定，但**部署前仍需用真机 SDK 核对关节映射、旋转符号与角度单位**。
2. **真机部署**：将 ONNX 转为板端推理格式（如 MNN，参考 `engineai_rl_lab` 的导出流程），在 Jetson AGX Orin / NeZha 上以与训练一致的策略频率（本配置 50 Hz；底层运控可另行以更高频运行）执行；严格保留动作限幅、关节限位、看门狗与硬件急停。
3. **落地调参**：若出现打滑/前倾，优先检查 USD/MJCF 足底碰撞体与摩擦系数、质心位置与 PD 增益；再逐步增加 `add_base_mass` / `base_com` / 摩擦随机化范围。

---

## 8. 常见问题

- **`T800 Pro USD asset not found`**：先执行 `python scripts/fetch_assets.py --variant 25dof`。
- **`USD` 关节名与 URDF 不一致**：运行 Isaac Lab 内的关节列表检查（`import_packages` 后打印 `robot.joint_names`），并在 `joint_spec.py` 中同步名称。
- **训练初期立刻跌倒**：确认 `init_state.pos=(0,0,1.02)` 与站立姿态合理；可适当降低初始命令范围或增大 `feet_air_time` 权重。
- **显存不足**：默认已按 16 GB 调优；仍 OOM 时将 `--num_envs` 降到 768 或 512，且不要开启 `--viz`。详见第 4 节的显存调优表。
- **`--headless` / `--load_run` 报错**：Isaac Lab 3.1 已移除这两个参数；本项目脚本会自动兼容转换，但推荐直接使用 3.1 写法（不传 viz 即 headless，统一用 `--checkpoint <path|latest>`）。
- **MuJoCo 提示 `inertia must have positive eigenvalues`**：确保使用本项目的 `urdf_to_mjcf.py`（已按 MuJoCo 的 `ixx iyy izz ixy ixz iyz` 顺序转换 URDF 惯性张量）。

---

## 9. 已验证与未验证（真实状态）

为避免把静态配置误当成已跑通的成品，这里明确列出本项目的实际验证范围：

**已验证（离线）**

- 从[众擎官方模型仓库](https://github.com/engineai-robotics/engineai_robotics_description)实际拉取 T800 Pro 25DOF（URDF + USD/mesh）与 43DOF（URDF），`scripts/verify_config.py` 逐关节比对通过：**25/25 与 43/43 个转动关节的名称和顺序 100% 一致**；每条动作缩放正则均至少匹配一个关节。
- `scripts/urdf_to_mjcf.py` 用官方 25DOF URDF 生成的 MJCF 已通过 **MuJoCo 4.2.0** 实测加载与步进：46 个连杆、25 个铰链、25 个执行器、总质量 85.23 kg；`scripts/sim2sim_mujoco.py` 用恒定零输出的 ONNX 测试策略跑通了完整链路（87→25 维、50 Hz、CSV 遥测与跌倒检测）。
- `python3 -m compileall` 无语法错误；`verify_config.py` 含 16 GB 预算检查通过；单元测试（关节规范、16 GB 预设、Sim2Sim 契约、URDF→MJCF 转换、3.1 API 与 CLI 兼容）全部通过。
- 环境/脚本结构与 Isaac Lab `v3.1.0` 源码逐项核对：`core/velocity/velocity_env_cfg.py` 的 `PresetCfg` 多物理后端、`isaaclab_isaacsim.physics.PhysxCfg` 与 `isaaclab_newton.physics.NewtonCfg`、`UniformNoiseCfg`、`ActuatorBaseCfg.joint_effort_limit` / `joint_velocity_limit`、`RslRlMLPModelCfg`、`entrypoints.run_train_cli` / `run_play_cli`。

**未验证 / 已知限制**

- **未在 Isaac Sim 6.3 中启动场景，也未执行过任何强化学习训练、评估或真实策略导出**；训练能否收敛、步态是否稳定均需你在本地验证。
- 3.1 的 `isaacsim_physx` 与 `newton_mjwarp` 两种后端均未在 T800 Pro USD 上实测；3.1 已弃用 Kit/Isaac Sim 执行路径（3.2 移除），切换到 Newton 时须重新核对官方 USD 的碰撞与摩擦行为。
- **尚未用真实训练出的策略跑过 MuJoCo Sim2Sim**（上面的链路验证用的是零输出测试策略）；且 MJCF 与 USD 在足底碰撞、摩擦和求解器上存在差异，Sim2Sim 结果需要现场比对。
- 16 GB 显存参数（1024 环境、地形 6×8、射线 8×5、PhysX 缓冲封顶）是**基于张量与缓冲规模的保守估算，未在 RTX 4090 Laptop 上实测显存峰值**，可能仍 OOM，也可能还有上调空间。
- PD 增益、奖励权重、站立姿态参考的是 T800 / G1 配置，未经本项目训练收敛调校；官方 USD 与真机控制接口也需逐项核对。
- 未做真机测试；仿真策略不可直接上真机。

---

## 10. 许可证

本项目代码采用 [BSD-3-Clause](LICENSE)。机器人 URDF/USD 与 mesh 版权归众擎机器人所有，请遵守其官方仓库许可；Isaac Lab 相关参考代码版权归 NVIDIA 及 Isaac Lab 贡献者所有。
