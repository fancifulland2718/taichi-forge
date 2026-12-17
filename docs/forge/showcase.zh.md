# 仿真与渲染示例

[English](showcase.en.md) · [返回首页](../../README.zh-CN.md)

先[安装配套的 0.7.3 候选版前端和 Runtime](install_release.zh.md#candidate)，再运行 `python -m pip install Pillow`。示例随源码提供，请在仓库根目录执行命令。

每节的 `--check` 命令会执行数值检查并保存一张 PNG，无需打开窗口。默认风格与首页一致。要生成完整动画，请用[录制命令](#record)。以下数据来自装有 RTX 5090 的 Windows 机器。脚本均关闭后端自动回退。

<a id="two-views"></a>

## 一物两影

![同一组漆金线材从两个方向分别拼出 TAICHI 和 FORGE](media/two-views.webp)

[two_views.py](../../examples/showcase/two_views.py) · CUDA · `urushi`

```bash
python examples/showcase/two_views.py --check
```

将 TAICHI 和 FORGE 的水平笔画逐行配对，用 251 根线材连接起来。线材保持静止，镜头转过 90° 就能看到另一组投影。

固定每根线材的两端和中点，用 Forge 计算[转角向量及梯度](geometry_integration.md#discrete-curves)，再用 Gauss–Newton 迭代让折线平滑。总弯曲能量从 18.93035 降到 3.43320。检查覆盖直线处的微分、方向差分、固定点和两侧投影。

加 `--phase 0.25` 看斜视角，`--phase 0.5` 看 FORGE，`--arch cpu` 可改用 CPU 渲染。

<a id="taichi-splash"></a>

## 太极飞溅

![黑白太极液滴撞上球体，墨色分界随液膜翻卷](media/taichi-splash.webp)

[taichi_splash.py](../../examples/showcase/taichi_splash.py) · CUDA · `ink`

```bash
python examples/showcase/taichi_splash.py --check
```

观察液膜沿盆壁卷回时的黑白分界。场景沿用 [Taichi 三维 MPM 示例](../../python/taichi_forge/examples/simulation/mpm3d.py)的弱可压缩液体模型，在 88³ 网格上推进 679,898 个物质点。动画将 0.702 秒的模拟过程慢放到 6 秒。

一种液体携带被动颜料。粒子按质量加权求出各网格节点的平均浓度，再用同一组权重将浓度差传回粒子。渲染时，颜料场平滑一次，计算表面法线的密度场平滑三次，既保留墨色边界，也让液面平滑。

加 `--exchange 0` 可固定粒子标签。水墨版默认每步交换比例为 `0.00012`，加 `--exchange 0.0035` 可观察更快的混合。该比例是演示参数，模型没有求解不相溶两相流的界面张力。检查覆盖粒子边界、正体积比、颜料总量、浓度范围和方差。

<a id="paper-tide"></a>

## 纸潮

![三把漆金折扇依次舒展，扇骨和倒影随之移动](media/paper-tide.webp)

[paper_tide.py](../../examples/showcase/paper_tide.py) · Vulkan · `urushi`

```bash
python examples/showcase/paper_tide.py --check
```

日轮与金色波纹随纸面一起折叠。三把扇子采用运动学驱动，用[有向二面角及其方向导数](geometry_integration.md#local-geometry)做有界牛顿迭代，控制各自的开度。

每帧更新[硬件射线查询场景](native_ray_programs.zh.md)，计算可见性、面光源阴影和地面倒影。检查会测量折角、边长和主伸长误差，并用独立的三角形求交核对 311 条主射线。运行需要支持射线查询的设备。

运行 `python examples/showcase/paper_tide.py --shadow-study --style celadon --sequence --output fan-light` 可单独观察投影。先固定灯光开扇，中段固定扇面移动光源，最后合扇。

<a id="vortex-dye"></a>

## 五色涡染

![五色染料在交替剪切流中卷成细丝](media/vortex-dye.webp)

[vortex_dye.py](../../examples/showcase/vortex_dye.py) · Vulkan · `celadon`

```bash
python examples/showcase/vortex_dye.py --check
```

交替的正弦剪切将五团染料拉成细丝。速度场预先给定，各组分以不同速率循环转化。固定的颜色映射让浓度变化显现出来。

二维周期有限体积网格每格有五个未知量。面通量和对角逆块随时间更新，[5×5 块稀疏结构与 GMRES 求解计划](physics_sparse_solver_selection.zh.md)保持不变。检查会将正反两种流向与小网格双精度直接解对照。576² 录制中 3,168 步均收敛，抽样总量相对漂移小于 10⁻⁶。

加 `--passive` 可在相同流场和块结构下关闭组分转化。加 `--arch cpu --grid 32 --steps 12` 可做小规模 CPU 检查。

<a id="frost-atlas"></a>

## 霜羽

![四个晶核在蓝紫色背景上长出羽状分枝](media/frost-atlas.webp)

[frost_atlas.py](../../examples/showcase/frost_atlas.py) · Vulkan · `aurora`

```bash
python examples/showcase/frost_atlas.py --check
```

四个晶核先后出现，水汽在六个邻居间扩散，在冰晶附近沉积。着色时根据冻结量和结晶时间表现霜枝的明暗。这个视觉生长模型省略了热传导。

[Vulkan pointer SNode](sparse_snode_on_vulkan.zh.md) 按 16×16 分块存储。加 `--overlay` 可查看稀疏循环实际遍历的块，金色网格表示外围两圈扩散区，青色网格表示已有冻结点的块。从第 134 步到第 960 步，活动块从 60 个增至 999 个。静态池仍按全部 2,304 个块预留空间。检查会和稠密实现对照 24 步。

<a id="record"></a>

## 生成首页动图

每组 180 张 PNG 使用独立的空目录。[编码脚本](../../examples/showcase/make_webp.py)按每秒 30 帧读取并隔帧采样，在当前目录生成每秒 15 帧、时长 6 秒的循环 WebP。

可选风格有原版 `original`、水墨 `ink`、漆金 `urushi`、青瓷 `celadon` 和极光 `aurora`。风格也可能改变运动与取样方式，做单变量对照时请固定风格。

```bash
python examples/showcase/two_views.py --style urushi --sequence --frames 180 --width 1440 --output wires
python examples/showcase/taichi_splash.py --style ink --exchange 0.00012 --sequence --frames 180 --width 1080 --output splash
python examples/showcase/paper_tide.py --style urushi --samples 28 --sequence --frames 180 --width 768 --output paper
python examples/showcase/vortex_dye.py --style celadon --grid 576 --sequence --frames 180 --width 576 --output dye
python examples/showcase/frost_atlas.py --style aurora --sequence --frames 180 --width 720 --output frost
```

```bash
python examples/showcase/make_webp.py wires two-views.webp --fps 30 --stride 2 --width 860 --quality 63
python examples/showcase/make_webp.py splash taichi-splash.webp --fps 30 --stride 2 --width 288 --quality 68
python examples/showcase/make_webp.py paper paper-tide.webp --fps 30 --stride 2 --width 288 --quality 68
python examples/showcase/make_webp.py dye vortex-dye.webp --fps 30 --stride 2 --width 288 --quality 68
python examples/showcase/make_webp.py frost frost-atlas.webp --fps 30 --stride 2 --width 288 --quality 68
```
