# Geometry 实验接口评估

对照 `forge-v0.7.2` 和本轮主分支。稳定入口与调用示例见[接口指南](geometry_integration.md)。
原有 24 个 Geometry 实验名中，11 个进入 `ti.geometry`，6 个并入现有入口，7 个继续实验。
不为未发布的快照保留旧导入路径。`ti.Mesh is ti.geometry.Mesh` 及已经发布的 MeshTaichi 路径保留。

| 原实验名 | 现在的调用方式 |
| --- | --- |
| `interpolate`、`scatter_add`、`perspective`、`perspective_jvp`、`perspective_vjp`、`segment_box_interval` | 直接使用 `ti.geometry` 同名函数 |
| `BoxIndex`、`GridRays`、`bind_triangles`、`TriangleBinding`、`MaterialRows` | 使用 `ti.geometry` 同名入口。单构形使用 `MaterialRows.from_fields`。依赖实验世界视图的适配部分随该视图演进 |
| 两个 `closest_point_*_f64` | 在对应的线段或三角形投影中传入编译期参数 `precision="f64"` |
| `grid_rays`、`gather`、`transpose_add`、`sample_hit` | 状态常量归 `GridRays`，固定支撑用 `interpolate` 和 `scatter_add`，动态采样归 `WorldSurface.sample_hit` |

## 七个实验入口

下表按建议的整理顺序排列。测试名均对应 `tests/python/test_geometry_<名称>.py`。

| 入口 | 已有依据 | 建议保留的边界和下一项判据 |
| --- | --- | --- |
| `cylinder_path` | cylinder_path 用独立弧长、两种绕向、反向交换和差分检查端点与导向件梯度 | 最接近直接稳定。限定局部 +Z 无限圆柱、给定绕向和无额外圈数。补半径外一 ULP 与绕角排除区两侧的检查，接触切换仍交给调用方 |
| `camera` | camera 覆盖正向像素、雅可比和固定光轴深度反投影。下方反例显示局部收敛的限制 | 正向 Brown–Conrady 模型可以先稳定，明确像素坐标、正 Z 和归一化半径。反向需约定标定域的单射前提及失败语义 |
| `shell` | hinge 覆盖定向、非流形、角度割线、正反微分和力矩平衡 | 可先稳定有向面及铰链的正余弦。原始角与相对角各有距割线 1e−4 弧度的保护区，不能共用一个有效位。先确认两侧极限及病态面阈值 |
| `Tri3` | tri3 覆盖梯度与转置配对、物理排列、细长单元和显示投影 | 将参考构形与当前构形上的局部算子同显示投影分开。当前构造即分配投影缓冲，更新几何后旧投影仍可读。检查 rebase 与 update 后的失效行为再稳定对象 |
| `WorldSurface` | world_surface、material_history、material_rows 覆盖双布局、跨视图隔离、旧命中和动态采样 | 明确单写者、发布顺序、局部停用与版本耗尽。重新创建视图后需要重建依赖表，旧命中不可复用。多世界适配与单构形借用分开 |
| `SphereBlocks` | [原基准](../../benchmarks/geometry_world_surface.md)在 16 个世界、每世界 512 面时，CUDA 查询到回写中位数从 0.389 降到 0.091 ms。此处引用历史测量 | 倾向作为世界球查询的执行策略。仅支持 f32，额外部分结果数为 W × Q × ceil(F / block)。将 prepare 计入整帧，按复用次数、块大小和容量测交叉点，避免固定第二套命中接口 |
| `sliding` | sliding 覆盖平滑分支、接缝、重选与掠射。调用者提供 selected 和四分量版本标记 | 保留为条件微分。构造两个等距或等深候选，扰动到切换两侧，分开检查冻结命中的导数与重选结果。仅靠当前命中无法证明局部赢家唯一 |

## 两个可复核的边界

* **反投影**。取系数 (−2, 1, 0, 0, 0)，归一化半径 1.25。沿正 x 轴有
  `u = x (1 − x²)²`。输入 1.125 得 0.07937622。CPU 和 CUDA 的 Newton 解约为
  0.08041280，Vulkan 约为 0.08041279。三者都报告有效，残差均小于 1e−8。
  两个原像的局部雅可比行列式都为正。这里故意超出了调用方保证单射的前提，说明残差与局部可逆性无法保证全域唯一。
* **版本耗尽**。把第一个世界的版本置于 i32 上限前一步，发布后取射线命中，再发布一次。
  三后端均拒绝第二次发布并停用该世界，旧命中失效，计数未回绕，另一个世界保持正常。
  调用方需要检查发布状态，长期运行时还需明确如何更换视图。

在本机 RTX 4060 Laptop 的 CUDA、Vulkan 和 x64 CPU 上关闭 fast_math 复核上述两个测试。

```sh
python -m pytest -q tests/python/test_geometry_camera.py tests/python/test_geometry_world_surface.py -k "inverse_residual or exhausted_epoch"
```

## Geometry 以外

`ti.experimental` 的 3 个导出和 `ti.linalg.experimental` 的 16 个导出文件与
`forge-v0.7.2` 一致，`ti.algorithms` 的 14 个 `experimental_*` 函数名也已存在于该版。
这些计数只覆盖显式实验命名。已弃用的 `real_func` 按原发布约定保留。
存储视图和资源作用域应按生命周期评估，求解计划应按状态复用和失败恢复评估，
算法原语可分别检查结果顺序、重复索引和工作区约束。本轮只核对上述名单，未变更其发布状态。
