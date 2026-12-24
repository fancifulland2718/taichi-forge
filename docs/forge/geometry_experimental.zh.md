# Geometry 实验接口评估

稳定入口与调用示例见[接口指南](geometry_integration.md)。与 `forge-v0.7.2` 对照时整理的
24 个实验名中，现有 12 个进入 `ti.geometry`，6 个并入已有入口，6 个仍含实验能力。
本次保留圆柱路径和正向镜头的原实验导入路径，两处指向同一实现。
`ti.Mesh is ti.geometry.Mesh` 及已经发布的 MeshTaichi 路径保留。

| 原实验名 | 现在的调用方式 |
| --- | --- |
| `interpolate`、`scatter_add`、`perspective`、`perspective_jvp`、`perspective_vjp`、`segment_box_interval` | 直接使用 `ti.geometry` 同名函数 |
| `BoxIndex`、`GridRays`、`bind_triangles`、`TriangleBinding`、`MaterialRows` | 使用 `ti.geometry` 同名入口。单构形使用 `MaterialRows.from_fields`。依赖实验世界视图的适配部分随该视图演进 |
| 两个 `closest_point_*_f64` | 在对应的线段或三角形投影中传入编译期参数 `precision="f64"` |
| `grid_rays`、`gather`、`transpose_add`、`sample_hit` | 状态常量归 `GridRays`，固定支撑用 `interpolate` 和 `scatter_add`，动态采样归 `WorldSurface.sample_hit` |

## 已稳定的圆柱路径与正向镜头

* `ti.geometry.cylinder_path(a, b, radius, side, margin=1e-5)` 计算局部 +Z 无限圆柱上
  不加整圈的固定绕向路径。端点严格在柱外，正向逆时针取 +1，顺时针取 −1。
  仅在 `valid` 成立时使用长度、切点和长度导数。绕角严格位于 (margin, 2π − margin)。
  `test_geometry_cylinder_path.py` 用独立弧长、反向交换、差分、半径内外一 ULP
  和绕角排除区两侧验证。实际肌腱的选侧、释放、端点恰在柱面及张力仍由调用方处理。
* `ti.geometry.brown_conrady(q, coeff)` 返回归一化畸变点和 2×2 雅可比。
  系数依次为 k1、k2、p1、p2，可追加 k3。四系数路径保留按半径平方嵌套求值的次序。
  `ti.geometry.project_brown_conrady(p, focal, center, coeff, radius)` 限定正光轴深度、
  正焦距和畸变前归一化闭圆盘。有效时返回像素和对相机坐标的 2×3 雅可比。
  保留像素轴向和主点约定，不自动偏移半个像素。`test_geometry_camera.py` 覆盖两种
  系数宽度、独立多项式和差分、圆盘边界、无效深度与焦距。标定域认证由调用方负责。

输入使用有限 f32，避开中间量溢出或下溢的尺度。以 `fast_math=False` 检查边界。
系数宽度由向量类型决定。标定数值、绕向和余量可以作为运行时参数传递。
`test_geometry_aot.py` 在 x64 冻结单个数值入口并换参消费，不涵盖整个求解器或渲染器。

## 局部几何与实验对象

`ti.geometry.hinge` 和 `dihedral_angle` 分别按壳体共享边与有序链解释四点。
`hinge_jvp`、`hinge_vjp` 接受两种结果。原始角与相对角的有效位分别对应各自的分支。
[`ti.geometry.curve`](geometry_integration.md#discrete-curves) 为有序三维折线提供线段、转角、转角向量和微分。
`turning_angle` 与 `dihedral_angle` 的原入口保留。`turning_vector` 沿 u−v，模长等于转角。
同向时标量角不可微，向量微分仍有效。反平行时检查各自的 `smooth`，不能把屏蔽结果当成零导数。
`principal_stretches` 直接接收 3×2 变形梯度。
[参数、方向与退化判据](geometry_integration.md#local-geometry)也适用于冻结后换参。

## 新增的双姿态凸包距离查询

`ti.geometry.experimental.convex_distance_bounds` 在设备上求两个闭凸包在指定姿态下的无符号距离界。
输入是局部点集，点集的凸包可退化为点、线段或平面。两个姿态由调用方在同一时刻求值。
函数不写回姿态，不申请工作区，也不返回首次接触时间或穿透深度。

```python
# 在 @ti.kernel 或 @ti.func 内调用，R 为局部到世界的正向矩阵。
span_a = ti.Vector([start_a, count_a, stride_a])
span_b = ti.Vector([start_b, count_b, stride_b])
state, lo, hi, axis, a, b, ia, ib, w, calls, reason, error = (
    ti.geometry.experimental.convex_distance_bounds(
        vertices_a, vertices_b, span_a, span_b, center_a, R_a, center_b, R_b,
        margin, tolerance, budget,
    )
)
```

- 两个顶点缓冲均为一维 vec3 f32 或 f64 Field、Ndarray，可共用。i32 跨度按向量计，
  第 `j` 点读 `start + j * stride`，点数和步幅均须为正。设备需支持原生 f64，关闭 `fast_math`。
  顶点与中心绝对值不超过 2¹²⁸，3×3 正向矩阵元素绝对值不超过 2。几何按输入存储值定义。
- `margin` 和 `tolerance` 分别为闭阈值和期望区间宽度，使用非负有限绝对长度。
  `budget` 为 1 到 128 的 i32，含初始方向。`calls` 计两侧成对的完整支撑扫描，另有一次输入检查。
- `lo > margin` 得 0，`hi <= margin` 得 1，区间跨阈值得 −1。未决时允许增加预算或细分时间，
  禁止据此断定分离。−2 表示输入无效，忽略其他结果。零阈值相切可能未决。
  为覆盖部分 GPU 在转换时将 f32 次正规数置零的行为，内部距离保护量至少为 2⁻¹¹⁶。
- 仅在 `lo > 0` 时，`axis` 是支持该下界的 A 到 B 世界单位轴。上界由可行点给出，取得上界的方向可能不同。
  两侧共用四个凸权重 `w`，`ia` 和 `ib` 是跨度内的相对点号，未用位置为 −1。世界见证点满足
  `‖b − a‖ ≤ hi + error`。内部先减中心再求界，`error` 另计写回世界坐标的舍入。大坐标场景宜先减去公共原点。
- `reason & 7` 记录停止原因。0 表示达到宽度，1 表示严格包围，2 表示接近零，4 表示预算耗尽，
  5 表示支撑重复或单纯形停滞，7 表示数值不一致。置位 `reason & 8` 表示某侧没有找到稳定的满秩仿射基。
  判定阈值时读 `state`，不能仅看停止原因。

[回归用例](../../tests/python/geometry/test_geometry_convex_bounds.py) 包含独立距离参考、交换对称性和动态容量组件。
原生 AOT 将设备函数放在正常 kernel 里，按组件入口导出。示例中的 Vulkan f64 存储还需要
`spirv_has_float64` 与 `spirv_has_int64`。组件导出和加载需匹配目标后端。

## 原名单中仍含实验能力的六个入口

下表按建议的整理顺序排列。测试名均对应 `tests/python/geometry/test_geometry_<名称>.py`。

| 入口 | 已有依据 | 建议保留的边界和下一项判据 |
| --- | --- | --- |
| `camera.unproject` | camera 覆盖固定光轴深度反投影。下方反例显示局部收敛的限制 | 反向仍需约定标定域的单射前提及失败语义 |
| `shell` | hinge 覆盖定向、非流形、角度割线、正反微分和力矩平衡 | 局部铰链已公开，拓扑表与面辅助函数保留实验。原始角与相对角各有距割线 1e−4 弧度的保护区，不能共用一个有效位。先确认两侧极限及病态面阈值 |
| `Tri3` | tri3 覆盖梯度与转置配对、物理排列、细长单元和显示投影 | 主伸长已可单独调用。当前构造即分配投影缓冲，更新几何后旧投影仍可读。检查 rebase 与 update 后的失效行为再稳定对象 |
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
python -m pytest -q tests/python/geometry/test_geometry_camera.py tests/python/geometry/test_geometry_world_surface.py -k "inverse_residual or exhausted_epoch"
```

## Geometry 以外

`ti.experimental` 的 3 个导出和 `ti.linalg.experimental` 的 16 个导出文件与
`forge-v0.7.2` 一致，`ti.algorithms` 的 14 个 `experimental_*` 函数名也已存在于该版。
这些计数只覆盖显式实验命名。已弃用的 `real_func` 按原发布约定保留。
存储视图和资源作用域应按生命周期评估，求解计划应按状态复用和失败恢复评估，
算法原语可分别检查结果顺序、重复索引和工作区约束。本轮只核对上述名单，未变更其发布状态。
