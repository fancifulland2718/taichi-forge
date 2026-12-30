# Geometry 接口迁移与使用边界

当前源码可以直接从 `ti.geometry` 使用下列入口。已发布的
`ti.geometry.experimental` 中的八个名称继续指向同一组接口，已有调用无需迁移。
日常用法见[接口指南](geometry_integration.md)。`ti.Mesh is ti.geometry.Mesh` 保持成立。

| 原实验名 | 现在的调用方式 |
| --- | --- |
| `interpolate`、`scatter_add`、`perspective`、`perspective_jvp`、`perspective_vjp`、`segment_box_interval` | 直接使用 `ti.geometry` 同名函数 |
| `BoxIndex`、`GridRays`、`bind_triangles`、`TriangleBinding`、`MaterialRows` | 使用 `ti.geometry` 同名入口。单构形使用 `MaterialRows.from_fields`。多世界适配遵循 `WorldSurface` 的版本约定 |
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

## 局部几何与微分

`ti.geometry.hinge` 和 `dihedral_angle` 分别按壳体共享边与有序链解释四点。
`hinge_jvp`、`hinge_vjp` 接受两种结果。原始角与相对角的有效位分别对应各自的分支。
[`ti.geometry.curve`](geometry_integration.md#discrete-curves) 为有序三维折线提供线段、转角、转角向量和微分。
`turning_angle` 与 `dihedral_angle` 的原入口保留。`turning_vector` 沿 u−v，模长等于转角。
同向时标量角不可微，向量微分仍有效。反平行时检查各自的 `smooth`，不能把屏蔽结果当成零导数。
`principal_stretches` 直接接收 3×2 变形梯度。
[参数、方向与退化判据](geometry_integration.md#local-geometry)也适用于冻结后换参。

## 新增的双姿态凸包距离查询

`ti.geometry.convex_distance_bounds` 在设备上求两个闭凸包在指定姿态下的无符号距离界。
输入是局部点集，点集的凸包可退化为点、线段或平面。两个姿态由调用方在同一时刻求值。
函数不写回姿态，不申请工作区，也不返回首次接触时间或穿透深度。

```python
# 在 @ti.kernel 或 @ti.func 内调用，R 为局部到世界的正向矩阵。
span_a = ti.Vector([start_a, count_a, stride_a])
span_b = ti.Vector([start_b, count_b, stride_b])
state, lo, hi, axis, a, b, ia, ib, w, calls, reason, error = (
    ti.geometry.convex_distance_bounds(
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

## 从旧命名空间迁移

新代码可以使用 `from taichi_forge.geometry import camera, shell, sliding`。
下面六个入口和上文的 `convex_distance_bounds`、`cylinder_path` 都保留原导入方式。

| `ti.geometry` 下的入口 | 使用约定 | 回归文件 |
| --- | --- | --- |
| `camera.unproject` | 调用方须保证标定圆盘内单射。仅使用 `valid` 为真的解。雅可比固定光轴深度，收敛残差无法证明全域唯一。 | `test_geometry_camera.py` |
| `shell` | 用 `shell.HingeTable` 构造定向拓扑。检查非流形、绕向和退化状态。原始角与相对角分别检查距割线 1e−4 弧度的保护区。 | `test_geometry_hinge.py` |
| `Tri3` | 参考位置改动后 `rebase`，当前位置改动后 `update`。两者都使旧投影失效，需再次调用 `project`。 | `test_geometry_tri3.py` |
| `WorldSurface` | 每个世界由单一写者在位置全部写完后发布。使用前检查版本及活动状态。版本耗尽后重建视图和依赖表，禁止复用旧命中。 | `test_geometry_world_surface.py` |
| `SphereBlocks` | 仅支持 f32，每次位置或中心改变后调用 `prepare`。预留 W × Q × ceil(F / block) 个部分结果，测量整帧时要包括准备成本。 | `test_geometry_world_surface.py` |
| `sliding` | 调用方提供已选特征及版本标记。微分固定选中分支，在等距、等深、接缝和掠射附近须先检查选择和状态。 | `test_geometry_sliding.py` |

`Tri3` 的 `projection_current` 是宿主端状态。`value, mass, normal = view.projection`
返回原有字段，未投影或几何更新后会报错。兼容用法 `view.value`、`view.mass`、`view.out`
和先前取得的引用仍指向可复用缓冲区。直接修改借用的字段时，调用方仍须通知视图。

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

在 `forge-v0.7.2` 中，`ti.linalg.experimental` 有 16 个导出，`ti.algorithms` 有 14 个带
`experimental_` 前缀的函数。当前源码保留这些兼容名称，常规入口见
[求解计划](linear_operator.zh.md)和[通用算法](native_algorithms.zh.md)。
当前源码使用 `ti.ndarray_view` 和 `ti.ResourceScope`，原路径保留。已弃用的 `ti.experimental.real_func` 继续指向 `ti.real_func`。
