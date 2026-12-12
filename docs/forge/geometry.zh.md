# 固定拓扑的几何查询（原型）

从仓库根目录运行 [四面体示例](../../python/taichi_forge/examples/features/tet_contact.py)。使用当前分支的 Python 包与配套原生库，最后一个参数可选 `cpu`、`cuda` 或 `vulkan`。

```sh
python python/taichi_forge/examples/features/tet_contact.py cpu
```

```python
import taichi_forge as ti

ti.init(arch=ti.cpu)
mesh = ti.geometry.Mesh([[0,0,0], [1,0,0], [0,1,0], [0,0,1]], [[0,1,2,3]])
surface = mesh.boundary

@ti.kernel
def distance() -> ti.f32:
    q = surface.closest_point(ti.math.vec3(0.25, 0.25, -0.5), mesh.positions)
    return ti.sqrt(q.distance_squared)

print(distance())  # 0.5
```

## 存储和绑定

- `ti.geometry.Mesh is ti.Mesh`。输入是三维顶点和零基整数三角形或四面体。连接表保存独立的主机 i32 副本。四面体的 `mesh.cells` 在构造时上传，行号为输入单元 ID。第一次在 Python 侧取 `mesh.vertex_cells`（CSR 偏移与关联单元）、`mesh.faces` 或 `mesh.boundary` 时建立并缓存相应表。构建会分配 Field、上传数据并可能同步，不在热循环里做。
- 列表和 NumPy 位置转为 f32 并上传到自有 Field。已有零基一维 `vec3f` Field（稠密 AoS / SoA）或 `ti.Vector.ndarray(3, ti.f32, shape=n)`（AoS）直接保留原对象。二维标量 Ndarray 不自动打包。属性可用 `mesh.vertex_field(dtype)` 分配，也可直接把调用方的一维标量或向量存储传给插值和累加。调用方保证长度、顺序、可写性与生命周期，累加前按需清零。
- `mesh.with_positions(x)` 得到共享全部拓扑表的另一个构形。原地修改下一次调用可见。Field 捕获或 `ti.template()` 会绑定对象，换 Field 可能新增特化。动态换绑请把 `state.positions` 传给 `ti.types.ndarray(ti.math.vec3, ndim=1)` 参数，在 kernel 内显式传给查询。相同参数类型可以复用 kernel 和 Graph。不要靠重赋值 Python 闭包变量切换构形。
- 拓扑、编号映射和派生表按只读使用。改变连接或布局时新建 Mesh，重新取得依赖表并重建捕获旧表的 kernel / Graph。旧句柄只代表原拓扑。`ti.reset()` 后所有设备对象都要重建。

## 编号与数值约定

`cells`、`surface.vertices` 使用逻辑顶点 ID。若提供 `vertex_map[g] = r`，则位置和属性第 r 行属于顶点 g。在 kernel 内调用 `mesh.cell_indices(i)` 可取四个物理行，MeshTaichi 已重排的属性代理直接按逻辑编号访问。`surface.indices(i)` 已返回物理行，查询、`interpolate(hit, values)`、`scatter_add(hit, value, output)` 都使用这一映射。没有映射时查询直接索引。

三角网格的 `faces` 保留输入顺序，`source_cell` 为 -1。四面体的全部面按排序后的逻辑顶点三元组字典序编号，方向取首个关联单元诱导的方向。`boundary` 仅含出现一次的面，输入四面体须一致正向才能保证朝外。顶点移动或单元翻转不会自动改绕序。拒绝多于两个单元共享的面和空边界，不修复无效网格。

`hit.index` 是被查询面表的紧凑行号。`hit.face == surface.source_face[hit.index]` 是全部面 ID，`surface.source_cell[hit.index]` 是源单元 ID。导入四面体时，全部面编号独立于 patcher 的面编号。结果只与产生它的面表配用。`hit.weights` 对应有向三角形的三个角，速度、颜色与力分配可共用。每个点顺序穷举，外层可并行遍历查询点。计算所得平方距离相等时取最小全部面 ID。

`ti.geometry.closest_point_triangle(p, a, b, c)` 可独立在 DSL 中调用，返回 `point`、`weights`、`distance_squared`。循环选择最长边对顶点为起点，先求较长基向量的系数，在残差上求较短向量的系数，然后还原输入角序。面内沿法向直接投影，结果限制在顶点包围盒内。距离由这个点计算，插值使用权重。两种点在有限精度下可能有偏差。投影在面外或计算出的法向模平方为零时比较 AB、BC、CA 三条闭线段，平局取先者，零长边取起点。当前验证范围为常规尺度的有限 f32 数据，极端尺度仍可能溢出或下溢。

## MeshTaichi 与后续接口

保留 `load_meta`、`generate_meta`、`_create_instance`、旧 builder 和 `MeshInstance`。在支持 `ti.extension.mesh` 的后端，`Mesh.from_mesh_instance(model, model.verts.position)` 用一次 mesh-for 取得 CV 或 FV 的全局 ID，读回连接表并建立独立快照，不读回借用的位置。省略位置则复制文件中的初值。重排代理在索引和整表导入导出时应用 g2r，`get_member_field` 仍提供物理存储。普通几何路径不调用 mesh-for。

[回归测试](../../tests/python/test_geometry.py) 覆盖新路径的 JIT、Graph 与 MeshInstance 接入。体积与接触分成两次 dispatch，测试分别检查输出和原生重放计数。当前 Vulkan 单次 dispatch 会因 `insufficient_dispatches` 回退，单看 `Graph.run` 成功不能证明发生原生重放。旧 AOT Mesh 测试覆盖关系表、属性快照和后缀梯度。新几何的 AOT 导出和反向传播尚未验证。
[CUDA 最小复现](../../tests/python/mesh_local_vec3_probe.py) 可分别不加参数和加 `--local` 运行，对照旧 mesh-for 的向量属性缓存。在 4060 Laptop 的 CUDA 上，加开关会触发 `promoted_type` 的 f32 与 vec3 类型冲突。接入测试对标量属性使用 `mesh_local`，向量位置直接读取。

后续 BVH 需要按面表建立叶到源面映射、按构形更新包围盒和按距离下界剪枝的候选遍历。候选仍使用同一三角形函数，等距时不能提前剪掉更小的源面 ID。HashGrid 需要点 ID、位置、网格尺度、构形更新和按半径遍历候选的接口。两者的空间索引应随构形显式更新，不能仅按拓扑或地址缓存。


## 最近点数值对照

运行 `python benchmarks/geometry_projection.py --output projection.json`。每轮用 4096 组双面输入的六种置换，距离和属性分别核对。以量化后的输入在 CPU 做 f64 QR 或最小二乘。退化面权重不唯一，只比较可辨识的几何量和权重分区。原式在 ABC / ACB 顺序下，CPU 错面 2936 / 2936 次，4060 Laptop CUDA 和 Vulkan 各错 3197 / 3228 次。其余四种顺序均无错面。单用旋转、单用投影、两者合用和最终实现均无错面。

只做投影时 CPU 上命中点与权重重建点的最大距离仍有 6.29e-4。两者合用时这个量降至 4.15e-8，但最大权重误差仍为 1.19e-4。再用残差求第二个系数后，三后端权重误差均低于 1.2e-7。此结果只适用于该输入族。斜向、没有短边的近共线对照上，CPU 最大距离误差约 1.3e-6（间隙约 1e-5），最大重建偏差约 1.7e-5。此时两个基向量仍近乎平行，不能据此保证任意薄面的接触排序。

每批 24576 组双面计算，预热后交错顺序，41 组各 10 次调用后同步。原式、旋转、投影、合用、公开实现的每次中位耗时（微秒）依次为 CPU 198/227/189/225/301、CUDA 106/106/108/106/110、Vulkan 78/77/79/77/78。包括启动和结果写入，GPU 小批次受提交及频率波动影响。消融保留边分支，输入均为面内点。


## 并发与换绑

[并发测试](../../tests/python/test_geometry_scatter.py) 固定命中与权重，4096 个点落在同一面或两张共享顶点的面。CPU、CUDA、Vulkan 上可精确表示的载荷逐顶点零误差。随机 f32 载荷与逐顶点 f64 累加相比，三次执行的最大分量误差低于 8.2e-5。GPU 结果随顺序有小幅变化。另查合力、偏心力矩和虚功。虚功使用设备插值速度，也包含插值舍入。

运行 `python benchmarks/geometry_binding.py --output binding.json`。仅换位置 Ndarray，输出游标在设备递增。查询与插值两次 dispatch，每次提交前后读累计计数，省略零增量和计时字段。变形 kernel 预热后单独计数，每组三次后才读回。首个 JIT 新编译两个函数，Graph 在 JIT 之后构建。CPU 走 ordinary。4060 Laptop 的 CUDA 首轮 A/B/A 捕获两次、等待两次、重放一次，热态换绑三次 exact replay。Vulkan 首轮记录一次、修补重放两次，热态换绑重放一次、修补重放两次。两者固定 A 和原地变形各自的窗口均为三次原生重放，回退原因均为 none。热窗口未观测到额外编译、程序同步、后端等待或计数器覆盖的传输。记录和槽复用随运行时状态变化，按每次实际路径解读。
