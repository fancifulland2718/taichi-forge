# 稀疏 Runtime 与线性代数

> 适用范围：当前源码文档。请按安装版本核对[版本与安装说明](index.zh.md#版本与安装)。

[English version](sparse_runtime_and_linear_algebra.en.md)

## 设计范围

稀疏工作并不局限于 MPM，它覆盖物理引擎常用的两个不同层次：

1. **空间稀疏存储与装配**：pointer、bitmasked、dynamic、hash SNode，active-block
   遍历，以及 contact/adjacency 构造。
2. **代数稀疏算子与求解**：CSR/BSR pattern、SpMV、直接分解、CG、MINRES 和
   BiCGSTAB。

应当把两层分开。坐标仍在动态激活时，可变空间 SNode 很有用；活动坐标取得稳定
DOF 后，反复执行的线性求解迭代通常应消费紧凑 CSR/BSR 数组或 matrix-free
operator。每轮 Krylov 迭代重新做 SNode listgen、pointer chasing 或 hash probe，
往往同时损失内存局部性和可预测开销。

## 推荐的端到端流程

典型 implicit simulation、constraint solve 或 pressure projection 可按以下流程组织：

1. 在 dense field、sparse SNode 或应用自有数组中装配空间状态。
2. 条件允许时，先统计 active row、block 或 constraint 数量再分配。
3. 分配紧凑、稳定的 DOF 编号。
4. 发布一个通过验证的 CSR/BSR pattern 或 matrix-free operator generation。
5. 拓扑未变时只更新数值。
6. 根据算子的数学类别选择 solver，而不是只看 storage format。
7. 只有拓扑变化时才重建 pattern 和 symbolic analysis。

该流程同样适用于 pressure Poisson、mass-spring、implicit FEM、implicit MPM、
rigid-body constraint 和普通稀疏线性方程组。

## 构造路径

### 使用 `SparseMatrixBuilder` 做 triplet 装配

在 Taichi kernel 中逐项创建稀疏拓扑时使用 builder：

```python
import taichi_forge as ti

ti.init(arch=ti.cpu)

n = 4
builder = ti.linalg.SparseMatrixBuilder(
    n, n, max_num_triplets=12, dtype=ti.f32,
    storage_format="row_major",
)

@ti.kernel
def assemble(A: ti.types.sparse_matrix_builder()):
    for i in range(n):
        A[i, i] += 2.0
        if i + 1 < n:
            A[i, i + 1] += -1.0
            A[i + 1, i] += -1.0

assemble(builder)
A = builder.build()
```

当前合同：

- `max_num_triplets` 是插入硬预算；超出时会报错，不会请求无界扩容。
- builder kernel 当前支持 `+=` 和 `-=` 插入。
- `build()` 生成 scalar compressed storage；传入非 CSR 的
  `_format` 会被拒绝。BSR 应使用 `SparsePattern.bsr()`。
- CPU 支持 `f32`、`f64`；CUDA 和 Vulkan builder 支持 `f32`。
- CPU、CUDA、Vulkan 都执行 bounded insertion 验证；device builder 发布完整 matrix
  generation，不把未验证的 partial compressed array 暴露给用户。
- 复用 builder 不等于共享 fixed pattern。拓扑跨 step 稳定时应优先使用
  `SparsePattern`。

### Fixed CSR

row offset 和 column index 不变时使用 `SparsePattern.csr()`：

```python
import numpy as np
import taichi_forge as ti

ti.init(arch=ti.cpu)

row_offsets = ti.ndarray(ti.i32, shape=4)
column_indices = ti.ndarray(ti.i32, shape=7)
row_offsets.from_numpy(np.array([0, 2, 5, 7], np.int32))
column_indices.from_numpy(np.array([0, 1, 0, 1, 2, 1, 2], np.int32))

pattern = ti.linalg.SparsePattern.csr(
    rows=3,
    cols=3,
    row_offsets=row_offsets,
    column_indices=column_indices,
)

values = ti.ndarray(ti.f32, shape=7)
values.from_numpy(np.array([2, -1, -1, 2, -1, -1, 2], np.float32))
A = pattern.matrix(values)

# 保留 pattern，只按 compressed order 替换数值。
values.from_numpy(np.array([4, -2, -2, 4, -2, -2, 4], np.float32))
A.update_values(values)
```

index 数组必须是当前 runtime 拥有的一维 scalar `ti.i32` ndarray；每行
column index 必须有序、唯一且在范围内。不直接接受 NumPy 数组；请显式复制，使
host/device transfer 保持可见。

从同一 pattern 创建的 matrix 共享 immutable index storage，但各自拥有独立 numeric
value buffer。`update_values()` 要求 stored scalar 数量与 compressed
order 不变，它不会改变拓扑。

### 设备端固定坐标与浮点输入检查

坐标固定而系数变化时可在设备上保留[贡献到位置的映射](forge_api_reference.zh.md#固定拓扑的设备端-coo-装配)。
更新的输入仍是原贡献序列。已按压缩位置排列的系数则可直接使用相应压缩值接口。

一个 CUDA f32 复现是在 2×3 块的首分量用原始位型 `0x00000001` 写入最小次正规数。
先确认设备回读的位型，主机浮点转换也可能冲零。实测在一次数值更新的 PTX 中，
清除符号位再检查幅值被优化为 `abs.ftz.f32`，使本应返回 3 的更新返回 0。
单独测试同一判断函数时未复现。按原始指数位和尾数位分别检查后，该更新正确拒绝输入。
这只说明该生成路径，不能据此推断所有 CUDA 位转换均如此。编译器或 FTZ 设置变化时用
[分次更新回归](../../tests/python/aot/solvers/test_aot_device_coo_pattern.py)复查，再决定是否需要更广的后端改动。

### Fixed BSR

2D/3D nodal DOF 或 6-DOF rigid body 等天然小型 dense block 应使用
`SparsePattern.bsr()`：

```python
pattern = ti.linalg.SparsePattern.bsr(
    block_rows=number_of_nodes,
    block_cols=number_of_nodes,
    block_size=3,
    row_offsets=block_row_offsets,
    column_indices=block_column_indices,
)

# values 按 block-row-major 排列，block 内 scalar 为 row-major。
A = pattern.matrix(block_values)
A.update_values(next_block_values)
```

当前支持 2 至 12 的方形 block size。rectangular BSR operator 可执行 SpMV，
但 stored-matrix solver 要求 square operator。不要只为复用 BSR 而把 mixed KKT
field padding 成统一 block size。

## Matrix operation 支持面

`SparseMatrix` 会明确拒绝不支持的操作，不会静默转换 format，也不会把 GPU
matrix 复制到 host。

| Matrix/provider | values | ndarray SpMV | value update | element/algebra operation | stored solver |
| --- | --- | --- | --- | --- | --- |
| CPU mutable Eigen CSR/CSC | `f32`、`f64` | 支持 | provider-dependent mutable path | 完整 scalar operation set | direct、CG、MINRES、BiCGSTAB |
| CPU fixed CSR | `f32`、`f64` | 支持 | 支持 | read-only narrow operation set | CG、MINRES、BiCGSTAB |
| CPU fixed BSR | `f32`、`f64` | 支持 | 支持 | 不支持 element access 和 matrix-matrix algebra | CG、MINRES、BiCGSTAB |
| CUDA scalar CSR，含 fixed CSR | `f32` | 支持 | fixed pattern 支持 | 受支持 CUDA scalar subset | direct、CG |
| CUDA fixed BSR | `f32` | 支持 | 支持 | narrow BSR operation set | CG |
| Vulkan scalar/fixed CSR | `f32` | 支持 | fixed pattern 支持 | narrow Vulkan scalar subset | 无 |
| Vulkan fixed BSR | `f32` | 支持 | 支持 | narrow BSR operation set | 无 |

上述 fixed provider 都允许 `A @ x` 接受 scalar Taichi ndarray。NumPy 和
field SpMV 是 CPU Eigen 的便利路径，不能当作可移植 GPU input 合同。

vector 输入和返回值所有权同样取决于 provider。CPU stored iterative solver 接受
NumPy array 或当前 runtime 的 scalar Taichi ndarray；CUDA `SparseCG` 要求 scalar
Taichi ndarray，并返回 Taichi ndarray。direct solve 在 CPU 上接受 NumPy、field 或
ndarray RHS；CUDA 文档路径要求 Taichi ndarray。shape 与 dtype 必须与 matrix 精确
匹配，不执行隐式 host fallback。

### 有符号谱与重根子空间

对角块为 [[0,2],[2,0]]、[[1,−1],[−1,1]] 的四阶实对称矩阵在 CPU f32 下给出近似奇异值
(2,2,2,0)。绝对值相同的正负方向混在同一奇异子空间，薄 SVD 的零列也不能直接作为零模态。
[对称分解](../../python/taichi_forge/linalg/_device_eigh.py)在这个例子中得到 (−2,0,2,2)。
[重放用例](../../tests/python/aot/libraries/aot_device_eigh_probe.py)对重根比较两列外积之和，
并在 (−0.5, 0.5) 之间选择零模态，避免依赖某个基的方向或精确等零。

旋转的绝对停止阈值随矩阵最大元素调整。若两个小特征值间隔接近全局舍入误差，
残差小也不保证能分别识别两列。当前以完整子空间消费为主，未引入逐根相对精度估计。
若需要在紧密谱簇内放置端点，应以高精度参考重查谱间隙与投影误差。

### 相关列与数值秩

[小矩阵 SVD](../../python/taichi_forge/linalg/_device_svd.py)分开处理旋转时的消去和解算时的相对截断。
用全 1 的 4×6 矩阵与四项全为 6 的单列右端，最小范数解的六项均为 1。
开发中曾在 CPU f32 上观察到精确相关列旋转后留下的微小残量反复参与旋转，最终报告数值失败。
现在仅当旋转中较小列的范数降至旋转前该列范数的 ε 倍或以下，才把这一列清零。
三端在此例均得到秩 1。另用对角元 2⁻⁹⁰ 和 −2⁹⁰ 验证，独立的小方向仍能保留。
[边界测试](../../tests/python/linear_algebra/test_device_svd.py)还覆盖大除数和同一右端内的不同尺度。

[重放用例](../../tests/python/aot/libraries/aot_device_svd_probe.py)的谱为 (1,1,2⁻¹⁰) 时，
默认阈值保留三项，rcond = 2⁻¹⁰ 时按严格大于只保留两项，原分解不变。
极近的相关列可能与舍入误差无法区分，rcond = 0 也不能恢复已消去的有效数字。
未为小矩阵路径增加高精度累加或误差估计。若需要区分接近工作精度的奇异值，
应以更高精度的独立参考重查保留子空间及解误差，避免只看重构残差。

同一重复列拟合输入与右端均乘以 2⁹⁰ 或 2⁻⁹⁰ 时，CPU 和 CUDA 的 f32 快速数学路径曾将
相同列间应为 1 的归一化内积算成无穷或 0，单列范数仍在表示范围内。现对归一化分量显式施加
单位向量的区间界后再相乘。另在归一化尺度到达上限时，提前检测范数超出表示范围的边界。
[快速数学测试](../../tests/python/aot/libraries/test_aot_device_svd.py)复用同一组普通和图用例。
未核实各后端最终指令。若优化器或浮点模式变更，重查等比缩放前后的谱、秩和解。

### 高矩阵拟合的精度边界

[设备 QR 示例](../../python/taichi_forge/examples/graph/device_qr.py)可直接复用正交因子。
[独立验证](../../tests/python/aot/libraries/aot_device_qr_probe.py)的单列用例取 ε = 2⁻¹³，
A 第一列全为 1，第二列为 (1, 1+ε, 1−ε, 1)ᵀ，右端为两列之差。Gram 矩阵右下项
4+2ε² 舍入为 f32 后为 4。实测 CPU f32 设备乘法得到的四项均为 4，Cholesky 在第二步
判退化。直接 QR 保留了第二列在第一列正交补中的分量。精确解为 (−1,1)ᵀ。
A 的二范数条件数约为 2.32×10⁴，解对舍入敏感，核对残差时也要核对解本身。

另将四行 (1,0)、(1,1)、(1,2)、(1,3) 同乘 2⁻⁹⁰，右端取 (2¹²⁷,−1,1,−1)ᵀ。
开发中在 CUDA 和 Vulkan 的 f32 路径观察到，按最大值直接除时变换结果全零，求解误报成功。
这一现象与 2⁻¹²⁷ 为次正规倒数一致。限制归一化除数并在回代中同比缩放大除数及分子后，
同例的正交变换保留大分量，解溢出报数值失败。未逐设备确认编译器具体指令。
当前实现面向小矩阵，极端动态范围仍可能损失小分量。若需要对接近秩亏的数据作可靠秩判断，
再评估带列选主元的分解及独立误差估计。

### 小型稠密系统的置换复用

[批量 LU 示例](../../python/taichi_forge/examples/graph/device_lu.py)的矩阵三行为
(0,2,1)、(1,1,0)、(3,0,1)，分解后原行顺序为 (2,0,1)。第二次换行须带上第一列
已写入的 L。该置换与其逆不同，适合同时检查两种求解方向。实测普通与转置求解
可以共用同一份因子，换右端的计划只有两次求解，见[独立核对](../../tests/python/aot/libraries/aot_device_lu_probe.py)。

由 PA = LU 得 Aᵀ = UᵀLᵀP。转置路径先解 Uᵀ，再解 Lᵀ，按原行号直接存放两步中间量，
省去末尾原地逆置换。当前实现用两两比较检查外部置换的唯一性，最坏 O(N²)，
无需额外设备数组。对大批单列、频繁复用的负载，这项检查可能占明显时间，尚未测量。
若实测占主导，再比较带独立工作区的线性检查，保留每次重放对可变置换的越界和重复检查。

### 无阻尼稀疏拟合的缩放与停止

三行依次为 (1,1)、(1,1)、(1,−1)，右端 (1,5,2)，权重 (1,3,0)。
CPU f32 正阻尼 μ=1 给出 (16/9,16/9)，无阻尼解为 (2,2)，残差平方和为 12。
同时缩放矩阵与右端时，初始梯度随比例的平方变化，固定绝对梯度阈值可能在零步误报成功。
[独立重放](../../tests/python/aot/solvers/aot_device_csr_min_norm_probe.py)用 2 的 ±80 次幂
（f32）及 ±600 次幂（f64）验证相同的解。另以同一列的三项 2²⁴、1、−2²⁴ 测试累加，
三端 f32 在右端为 1 时都解出该列为 1。

当前按槽作标量归一化，并在行点积和转置累加时补偿舍入。
列缩放或随意加入预条件可能改变秩亏解所对应的范数，未用于这条路径。
接近线性相关时，CGLS 仍受条件数平方和工作精度的影响。若需要区分紧邻舍入误差的方向，
应对照更高精度的独立参考，重查零空间投影和解误差，再评估带重正交的迭代方法。

### 矩阵数组的容量和元素布局

`examples/graph/tensor_arrays.py` 同时保留矩阵元素和独立的数组容量。用向量 (1, −1)、
按行排列的矩阵 ((1, 2), (3, 4)) 和偏移 (2, −1) 计算 v + C d，结果为 (1, 1)。
若误转置会得到 (0, −1)。检查总字节数无法区分四分量向量与 2×2 矩阵，检查外层总项数
也无法区分 2×3 与 3×2 的网格。应分别核对元素轴与每个索引轴，并按实际行宽访问。
本例只处理紧凑数组。若引入行间填充或外部存储，需重新核对步长、可达范围和所有权。

### 区分批量求解的输出容量和有效前缀

在 `examples/graph/array_shape.py` 中，三个槽各写六个反力汇总值。显式声明符号输出
`minimum=(18,)` 后，实测 CPU、CUDA、Vulkan 都能把同一图的输出从 18 项换成 23 项再换回。
多出的五项保持哨兵，17 项在计数派发写入前即被拒绝。存储互斥另外声明，不能据此推断数组长度。

主机计数也有相同边界。仅声明计数上限 65 的旧图在 CPU 绑定和归档准备时会接受 64 项输入，
未提交该短数组。加上端口下界后，即使请求零项也会拒绝。清理派发遍历整个目标，因此该例只有
归约的有效长度受计数限制。若以后改用间接下标或变长槽，要按实际寻址范围重查下界，
固定容量声明本身无法证明任意数据相关下标安全。

### 批量图求解之后的分组输出与别名

将批量求解节点和自定义反力汇总 kernel 串联，给汇总单独分配一个与 reaction 同形的输出。
未显式声明时，实测 CPU 独立归档对求解节点内部的数组记录互斥约束，但额外的普通派发输出与 reaction
没有这条约束。把二者绑定到同一数组时 prepare 能成功。如果先清零汇总目标，随后读取的反力便会被覆盖。

`examples/graph/device_laplacian_batch.py` 在求解和通量完成后复用 workspace 的第一段。
workspace 与输入、反力及标签已有互斥约束，汇总地址为槽偏移加局部标签。
该例不要求普通派发任意两端口自动互斥，额外计数请求与计数输出也须分别分配。
任意自定义派发可能允许原位运算，因此没有统一禁止别名。

对需要独立输出的用户，见 `examples/graph/array_disjoint.py`。在汇总前后使用同形数组，
声明 `builder.require_disjoint(reaction, injections)`，导出时为反力指定公开名 `support`。
实测 CPU、CUDA 和 Vulkan 在准备阶段拒绝把 `support` 与 `injections` 绑到同一块存储，
计数、求解及汇总均未写入。该声明不推断其他端口的读写关系。若将来支持外部视图，
还需检查不同导入句柄的所有者、生命周期和字节范围能否共同证明分离。

### 交换点绝对势的舍入与分量收支

孤立自由顶点取 d=1、u=2²⁵、b=1，数学解为 u+1。实测 f32 写回的绝对势无法保留这一增量。
从零初值计算的行尺度约为 2²⁵，相对容差 1e−5 足以容纳 1 的残差。
但实际交换量为 0，组内供给为 1，按收支尺度检查仍会报数值失败，输出清零。
保持绑定将 u 改成 8 后得到 x=9、交换量 1。见
`tests/python/sparse/test_device_laplacian_boundary.py` 的舍入用例。

同一用例也检查大给定点载荷不会放宽自由行停点。这里保留绝对势输出与实存值核对。
平移未知量可能改善中间运算，但转回原精度时仍可能丢掉势差。尚未验证额外存储相对势的接口。
若实际载荷和基准势跨越过大的量级，再对照高精度逐行收支研究表示方法。

### 正权连通性和被消去的平衡行

两个三点链 (0,3,5)、(1,4,2) 的边权均为 1。另给 (5,4) 一个零权槽，
顶点 6 孤立。载荷 [3,−3,1,0,0,−1,0] 的总和为零，结构分组也得到两个零和。
正权分量却有 +2 和 −2 的失衡。把桥改为 2 后两链可交换通量 2。实测
`device_laplacian_solve` 默认对原槽拒绝，改权后成功，撤桥再拒绝。
投影时原载荷与通量平衡的差包含每个顶点所移去的组均值。

另一最小例是权重 1 的边和载荷 [1,−1+2⁻²⁰]。实测 f32 固定第 0 点后，
第 1 行残差为零，第 0 行仍差 2⁻²⁰。令 rtol=0，atol 从 2⁻²⁰ 减半即拒绝。
这说明只验约化系统会漏掉原问题的误差。见
`tests/python/sparse/test_device_laplacian_solve.py` 的参考行用例。

分组阻止了跨组量级干扰，同组的顺序求和仍可能相消。极小正桥理论上还可能造成很大的势差，
即使分组正确也不保证有限精度收敛。当前未做条件数扫描或并行吞吐测试。
若实际规模或误差预算需要，再对照高精度逐行平衡检验补偿求和、缩放和预条件。

### 从边分组后再检查分量和

取边 (0,3)、(3,5)、(1,4)、(4,2) 与孤点 6，顶点载荷为 [3,−3,1,0,0,−1,0]。
只按每点及相邻点的最小号作键时，5 取 3，不能找到经 3 相连的 0。CPU f32 实测，
按这种键求和再回取为 [3,−3,1,3,−3,−1,0]。完整连通分量的组和为 [2,−2,0]，
全局和为零仍不能保证逐组为零。增加显式的零权重 (5,4) 后前六点连通，
撤掉后重新分开。若零权重表示断开，生产者应先过滤掉该边。

`tests/python/aot/algorithms/test_aot_device_csr_components.py` 还覆盖顶点顺序累加
[2³⁰,1,−2³⁰] 的情形。f32 的部分和会丢掉 1，f64 可保留。用相同顺序和精度复核，
不能从确定的归属推断实数和必然精确。当前验证面向小型变化图。大图并行归并及补偿求和
留待有代表性拓扑、规模和误差要求时评估，分组本身不决定源项修正或边界条件。

### 共享矩阵时按列验收

用 A=[[2,1],[1,2]]，三列为 (65536,65536)、(1,0)、(2,−2)，
零初值、CG 一步、atol=0、rtol=1e−5。实测中列解 (0.5,0)，残差 (0,−0.5)，
状态为 1。另两列成功。若改用整块 Frobenius 范数，相对阈值约为 0.927，
足以掩盖中列未过 1e−5 的事实。只增加中列一步即可通过。
用 `tests/python/aot/solvers/test_aot_device_csr_multi_solve.py` 复核，
其中还覆盖 GMRES(1) 跨周期限步、转置与停滞。

当前共享矩阵存储，每列单独检查前缀和建立搜索方向。
重复右端或零列不需要额外秩判断。块 Krylov 可能减少重复扫描，但需处理相关列、
已收敛列退出及独立预算。尚无吞吐对比，待有代表性列宽、相关性和资源约束后再评估。

### 有界正定二次型的停点

取 H=[[2,1],[1,2]]，b=(−1,2)，x≥0。CPU f32 实测，CG 解裁剪到 (0,5/3)
后第二分量仍有约 4/3 的梯度。把 H 当拟合矩阵配单位权和 μ=1，
有界拟合返回约 (0,0.5)。直接最小化 ½xᵀHx−bᵀx，从零一次坐标扫描得到 (0,1)，
完整梯度为 (2,0)，最大可行方向违例为零。拟合的二次项变成 HᵀH+I，
而单次裁剪未重新平衡有耦合的内点。

用 `tests/python/aot/solvers/test_aot_device_csr_box_qp.py` 可复核换值后离开边界。
另取 H=[11]、b=[13]、自由分量和零容差，CPU f32 中重复存入 13/11 时仍可能存在非零梯度，
应识别停滞。检验极小量时先用原始位核对输入，标量写入可能已把次正规数冲为零。
坐标扫描对病态耦合可能需要很多轮，当前只验证小型可分辨系统。等有代表矩阵和预算约束后
再评估加速方法，不能用步长小代替原梯度检验。

### 动态 CSR 的块内耦合

令 U=[[2,0],[1,1]]，V=[[1,0],[1,2]]，B=UUᵀ，D=VVᵀ，J=VUᵀ。
取 K=[[B,Jᵀ],[J,0]]，右端 (2,2,0,0)，零初值。
CPU f32 实测 MINRES 使用 P=diag(1/4,1/2,1,1/5) 两步后原残差范数约 0.45416。
改用 diag(B,D) 的 Cholesky 因子，变换后的算子为 [[I,I],[I,0]]，
第一步解约为 (0,1/2,0,0)，两步后接近 (0,0,1/2,1/2)，原残差范数小于 1e−5。
B 单独解 (2,2) 时，Jacobi CG 一步为 (0.3,0.6)，块 CG 一步为 (0,1)。

用 `tests/python/aot/solvers/test_aot_device_csr_block_cholesky.py` 可复核方向和存回残差。
这里块对应已知耦合，有限步收益依赖分组和尺度。自动选块还需要排序与变量语义，
暂缓到有明确分组约束、代表矩阵和分解复用频率时再评估。当前结果不推断端到端速度。

### 动态 CSR 的预条件与原残差

取 K=[[A,Jᵀ],[J,0]]，A=diag(4,64)，J=diag(2,4)，b=(2,8,0,0)，从零开始。
CPU f32 实测 MINRES 两步的原残差范数约为 1.046。外给 P=diag(1/4,1/64,1,4)
后，同一预算下约为 9.83e−7，解接近 (0,0,1,2)。乘子原对角为零，不宜直接取倒数。
S=√P 将 S K S 变成重排后的两个相同子问题。整体把 P 再乘 2⁻¹⁰⁰ 时，
初始 ‖Sb‖₂ 已小于 1e−12，原残差仍为 √68。零预算应报限步。

可用 `tests/python/aot/solvers/test_aot_device_csr_diagonal.py` 复核。
这个例子只说明给定尺度如何影响有限步近似。自动确定约束尺度需要额外物理信息，
待有单位和工况明确的输入再评估。秩亏最小范数拟合的列缩放可能改变原坐标下的解选择，
需先明确目标范数，不能直接套用方阵路径。

### 动态 CSR 的重启和零更新

对 A=[[0,−1],[1,0]]、右端 e₁ 和零初值，直接调用动态 CSR 的 BiCGSTAB，
CPU f32 实测首步分母为零，状态 3、完成 0 步。相同输入用 GMRES(2)，
第一步解仍为零，第二步得到 (0,−1)，转置方向得到 (0,1)。周期内第一次零更新
不足以判断停滞。GMRES(1) 在此例中整周期无变化，继续按原残差重启会重复同一子空间。

可用 `tests/python/aot/solvers/test_aot_device_csr_gmres.py` 复核重启。
取 P(x,y,z)=(z,x,y) 和 A=I+P/2，右端和初值同上。GMRES(2) 两步后解为
(20,−8,0)/21，三步后真实残差范数约 0.10648。第三步已从新残差开始。
这两个小例只检查步数和返回语义。更长周期增加基向量存储和正交化成本。
若实际系统有反复停滞或工作区压力，再用其残差曲线和内存上界评估重启长度。

### 动态 CSR 的对称不定系统

[分块示例](../../python/taichi_forge/examples/graph/sparse_block.py)中的硬约束允许 H 为空。
对 J 的同一行，贡献按原存储次序合并到上、下两块。无需存储独立的转置。
每个上块行重扫 J 的有效前缀，另有向前定位源行的成本。
若重复扫描在实际负载中占主导，再比较显式转置索引与当前无额外工作区的实现。

[交换矩阵用例](../../tests/python/aot/solvers/aot_device_csr_block_probe.py)中，
矩阵两行分别为 (0,1)、(1,0)，右端 (1,0)，零初值。首个搜索方向与其像正交，
BiCGSTAB 首步投影分母为零。MINRES 第一步的最小残差解仍是零，第二步得到 (0,1)。
因此不能沿用 CG 的单步停滞判断。[设备实现](../../python/taichi_forge/linalg/_device_csr_minres.py)
用 Lanczos 三项递推与逐列正交变换，工作区为两段基向量存储和两段解方向存储。
每步计算一次矩阵作用并用存储精度另算真实残差，时间与阶数加有效条目数成正比。
有限精度下不保证在阶数步内收敛。未做重正交、预条件或奇异最小范数扩展。

[批量重放](../../tests/python/aot/solvers/aot_device_csr_batch_block_probe.py)把交换矩阵与约束系统放在同一批。
一步预算耗尽时交换槽保留残差 (1,0)，求解状态为 1，下游为 5，邻槽仍收敛。
两步后交换槽收敛。批量求解保留 6 表示停用，用 7 表示递推无法继续。
在有显著尺度差异或接近奇异的系统上，短递推可能丢失正交性。若真实残差反复未达标，
先检查对称存储和初值分量对应关系，再对照更高精度结果。当前不提供奇异系统最小长度保证。

### 组合与消元的输出容量

[线性组合与消元](../../python/taichi_forge/linalg/_device_csr_system.py)复用逐行有序插入。
[单槽用例](../../tests/python/sparse/test_device_csr_system.py)将两张各有四条重复项的表合并成一项。
[消元用例](../../tests/python/aot/solvers/aot_device_csr_system_probe.py)中，一张三阶空表在全约束时需要三个对角位。
因此原表有效长度不能充当消元容量上限。一般可按原表容量加阶数预留，仍需满足字节上限。
已知结构时直接按自由子块不同位置数加固定行数预留。

对每行 p 条参与插入的输入和 z 个不同输出列，查找与移动上界为 O(p log(1+z) + z²)，
另计前缀核验、固定列修正及清尾。两步没有额外工作表。若实测长行移动主导成本，
可再评估为已排序输入采用双路归并。本例只验证通用乱序输入的语义，未评估大规模吞吐。

### 动态 CSR 的显式乘积

[设备乘积](../../python/taichi_forge/linalg/_device_csr_product.py)逐行插入不同列。
设输出行 r 有 pᵣ 条乘积路径和 zᵣ 个不同列，按二分查找和最坏移动估计，
行内工作为 O(pᵣ log(1+zᵣ) + zᵣ²)。另计输入校验、遍历和输出清尾。
转置左表会对每个输出行重扫左表，转置右表会对每个参与的左项重扫右表。
存储由三张 CSR 的行数、条目容量和可选对角权决定，无稠密中间矩阵。
小规模验证不提供吞吐结论。若实测重复扫描或移动占主导，再考虑转置索引或分行累加器。

[单槽用例](../../tests/python/sparse/test_device_csr_product.py)中，
左右各四项都落在同一个坐标，16 条路径只需一个槽。相反，一个有三个不同列的源行
就可能在加权乘积中生成九个位置。显式零权仍保留结构，不能据非零数值个数估计容量。
仅需一次作用时可连续使用稀疏乘稠密块。最小二乘场景仍可直接使用原有矩阵作用路径，
避免显式形成正规矩阵。

## Solver 选择与用法

### 能力总表

| Solver | 要求的 operator 类别 | CPU | CUDA | Vulkan |
| --- | --- | --- | --- | --- |
| `SparseSolver` | 取决于 LLT/LDLT/LU | mutable Eigen CSR/CSC，`f32/f64` | scalar CSR，`f32`；受文档列出的 CUDA factorization 限制 | 不支持 |
| `SparseCG` | 对称正定 | mutable CSR/CSC 与 fixed CSR/BSR，`f32/f64` | scalar CSR 与 fixed BSR，`f32` | 不支持 |
| `SparseMINRES` | 显式完整对称，允许不定 | mutable CSR/CSC 与 fixed CSR/BSR，`f32/f64` | 不支持 | 不支持 |
| `SparseBiCGSTAB` | 显式非对称 square matrix | mutable CSR/CSC 与 fixed CSR/BSR，`f32/f64` | 不支持 | 不支持 |
| `MatrixFreeCG` | SPD 应用 operator | field/kernel 路径 | field/kernel 路径 | backend/dtype 支持该 operator 时可用 |
| `MatrixFreeBICGSTAB` | 非对称应用 operator | field/kernel 路径 | field/kernel 路径 | backend/dtype 支持该 operator 时可用 |
| `ti.linalg.SolvePlan(method="cg")` | trait-qualified SPD stored/kernel/Graph operator | fixed CSR/BSR 与 composition，`f32/f64`；compiled provider 为 `f32` | fixed CSR、compiled provider 与 recordable composition，`f32` | fixed CSR/BSR、compiled provider 与 recordable composition，`f32` |
| `ti.linalg.SolvePlan(method="pcg")` | trait-qualified SPD operator 与 preconditioner | CSR Jacobi、BSR block-Jacobi 或 fixed-linear operator，`f32/f64` | CSR/BSR 内置项或 recordable compiled/composed A/M，`f32` | CSR/BSR 内置项或 recordable compiled/composed A/M，`f32` |
| `ti.linalg.SolvePlan(method="minres")` | trait-qualified self-adjoint、使用时 nonsingular 的 operator；若有 preconditioner 则必须 SPD | 兼容 provider 支持 identity，fixed CSR/BSR 另支持 Jacobi/block-Jacobi，`f32/f64` | fixed CSR/BSR 或 compiled provider，支持 identity、内置项或兼容 fixed-linear preconditioning，`f32` | fixed CSR/BSR 或 compiled provider，支持 identity、内置项或兼容 fixed-linear preconditioning，`f32` |
| `ti.linalg.SolvePlan(method="bicgstab")` | 一般 square operator | 任意受支持的 CPU provider，`f32/f64` | fixed CSR/BSR 或 compiled A/M，`f32` | fixed CSR/BSR 或 compiled A/M，`f32` |
| `ti.linalg.SolvePlan(method="gmres")` | 一般 square operator；fixed restart 1–32 | 任意受支持的 CPU provider，`f32/f64` | fixed CSR/BSR 或 compiled A/M，`f32` | fixed CSR/BSR 或 compiled A/M，`f32` |
| `ti.linalg.SolvePlan(method="fgmres")` | 一般 square operator；有限 cyclic variable-linear action table；fixed restart 1–32 | 兼容 CPU A/actions，`f32/f64` | 兼容 device-native A/actions，`f32` | 兼容 device-native A/actions，`f32` |

Taichi 不会从 CSR/BSR shape 推断 symmetry、definiteness、nullspace 或
conditioning，这些数学合同由调用方负责。

### 绑定 runtime 的 LinearOperator

`ti.linalg.LinearOperator` 使用统一 capability 与 lifecycle 合同覆盖 fixed
stored CSR/BSR、compiled-kernel 和 compiled-Graph apply。公开 vector operand 接受一维
scalar Taichi ndarray 与合格的 compact root-dense Field；Graph provider 会直接绑定后者，
不做 staging。数学性质通过 `OperatorTraits` 附加；SPD 性质未知时，CG/PCG 会拒绝构造。
CPU 支持 `f32/f64` scale/sum/composition 以及现有 adjoint、block-diagonal 代数。
CUDA/Vulkan 在所有 child 都是 recordable provider 时下放 `f32`
scale/sum/composition，并使用持久或 Graph-owned device workspace；其他 GPU composition
明确失败，不执行 host fallback。

`ti.linalg.SolvePlan` 跨 RHS 调用保留 solver workspace，并返回同时包含 solution 与
完整 terminal state 的 `SolveResult`。CUDA/Vulkan 为 short-recurrence solver 支持显式的
  4 或 8 iteration host-check chunk；restarted GMRES 与 FGMRES 改在选定的 restart boundary
（1 至 32）观察状态，Vulkan 还支持 fixed-budget masked execution。两个 GPU
backend 使用相同的 absolute/relative true-residual 合同。该 API 不替代 mutable Eigen
sparse matrix 或 direct factorization；它为 fixed 与 compiled operator 提供
  provider-neutral MINRES、BiCGSTAB、restarted GMRES 与 variable-linear FGMRES，而旧 `SparseMINRES` 和
`SparseBiCGSTAB` 构造器保留 CPU stored-matrix 合同。provider ABI、所有权、
update generation、示例和精确 backend 矩阵见
[LinearOperator 与 SolvePlan](linear_operator.zh.md)。

### CG 与 preconditioner

```python
cg = ti.linalg.SparseCG(
    A,
    rhs,
    x0=None,
    max_iter=200,
    atol=1e-8,
    rtol=1e-5,
    preconditioner="jacobi",
)
x, converged = cg.solve()
if not converged:
    raise RuntimeError("CG 未满足残差合同")
```

收敛条件为：

```text
||b - A x||_2 <= max(atol, rtol * ||b||_2)
```

两个 tolerance 都必须有限且非负，并且至少一个大于零。`rtol=0` 保留此前
只使用绝对阈值的行为。

preconditioner 行为：

- mutable CPU matrix 保留 legacy Eigen diagonal 默认值；
- mutable/fixed CUDA CSR 在 `preconditioner=None` 时保留 identity CG，
  并为 `f32` 支持显式 `"jacobi"`；
- fixed CPU CSR 使用 Jacobi-PCG；
- fixed CPU/CUDA BSR 使用 block-Jacobi PCG；
- 不支持的名称或 format/backend 组合会明确失败，不会退化成其它 solver。

`update_values()` 之后，fixed CSR/BSR CG 会在下次 solve 前刷新 numeric
preconditioner，同时保留 immutable pattern 和 solve workspace。CSR Jacobi 保存
diagonal reciprocal；BSR block-Jacobi 为 block size 2 至 12 保存 lower Cholesky
factor，并要求每个 diagonal block 都有限、对称且正定。CUDA 与 Vulkan 在 device 上完成
warm value-only refresh，保持 committed resource address 稳定，不经 host 传输完整 values
或 factor，也不分配 device memory。不合法的 block 会明确失败，不执行正则化或 fallback。

### 用于对称不定系统的 MINRES

显式存储的完整对称 KKT、saddle-point 或可能不定的 constraint matrix 应使用
`SparseMINRES`：

```python
solver = ti.linalg.SparseMINRES(A, rhs, max_iter=300, atol=1e-8, rtol=1e-5)
x, converged = solver.solve()
```

旧 `SparseMINRES` 路径仅支持 CPU 与 identity preconditioner。fixed 或 compiled
`LinearOperator` 应使用绑定 runtime 的 plan：

```python
operator = ti.linalg.LinearOperator.from_sparse_matrix(
    A,
    traits=ti.linalg.OperatorTraits(
        self_adjoint=True,
        singular=False,
    ),
)
plan = ti.linalg.SolvePlan(
    operator,
    method="minres",
    max_iterations=300,
    atol=1e-8,
    rtol=1e-5,
)
result = plan.solve(rhs)
```

`SolvePlan` 支持 CPU `f32/f64` 与 CUDA/Vulkan `f32`，默认使用 identity。
三端均可在 fixed CSR 上选择 `"jacobi"`，在 fixed BSR 上选择 `"block_jacobi"`。
CPU 在构建和刷新时要求逆对角元为有限正数或对角块对称正定。CUDA/Vulkan 还可通过
`LinearOperator` 或 `PreconditionerPlan` 提供兼容的 device-native fixed-linear action。
preconditioner 必须 SPD。该路径不提供 MINRES-QLP 或 minimum-length 语义，因此拒绝声明为
singular 的 operator。两个对称 off-diagonal half 必须一致地存储。matrix 为 square 或
diagonal 为正，都不足以满足
MINRES 合同。

### 用于非对称系统的 BiCGSTAB

旧 `SparseBiCGSTAB` constructor 用于显式 CPU 非对称系统：

```python
solver = ti.linalg.SparseBiCGSTAB(
    A, rhs, x0=None, max_iter=300, atol=1e-8, rtol=1e-5
)
x, converged = solver.solve()
```

runtime-bound fixed 或 compiled operator 应使用 provider-neutral plan：

```python
operator = ti.linalg.LinearOperator.from_sparse_matrix(A)
plan = ti.linalg.SolvePlan(
    operator,
    method="bicgstab",
    preconditioner="identity",
    max_iterations=300,
    atol=1e-8,
    rtol=1e-5,
)
result = plan.solve(rhs)
```

CPU 支持兼容的 `f32/f64` host-action provider；CUDA/Vulkan 支持 `f32` fixed
CSR/BSR 与 compiled provider。fixed-linear preconditioner 在右侧应用，不能声明为
singular，但不要求 PCG/MINRES 所需的 SPD trait。fixed stored identity plan 可重放
原生 iteration chunk，compiled A/M action 使用 direct submission。报告收敛前会检查
最终真实 residual，`breakdown_reason` 会区分 rho/alpha/omega failure。数值
breakdown 仍可能发生，也不能据此认定 matrix 属于对称不定；应在选择 solver 前完成分类。

### 用于非对称系统的 restarted GMRES

一般 square 系统需要 Arnoldi minimum-residual 方法，而不是 BiCGSTAB 的短 recurrence
时，可使用 restarted GMRES：

```python
plan = ti.linalg.SolvePlan(
    operator,
    method="gmres",
    preconditioner=inverse_operator,
    restart=16,
    max_iterations=160,
    atol=1e-8,
    rtol=1e-5,
)
result = plan.solve(rhs)
```

CPU 支持兼容的 `f32/f64` provider；CUDA/Vulkan 支持 `f32` fixed CSR/BSR 与
compiled kernel/Graph A/M。可选 preconditioner 是 fixed-linear 右 preconditioner。
每个 Arnoldi step 都执行两遍 CGS，并使用 multi-dot reduction 和 fused projection；
每个 restart boundary 都会校验原系统的真实 residual。

plan 预分配 `restart + 1` 个 basis vector。device identity plan 共持有
`restart + 5` 个长度为 `n` 的 vector，右预条件再增加一个。fixed stored identity
cycle 可使用 CUDA Graph 或 Vulkan command replay；compiled 与 preconditioned
provider 使用 direct native submission。

对于有界 variable-linear schedule，使用 `method="fgmres"`，并提供包含 1 到 32 个
action、`behavior="variable_linear"` 的 `PreconditionerPlan`。系统按 solve-global
scheduled inner slot 选择 `k % action_count`，跨 restart boundary 不重置。solve 进入时
会 pin 全部 generation，持久 `Z` basis 额外占用
`restart * n * sizeof(dtype)` bytes。CPU 支持兼容 `f32/f64` action；CUDA/Vulkan
支持兼容 device-native `f32` action，并使用 direct native submission。该路径不提供
nonlinear preconditioning、Python iteration callback、自动 restart 选择、block GMRES
或 singular minimum-norm 语义。

### 直接分解与 symbolic reuse

对于 direct solver 支持、拓扑固定且数值变化的 matrix，pattern 只分析一次，
每个新 numeric state 重新 factorize：

```python
solver = ti.linalg.SparseSolver(
    dtype=ti.f32, solver_type="LLT", ordering="AMD"
)

solver.analyze_pattern(A)
solver.factorize(A)
x0 = solver.solve(rhs0)

A.update_values(next_values)
solver.factorize(A)
x1 = solver.solve(rhs1)
```

`compute(A)` 等价于 analyze 后 factorize。只有完整 compressed index pattern
相同，`factorize(B)` 才能接受另一个 matrix object；拓扑改变后必须再次
`analyze_pattern()`。factorization 后更新 values 会使 factorization stale，
在重新 factorize 前 `solve()` 会拒绝执行。

CPU 支持 LLT、LDLT、LU 和 AMD/COLAMD ordering。旧 CUDA `cusolver_sp` 路径
支持 scalar CSR `f32`、LLT（正定）和 LU，以及 AMD/COLAMD 排序。
COLAMD 在 analysis 时使用 host pattern 计算，数值实现仍为 cuSOLVERSp。
旧 provider 对 `LDLT` 明确拒绝，不再静默执行 Cholesky。CUDA `LDLT` 的 `auto`
会在冷准备时检查 cuDSS 的可用性，不要求与不支持 LDLT 的 cuSOLVERSp 比较性能。
缺库、矩阵合同不符或计划创建失败时明确报错，不回退为 LLT。LLT/LU 的 `auto`
继续要求匹配的性能准入证据才会选择 cuDSS；没有证据时保留旧路线。
可用 `SparseSolver(solver_type="LDLT", provider="cudss", library_path=...)`
显式请求已有的 cuDSS 路线。LU 分解和求解使用厂商 host 实现，
每次传输 RHS 和结果。LLT 复用设备向量和描述符，LU 复用 host 向量；
refactorization 在容量足够时复用 workspace。成功分解前或数值失败后，
`info()` 返回 false，后续成功 refactorization 可以恢复。
Vulkan 没有 stored direct solver。

选中 cuDSS 后，`record_solve()` 委托其已有的 recording/export 路径，AOT 保存实际
选中的分解类型和矩阵数据；消费端配置独立安装的厂商库，不重新做性能选择。
`provider_status()["admission"]["reason"] == "required_factorization_capability"`
表示 LDLT 因算法能力选中 cuDSS，不代表已测得加速。

### CPU 直接求解的 Graph 与 AOT

成功分解后的 CPU Eigen solver 可以录制固定 factor：

```python
solver.compute(A)
builder = ti.graph.GraphBuilder()
builder.append_native(solver.record_solve(rhs="b", solution="x"))
graph = builder.compile()
graph.run({"b": rhs, "x": output})

module = ti.aot.Module()
module.add_execution_plan("solve", graph)
module.archive("solver.tcm")
```

`b/x` 必须为与 matrix 同 dtype、长度的独立 scalar ndarray。支持 `f32/f64`、
LLT/LDLT/LU、AMD/COLAMD 以及输入 Eigen CSR/CSC；普通根 Graph 可以多次使用同一
factor。RHS 和输出绑定可更换；源 matrix 改值、换 pattern 或
solver 重新分解后，需要重新录制。AOT 导出保存规范化 CSC 数据与数值策略，
消费端重建自己的 factor，已导出的包不受之后的源对象变化影响。

显式 AOT 的 `sparse_direct/plan` 资源接受 `rows`、`nonzeros`、`dtype`、
`implementation="eigen"`、`method`、`ordering`、`format="csr"|"csc"` 和
`phase="solve"|"refactor_solve"`。输入绑定为 `offsets/indices/values`；
索引沿用现有 i32 数值核心。`sparse_direct/solve` 通过 `plan` 与
`rhs_0/output_0` 等绑定和 `rhs_count` 指定一组 RHS；refactor 模式额外绑定
`values`，其顺序与原 compressed 数据一致，每次执行只为整组重做一次数值分解。
拓扑规范化和更新映射在冷准备时完成，不在重放时重建 triplet。

独立 runtime 和借用 runtime 都通过现有 prepared owner 管理资源；冷构造复制完
seed 后可释放 seed，factor 随依赖它的执行退休。已报告的 workspace 计数包含已知
matrix/permutation 存储，未包含 Eigen 的全部内部 factor 分配。这里没有新增
Vulkan 直接求解能力，也没有定义 solve 的自动伴随；可显式组合后续 kernel
梯度与适用的伴随方程求解。该 CPU recording 尚未接入 Python structured
Sequential 的 backend-command 路径。部署接口见 [独立 AOT SDK](aot_sdk.zh.md)。

### 旧 CUDA 直接求解的 AOT 重建

`provider="cusolver_sp"` 的成功 LLT/LU factor 同样可以通过上述
`record_solve()` 导出。普通 JIT 根 Graph 使用原生调用；其中 LU 明确保留
host 边界，不能放入要求无 host readback 的设备 recording。
导出包在消费端重建私有 CSR、ordering、factor 和 workspace，
不携带源 solver 的地址或厂商对象。

| AOT 操作 | CUDA 数值与执行合同 |
| --- | --- |
| `sparse_direct/solve` | 固定 `f32` LLT factor；设备 capture，可与前后 kernel 录入同一个 CUDA Graph，并支持独立 execution domain |
| `sparse_direct/solve_ordered` | 固定 LU 或 LLT/LU `refactor_solve`；使用默认 CUDA stream 的有序 host 调用，不能捕获进设备条件体或用于独立 execution domain |

资源沿用 `sparse_direct/plan`，选择 `implementation="cusolver_sp"`；
支持 `f32`、LLT/LU、AMD/COLAMD 和 CSR/CSC seed。索引仍是底层数值核心的
i32 表示。`solve_ordered` 的 RHS 分组和可选 `values` 绑定与 `solve` 相同；
数值更新沿原始 compressed 顺序，整组只分解一次。冷构造冻结规范化映射，
重复调用复用工作区，host 已有的规范化 values 不会上传后又下载一遍。

`native_operation_capabilities("sparse_direct_solve")` 报告 `cuda_capture`，
`sparse_direct_ordered_solve` 报告 `cuda_ordered`；具体方法、phase、绑定及
外部依赖仍在冷准备时检查。旧 cuSOLVER/cuSPARSE 动态库由用户安装，通过
现有进程动态库搜索路径定位；`Runtime.configure_library()` 不为该旧 provider
增加路径重定向，厂商库也不会加入应用 TCM。

seed 在冷复制完成后可释放。共享因子的可变 scratch 只能同时绑定一个
execution domain；同域内按现有提交顺序使用，释放全部执行租约后可重新绑定。
已排队的工作沿用 Forge 完成事件和退休顺序。数值失败不继续使用旧 factor；
失败的 prepared CUDA 执行应关闭并重新准备。workspace 统计是准备时的已知
matrix、映射和 core scratch，不包含全部厂商 factor 分配，也不是运行峰值；
首次 refactor 仍可能建立 factor workspace。

这里验证了独立与借用 runtime、固定/分组求解、父 Graph 导出、独立域、
关闭退休及后续 kernel 梯度与显式伴随方程；没有新增 solve 自动微分，
也没有将旧 provider 的 LU 改成设备算法。需要实际 LDLT 时使用前述 cuDSS 路线。

## Sparse SNode runtime 行为

Sparse SNode 遍历与分配遵循以下内存和执行规则：

- active-list index metadata 按需增长；
- traversal-list chunk 根据有界 workload estimate 自适应；
- ambient/inactive storage 与 active payload allocation 分离；
- traversal list 使用显式预算，CPU recycled payload 有上界；
- 正确保留 non-contiguous SNode slot；
- CPU sparse listgen 对大型 workload 使用确定性并行执行，并为稳定拓扑复用已生成 list；
- CUDA 合并重复 sparse activation 请求；
- Vulkan 对常驻 traversal list 设置上界，并随 Program 一起回收。

这些是实现优化，不代表 capacity planning 已经消失。pointer/dynamic/hash metadata、
allocator pool、listgen、旧/新 generation 并存、native plan、Graph cache 和 driver
allocation 仍然占用内存。中高 occupancy 下 dense 仍可能更合适。

SNode capacity 含义、overflow 行为和后端布局选择见
[稀疏布局选择指南](sparse_layout_selection.zh.md)。

## 生命周期、失败与所有权

- `SparsePattern`、`SparseMatrix`、builder、ndarray、solver 和
  preconditioner state 都属于一个 Taichi Program generation；`ti.reset()`
  会使它们失效。
- fixed pattern 持有 immutable indices，每个 matrix 单独持有 numeric values；共享
  pattern 不等于共享 values。
- value-only update 保留拓扑；count 或 order 改变时必须创建新 pattern。
- device builder overflow 与 SNode capacity overflow 都是明确错误。mutable SNode
  可能保留 overflow 前已经成功的 mutation；应 rebuild/clear，不能把失败更新当作
  transactional。
- unsupported backend/format 不会静默建立 Eigen shadow matrix，也不会把 GPU solve
  放到 host 执行。
- runtime Graph argument 应保持 generation-neutral；不要把 matrix、ndarray 或
  SNodeTree 的 native address 固化到长期应用状态。

offline-cache metadata 现在由进程持有的 OS advisory lock 保护。持久
`.lock` 文件是正常状态，不表示 cache 正忙；进程终止时操作系统自动释放
所有权。该修改不改变 compiled cache artifact 的独占创建语义。详见
[编译与缓存说明](cache_compile.zh.md#metadata-lock-生命周期)。

## 实际迁移清单

- 拓扑已知时，把每轮 sparse SNode 遍历改为 compact DOF 与 CSR/BSR。
- fixed topology 不再重复 triplet 构造，改用
  `SparsePattern.csr/bsr` 和 `update_values()`。
- 根据 operator 类别选择 CG、MINRES 或 BiCGSTAB。
- 使用 `rtol` 获得与 scale 相关的收敛条件，同时保留有意义的
  `atol` 下限。
- 只有完整 compressed pattern 相同时才复用 direct symbolic analysis。
- Vulkan 不提供旧 stored sparse solver class。provider-neutral `f32` MINRES 应使用
  `ti.linalg.SolvePlan` 与受支持的 fixed 或 compiled operator；同一路径也提供
  provider-neutral `f32` BiCGSTAB。
- 分别测量 payload、metadata、list/workspace、重叠 generation 和 driver memory。
- `ti.reset()` 后重建所有 sparse runtime object。

## 相关文档

- [稀疏布局选择指南](sparse_layout_selection.zh.md)
- [物理稀疏算子与求解器选择指南](physics_sparse_solver_selection.zh.md)
- [稀疏矩阵与 fixed pattern](../lang/articles/math/sparse_matrix.md)
- [线性求解器](../lang/articles/math/linear_solver.md)
- [Vulkan sparse SNode](sparse_snode_on_vulkan.zh.md)
- [Hash SNode](hash_snode.zh.md)
- [编译与缓存说明](cache_compile.zh.md)
