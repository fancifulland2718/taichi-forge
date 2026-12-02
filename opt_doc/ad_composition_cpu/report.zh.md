# K｜Forge 可微计算的第一个组合边界

**建议 0.8.x 先把一个 CPU 复合算子的 VJP 做对，让一次前向调用只有一个反向负责方，并能保留这次调用所需的数据。** 现有 Tape 已能把普通 kernel 和单个 native 算子接起来。但外层自定义反向与内部 native 反向会重复累加。即使只执行一次反向，重用索引或更新求解器系数也会让它对另一次前向求导。这两个问题都出现在 kernel IR 之外。

## 两个会改变设计的实验

**从节点采样速度。** 三个采样点按索引 `[0,0,2]` 读取速度，以 `[2,-1,3]` 加权。前向观测为 `-5.5`，反向应向重复节点累加，得到 `[1,0,3]`。下表每行都算出了相同的前向值。完整记录含 Tape 调用顺序。[CPU 原型](gather.py) · [实测数据](cpu.json)

| 前向执行与状态 | 实际速度梯度 | 原因 |
|---|---|---|
| kernel → 观测，或 CPU native gather → 观测 | `[1,0,3]` | Tape 逆序执行两个反向 |
| 自定义 VJP 包住 kernel gather | `[1,0,3]` | 外层负责整个 gather |
| 同一个 VJP 包住 native gather | `[2,0,6]` | Tape 同时记录外层函数和内部 gather |
| 单独使用 native，前向后把索引改为 `[1,1,0]` | `[3,1,0]` | scatter-add 读到下一步的索引 |
| 为本次调用保留索引副本，再改工作索引 | `[1,0,3]` | 反向使用前向的映射，本例仅复制 12 字节 |

`Kernel.__call__` 在 `grad_replaced` 内抑制录制。native gather 通过 `is_tape_active` 和 `record_callable` 插入自己的记录，这条路径只检查 Tape 与 native backward scope。记录持有数组引用。gather 的反向真正需要的前向值是索引，速度本身无需快照。若拓扑在反向结束前只读，就连索引复制也可省去。各个对照在进入 Tape 前单独清零 ndarray 的梯度缓冲。[kernel 入口](../../python/taichi_forge/lang/kernel_impl.py#L3297) · [native bridge](../../python/taichi_forge/algorithms/_autodiff.py#L58) · [gather 的记录与反向](../../python/taichi_forge/algorithms/_algorithms.py#L3721)

**两质量点的隐式弹簧步。** 把时间步因子吸收到刚度 $k$ 中，令 $A=M+kqq^T$，$M=\mathrm{diag}(2,1)$，$q=(1,-1)^T$，求 $Au=b$ 并观测 $L=c^Tu$。使用 Forge 固定 CSR、f64 CPU CG 和独立观测 kernel。把普通 `SolvePlan.solve` 直接放进 Tape，前向解正确，$\bar u=c$，但 $\bar b=(0,0)$。CPU 调用进入 C++ 求解器，只在这次 solve 执行期间 pin 算子，Tape 没有收到由解传回载荷的规则。[原型](spring.py) · [SolvePlan 调度](../../python/taichi_forge/linalg/_runtime.py#L6821) · [CPU CG 的 pin 与工作区](../../taichi/program/conjugate_gradient.cpp#L3083)

原型用现有 `grad_replaced/grad_for` 包住求解，在本次调用的参数槽中保存 $k$ 和伸长 $q^Tu$。反向从保存的刚度重建同一矩阵，解 $A^T\lambda=\bar u$，累加 $\bar b=\lambda$、$\bar k=-(q^T\lambda)(q^Tu)$。一般算子需要转置作用和系数收缩。此例因对称正定可复用 CG。显式 JVP 另解 $A\dot u=\dot b-\dot k\,q(q^Tu)$。它与 VJP 的内积均为 `-0.627768166090`，联合扰动载荷和刚度的中心差分为 `-0.627768166095`。[实测数据](cpu.json)

| 对刚度求导，$k=0.75$ | 导数 | 独立对照 |
|---|---:|---|
| 收敛方程的 VJP | −0.269896194 | 2 次 CG 收敛，与实跑前向的中心差分相差 $8\times10^{-12}$，原始及伴随残差均低于 $2\times10^{-16}$ |
| 保留原伸长，反向误用更新至 $k=4$ 的 plan | −0.081932773 | 同一 RHS、同一反向种子，只有求解矩阵改变 |
| 零初值、预算恰好 1 次 CG 的程序导数 | −0.099185512 | 对首步步长解析求导与单步程序的差分一致，真实残差为 0.1444 |

物理模型若定义为平衡解，收敛标准、病态性和伴随残差影响梯度可信度。若时间步本来就定义为固定次数迭代，初值、预条件与实际迭代也属于被求导的程序。逐步反传需要按步保留或重算 Krylov 状态，隐式反传则用一次转置求解替代这段历史。应由算法作者选语义并规定未收敛时的行为。光滑非线性残差 $F(u,p)=0$ 可沿同一路线使用收敛点的 $F_u^T\lambda=\bar u$ 与 $-F_p^T\lambda$，前提是局部根可微、雅可比可逆。固定接触集合内可条件求导。接触启闭或摩擦分支切换处，需要模型作者指定单侧导数、广义导数或光滑化目标。索引副本只能恢复选中的分支。

## 可复用的路径与取舍

| 候选 | 现有实现与适用条件 | 新工作与负责方 |
|---|---|---|
| 展开普通 DSL 调用 | 内联 `@ti.func` 的算术进入调用者 IR。每个 kernel 选择 AD 特化。反向用 `MakeAdjoint` 与局部 AD stack，前向用 `MakeDual`。Tape 记调用及实参并逆序调 `.grad`，FwdMode 在调用时传播 dual。 | 显式、可保留状态的子步直接复用。真正的 `@ti.real_func` 在梯度 kernel 里被前端拒绝。要保留函数边界，编译器才需要导数调用 ABI 和相应特化。局部 AD stack 也无法恢复被下一次 dispatch 改写的全局数据。[函数分支](../../python/taichi_forge/lang/kernel_impl.py#L394) · [IR 变换](../../taichi/transforms/auto_diff.cpp#L2435) · [Tape 与 FwdMode](../../python/taichi_forge/ad/_ad.py#L289) |
| 算子提供导数 | Python 复合函数已有自定义 VJP，native 有 backward record。在 FwdMode 下，其策略按能力退回 kernel 或显式拒绝。已有 FwdMode 测试表明，被 `grad_replaced` 包住的 kernel 执行 primal，外层没有对应的自定义 JVP 回调。 | AD 层负责一次记录、种子和梯度累加，算子作者提供 VJP/JVP 与所需前向数据。手写 JVP 可用方向差分及转置内积独立验证。求解器可在这层复用转置求解，额外工作是一遍伴随求解和参数收缩。[自定义反向](../../python/taichi_forge/ad/_ad.py#L545) · [FwdMode 对照](../../tests/python/test_ad_suppressed_kernel_mode.py#L9) |
| 显式反向 Graph / AOT | 普通 `Graph.run` 拒绝活动 Tape/FwdMode。CPU 显式 field 梯度 Graph 可运行。普通 JIT Graph 对需要梯度绑定的 ndarray 调用另有拒绝检查。AOT 可导出 `kernel.grad`，在执行计划中写明顺序、清零、种子与 gradient bindings。实跑的独立消费者和 borrowed runtime 均得到 $d(u^2)/du=2u$。现有 solve-plan 用例的反向到达求解输出 $u$。 | 固定步骤适合部署已知的前后向。要自动反转 Graph，Graph owner 还要处理写入和别名、实际分支、循环次数与前向状态版本。序列化现有计划不会自动产生 $\partial u/\partial b$。[Graph 入口](../../python/taichi_forge/graph/_graph.py#L20128) · [AOT 导出](../../python/taichi_forge/aot/module.py#L52) · [部署用例](../../tests/python/test_aot_solve_plan.py#L111) |

三个参考实现给出了不同层级的落点。Warp 的 `Tape.backward` 逆序处理 launch 和 callable，`record_func` 的数组列表用于梯度清零，保留旧值仍需调用者安排。JAX 将每次前向的 residual 与输出余切一起送给 `bwd`。其线性求解 JVP 组装 $\dot b-\dot A u$，反向要求 transpose solve。Enzyme 在 LLVM 调用点允许 augmented-forward 产生 tape 值并交给 reverse handler，适合函数 ABI 内的计算。Forge 的 Python launch 序列和运行时资源版本还需各自的 owner。三者仅作源码对照。[Warp 1.9.1](https://github.com/NVIDIA/warp/blob/v1.9.1/warp/tape.py#L118-L188) · [JAX 0.5.3 自定义 VJP](https://github.com/jax-ml/jax/blob/jax-v0.5.3/jax/_src/custom_derivatives.py#L841-L856) · [JAX 线性求解](https://github.com/jax-ml/jax/blob/jax-v0.5.3/jax/_src/lax/control_flow/solves.py#L353-L406) · [Enzyme 0.0.180](https://github.com/EnzymeAD/Enzyme/blob/v0.0.180/enzyme/Enzyme/CApi.cpp#L343-L370)

## 0.8.x 第一项工作的验收点

建议由 AD 与 primitive 维护者用 **gather → 加权观测** 打通一条路径。外层接管 VJP 时内部 kernel 与 native 服从同一录制决定。使用普通 native 时保留其现有反向。每次调用明确选择只读借用、保存所需值，或用可复现的前向输入重算。在同一 Tape 上调用两次、两次之间重用工作索引，验收两次贡献恰好各累加一次。这样即可判断现有 Tape record 是否够用，再决定是否值得公开 residual 或 JVP 接口。

算子若需外部句柄或数值代际，留给 **L** 的问题是现有 provider 能否让同一代资源存活到反向完成，何时释放，失效时如何报错。求解器 owner 决定重建、保留还是重算。一般系统中，保存解通常只需一个状态向量，但保留算子或因子分解可能远贵于它。重放则要求边界输入、随机性及分支选择均可恢复。哪种更便宜取决于真实步数、更新频率与可用内存。本次只量了数值正确性。

## 复现与版本

固定源码为 `origin/master@c1d7167a5e84483f4b4c3f5a29936b1a1d0ee9cd`。执行使用 PyPI 上 0.7.1 的前端与 runtime（原始 wheel，原生提交 `b832fadd`），Python 3.12.14、LLVM 20.1.7、Linux x64 CPU。两版的 Tape、native AD bridge、SolvePlan、CPU CG 与 `auto_diff.cpp` 文件相同；当前主线另有编译流水线变化。Cloud 有 4 核配额和 16 GiB 内存，C++ 小程序可编译、链接及执行。未发现 GPU 设备节点，未配置 CMake/Ninja/LLVM 开发工具。实验使用发行二进制，未重编主线。

从分支根目录在空 venv 中运行下列命令。两个原型会核对数值并输出数据，随后执行仓库的 23 个 CPU 用例。原型特意断言了 0.7.1 的反例，以便未来行为变化时发现差异。[复现脚本](reproduce.sh) · [完整测量与环境](cpu.json)

```bash
python -m pip install taichi-forge==0.7.1 taichi-forge-runtime==0.7.1 pytest pytest-rerunfailures pytest-xdist scipy
bash opt_doc/ad_composition_cpu/reproduce.sh
```
