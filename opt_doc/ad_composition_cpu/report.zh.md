# K｜Forge 可微组合的机制缺口与 0.8.x 选择

**建议把 0.8.x 的首批研究投入放在两个可以独立推进的方向：一是让复合调用的 VJP 在可变存储上正确组合，二是让物理残差提供求解器可直接使用的线性化作用。** 前者修复已有梯度可能无声翻倍的问题。后者扩展能力，即使暂时没有通用 ndarray 前向 AD，也能让 Newton 步、灵敏度和伴随共用同一线性化点。还有一项独立的编译器候选：保住普通设备函数在自动提升前后的可微性。部署侧已有相当强的显式前后向能力，是否投入动态 Graph AD 可由实际部署需求单独决定。

## 一、谁执行反向，反向读哪个时刻的值？

以采样力或速度为例，三个采样点从节点 `[0,0,2]` 取值，观测权重为 `[2,-1,3]`。复合函数接管整体 VJP 时，内部采样应该只贡献一次。另一个常见需求是两步复用目标数组。两者前向都很容易算对，反向失效的原因却不同。[采样原型](gather.py) · [覆盖原型](mechanism_cpu.py) · [采样数据](cpu.json) · [覆盖数据](mechanism_cpu.json)

| CPU 实测 | 预期 | 实际及原因 |
|---|---|---|
| 普通 native gather，随后用另一个 kernel 计算观测 | 输入梯度 `[1,0,3]` | 正确。Tape 逆序执行观测与 gather 的反向。 |
| 同一自定义 VJP 包住 gather | `[1,0,3]` | 包住 DSL kernel 正确，包住 native 得 `[2,0,6]`。Tape 中同时出现外层和 native 两条记录。 |
| 前向后把同一索引缓冲改为 `[1,1,0]` | `[1,0,3]` | 普通 native 反向得 `[3,1,0]`。仅保存本次三个 i32 索引就恢复正确梯度。 |
| 两个独立分派依次写 `y=2*x`、`y=3*z`，只观测最终的 `y` | `(∂L/∂x,∂L/∂z)=(0,3)` | DSL store 得 `(0,3)`，native transform 得 `(2,3)`。两者前向均为 15。这个 ndarray 探针探索扩展到重复覆盖时的要求。现有全局 field 的 AD 合同限制重复写入。 |

**候选 A · 复合调用的录制所有权。** `grad_replaced` 在调用前插入外层记录，用一个动态作用域标志抑制内部 kernel。`native_autodiff_method` 选择执行方法，native bridge 则查看活动 Tape 和 native backward 深度。调度到哪个后端、是否在为外层执行 primal、谁拥有导数，是三种不同的决定。适合由 AD 与 primitive 维护者共用现有 Tape 作用域，使外层接管时内部只执行 primal，独立使用的 native 仍登记自己的反向。完成前向后再确认记录有效，避免调用者在 Tape 内捕获失败后消费半次调用。最小验收是在同一 Tape 混用 kernel、native 和两个外层调用，每个成功调用只反传一次。改动范围集中在 Python 调度和记录入口。[外层包装](../../python/taichi_forge/ad/_ad.py#L579) · [kernel 入口](../../python/taichi_forge/lang/kernel_impl.py#L3297) · [native 策略与录制](../../python/taichi_forge/algorithms/_autodiff.py#L85) · [Warp 与 Dr.Jit 的不同做法](dsl_gaps.zh.md)

**候选 B · 每次调用保留的值，以及对目标余切的处理。** 索引反例要求保存旧的*输入*。覆盖反例的导数是常数，根本没有旧输入需要保存，问题在于第二次赋值的反向结束后，同一地址上的输出余切还流给了第一次赋值。`MakeAdjoint` 对 store 读取目标余切、传回源并清零，native transform 把缩放后的目标余切加到源。若要支持双缓冲或工作数组复用，需分别规定赋值、累加和局部写入的语义。全覆盖切断到旧目标的梯度，加法保留恒等通路，局部覆盖只切断实际写入的位置。本例还实际读到 native 和 DSL 分别留下 `y.grad=1` 与 `0`。扩展时需要约定用户可见的中间梯度与内部传播用的余切是否共用缓冲。[IR store 与 atomic](../../taichi/transforms/auto_diff.cpp#L1564) · [native transform](../../python/taichi_forge/algorithms/_algorithms.py#L3690) · [全局数据访问约定](../../docs/lang/articles/differentiable/differentiable_programming.md#global-data-access-rules)

适合先给选定的 primitive 声明它反向真正读取的值、写入种类和允许的别名。复用现有 primitive 能力表与 Tape 的 native record，在本次调用上保存动态索引、借用保证不变的拓扑，对无法证明安全的复用在分派前拒绝。当任意覆盖成为需求时，再比较按版本分配余切与限制别名两种做法。分段检查点的长度、随机状态、接触集合和重放顺序由仿真层选择。现有 `GradChecker` 备份 field 并重调前向用于差分，native Tape 记录只有反向入口，不能直接用它重放混合轨迹。[primitive 能力表](../../python/taichi_forge/algorithms/_primitive_capabilities.py#L38) · [GradChecker](../../python/taichi_forge/ad/_ad.py#L26) · [native record](../../python/taichi_forge/algorithms/_autodiff.py#L8) · [Warp 分段压力求解](dsl_gaps.zh.md)

## 二、物理残差的线性化可以复用到哪一步？

仓库里的隐式弹簧例子分别写力与 Jacobian，隐式 FEM 也单独构造刚度。实际需求往往是给定当前状态和方向，计算一次刚度作用或转置作用。为检验有方向性、依赖参数的系统，原型用了两个控制体的单向输运与三次耗散，残差为

$$
F(u,k)=\begin{pmatrix}1.7u_0+ku_0^3-1\\ u_1-0.7u_0+ku_1^3-0.4\end{pmatrix}.
$$

在 $k=0.75$ 的根处，$J=F_u$ 的两个非对角元分别为 $0$、$-0.7$，参数列为 $F_k=(u_0^3,u_1^3)^T$。给定观测 $L=(0.25,-1.5)u$，正向解 $J\dot u=-F_k$，反向解 $J^T\lambda=\nabla_u L$ 再计算 $-F_k^T\lambda$。每次扰动 $k$ 后独立重跑 Newton，中心差分为 **0.201196789262**，JVP 和 VJP 均为 **0.201196789250**。若反向仍解 $J\lambda=\nabla_u L$，结果为 **0.156149878314**。原型由 Forge field kernel 计算残差及其导数，两个未知量的线性方程由 NumPy 求解。[物理示例](../../python/taichi_forge/examples/simulation/implicit_mass_spring.py#L104) · [FEM 装配](../../python/taichi_forge/examples/simulation/implicit_fem.py#L213) · [输运原型与断言](mechanism_cpu.py) · [原始测量](mechanism_cpu.json)

**候选 C · 给残差开放显式的方向和种子。** 在 field 上，`FwdMode` 已能对同一个残差生成 $Jv$，对标量配对 $w^TF$ 使用普通 Tape 就得到 $J^Tw$ 和 $F_k^Tw$。障碍在边界处：`Tape.grad` 为 loss 填 1，`FwdMode` 的公开种子入口要求 field。相同形状的 ndarray 在入口即被拒绝。反向 IR 支持 ndarray 的外部梯度指针，而前向 `MakeDual` 的全局 load/store 沿 SNode 查 dual。外层自定义 VJP 下的 kernel 还会只执行 primal。给 Python 加一个 JVP 装饰器能服务已有切向存储的调用，但不能单独打通任意 ndarray kernel。[Tape 种子](../../python/taichi_forge/ad/_ad.py#L312) · [前向种子与传播](../../python/taichi_forge/ad/_ad.py#L696) · [IR 的前向路径](../../taichi/transforms/auto_diff.cpp#L2143) · [自定义边界的前向用例](../../tests/python/test_ad_suppressed_kernel_mode.py#L9)

**已有的另一条入口是矩形 `LinearOperator`。** 在同一根处，研究脚本把 $(\delta u_0,\delta u_1,\delta k)$ 作为三维输入，用两个普通 ndarray kernel 分别手写 $[J\ F_k]v$ 和 $[J\ F_k]^Tw$。现有 `from_kernel(..., adjoint=...)` 即可承载二者。CPU f32 上，`adjoint().apply(λ)` 的三个分量是 `[0.25000003,-1.5,-0.20119679]`，分别与独立的 field AD 一致，内积误差为 $3.4\times10^{-9}$。若算子只声明状态域，转置只会给状态余切，参数收缩须另外提供。有混合精度、结构化材料参数时，也没有理由把所有量强行展平。这里实际跑了矩形作用和转置，小系统的 Newton 仍采用稠密求解。[矩形算子原型](mechanism_cpu.py) · [现有 adjoint 与数值更新](../../python/taichi_forge/linalg/_runtime.py#L1832) · [仓库已有转置内积检验](../../tests/python/test_experimental_rectangular_operator.py#L19)

这使 0.8.x 有一个成本适中的起点。由数值层约定线性化点、输入方向、输出种子及参数余切，先允许 field 残差用生成导数、ndarray 算子用显式缓冲和已有 apply/adjoint。两条路径可共享方向差分和转置内积验收。算子按能力分别声明 JVP/VJP，入口明确报告缺少哪种作用。只有出现大量重复手写的 ndarray 切线，才值得投资透明的 ndarray dual，包括参数布局、编译特化、外部数组和 AOT 绑定。

**候选 D · 在方程层定义隐式反向。** 对两质量点的 SPD 弹簧，现有固定 CSR 和 CPU CG 已经足够。单独把 `SolvePlan.solve` 放进 Tape，前向收敛，反向只到达 $u$，载荷梯度仍为零。原型按调用保存刚度和伸长，解一次伴随并收缩，所得刚度导数为 **−0.269896194**，与差分相差 $8\times10^{-12}$。若反向读已更新的矩阵则为 **−0.081932773**。若程序承诺的恰是一次 CG，则程序本身的导数为 **−0.099185512**。Warp 有真正按有限次 Jacobi 反传的压力投影，也有按平衡方程求导的弹性例子。JAX 的 `custom_linear_solve` 将求解满足方程作为调用者的前提，单步近似会给出第三种结果。[Forge 线性求解原型](spring.py) · [残差与迭代记录](cpu.json) · [现代 DSL 的实际求解代码与 CPU 对照](dsl_gaps.zh.md)

方程适配层可直接从手写算子开始，也可使用 C 生成的作用。数值算法 owner 决定求导目标、停止条件、病态与不收敛的处理，以及是否用相同预条件器。原始与转置残差、扰动后重跑的差分是首个验收。前向单次 solve 的 pin 寿命未必延伸到反向。小刚度可以保存重建，大型系数或分解可能适合固定代际。涉及外部 provider 的跨调用持有和释放，交给 L 确认。固定接触集合可按分支求导，集合切换处的单侧导数、广义导数或光滑化目标属于模型选择。[SolvePlan](../../python/taichi_forge/linalg/_runtime.py#L6821) · [CPU CG 的 pin](../../taichi/program/conjugate_gradient.cpp#L3083) · [已支持的 pinned/rebind 语义](../../python/taichi_forge/linalg/_runtime.py#L1931)

## 三、设备函数和部署各有自己的入口

**候选 E · 让普通材料函数的可微性独立于编译历史。** 对 $s(e)=e+2e^3$，在 $e=0.5$ 时，默认内联以及开启自动提升但未预热，两者都得到 $s=0.75,s'=2.5$。开启自动提升、把阈值降至零并在 primal 的多个调用点预热后，前向仍是 0.75，梯度 kernel 编译报 `Real function in gradient kernels unsupported`。开关默认关闭。`Func.__call__` 在 primal 编译期间设置共享的 `is_real_function`，后来的 AD 特化先命中拒绝分支，后端的小函数回内联预算来不及生效。[触发与调用分支](../../python/taichi_forge/lang/kernel_impl.py#L337) · [默认配置](../../taichi/program/compile_config.h#L355) · [冷暖对照](mechanism_cpu.json)

与现有设计最贴合的小改动，是让自动提升的普通 `@ti.func` 按调用者特化选择 lowering，primal 可保留独立调用，AD 特化可内联原函数体。由编译器 owner 在 0.8.x 验证两种编译顺序及缓存隔离即可独立推进。代价是导数 kernel 仍承担内联体积。显式 `@ti.real_func` 的独立导数 ABI、材料函数局部自定义规则、具有副作用的设备重放是另外三种需求。Warp 有按函数重载提供的局部反向和重放，Enzyme 的 augmented forward 向 reverse handler 传递 tape 值。只有应用确实需要保留设备调用边界或重放特定副作用时，投入这些机制才有明确收益。[Warp 局部规则与验证](dsl_gaps.zh.md) · [Enzyme 注册实现](https://github.com/EnzymeAD/Enzyme/blob/v0.0.180/enzyme/Enzyme/CApi.cpp#L343-L370)

**候选 F · 先部署显式配对的前后向 Graph。** 普通 JIT Graph 在活动 Tape/FwdMode 中明确拒绝执行。Graph 记录了资源效果，但普通 ndarray dispatch 保守地标为 `READ_WRITE` 且 opaque。可选 host trace 能说明本次选了哪个分支、迭代了几次，不能恢复当时的数组内容，也无法提供每个节点的 VJP。Warp CPU 上，回放只含 primal 的已捕获 Graph 在 Tape 中增加零条记录。把已知 adjoint 一并捕获才能得到正确梯度。[Forge Graph 入口](../../python/taichi_forge/graph/_graph.py#L20128) · [dispatch 效果](../../python/taichi_forge/graph/_graph.py#L16182) · [控制流 trace](../../python/taichi_forge/graph/_graph.py#L3111) · [Warp 对照](dsl_gaps.zh.md)

若首个用户需要部署固定时间步，Graph/AOT owner 可以直接编排导数 kernel、种子、梯度缓冲与所保存的资源。仓库 CPU 测试已覆盖显式梯度 Graph、独立与 borrowed AOT runtime，以及 pinned 算子更新后仍按旧系数执行 $A^TAx$。后者由作者显式提供转置。可用同一组前向输入分别运行两次，在加载的产物上给出不同的输出种子，验证各自的输入余切与 Python 参考一致。集成到活动 Tape 还须回答每次调用的录制所有权和资源寿命。对任意动态 Graph 自动反向进一步需要逐节点导数、实际路径、写入版本和别名关系，成本跨 Graph、AD、runtime 三层。[AOT 梯度绑定](../../packaging/runtime/src/taichi_forge_runtime/aot/_plan.py#L700) · [pinned 算子的部署验证](../../tests/python/test_aot_pinned_operator.py#L29) · [solve-plan 的下游梯度边界](../../tests/python/test_aot_solve_plan.py#L111)

## 决策与复现

若先排一个修正项，选 **A**，以 **B** 的“同一 Tape 连调两次且工作索引被复用”验收。若先排一个真正增加物理建模能力的原型，选 **C**，用上面的非对称残差同时验证状态和参数方向。**D** 是 C 的首个求解客户，有手写作用时也能单独开始。**E** 可单独排入 0.8.x 编译工作，价值取决于实际应用使用自动提升的频率。**F** 的投入取决于部署调用方是否需要成对入口。大规模矩阵无关求解的耗时与内存需求、检查点策略的收益以及设备函数内联成本还需要真实模型决定。这些选择没有要求一个新的计算图框架。

研究分支固定在 `origin/master@c1d7167a5e84483f4b4c3f5a29936b1a1d0ee9cd`。执行用 PyPI 0.7.1 的 Python 前端与原生 runtime（`b832fadd`），Linux x64 CPU，Python 3.12.14，LLVM 20.1.7。Cloud 有 4 核配额、16 GiB 内存，可编译链接小型 C++ 程序，未发现 GPU 设备节点。前述源码链接指向固定分支，数值来自发行 wheel。固定起点的相关 Tape、native bridge、求解与 AD IR 文件和发行提交一致，函数调用的提升与 AD 拒绝分支在两版均可见。主线整套编译器未在本次重建。[环境及初始证据](cpu.json) · [补充机制探针](mechanism_cpu.py) · [现代 DSL 版本与复现](dsl_gaps.zh.md#复现)

研究提交仅含本目录的报告、原型、数据与脚本。在独立 venv 安装发行依赖后，以下命令运行三个 Forge 脚本和 27 个定向 CPU 用例。脚本对当前反例也做断言，后续修复会显式改变结果。

```bash
python -m pip install taichi-forge==0.7.1 taichi-forge-runtime==0.7.1 pytest pytest-rerunfailures pytest-xdist scipy
bash opt_doc/ad_composition_cpu/reproduce.sh
```
