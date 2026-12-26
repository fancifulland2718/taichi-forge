# 从 Warp、Dr.Jit 和 JAX 看 Forge 的可微组合缺口

**Forge 已能跨多个 kernel 反传。现代 DSL 的实现有助于区分复合调用、设备函数和数值求解各自需要的导数合同。** Python 复合函数接管了 VJP，内部 native 算子仍可能录制第二份反向。另两个值得单独判断的问题是设备函数能否提供自己的导数或重放规则，以及求解器对外承诺哪个数学映射。它们涉及不同的调用者，用同一个回调接口并不能自然地一起解决。

对照使用 Warp 1.20.0 CPU、Dr.Jit 1.5.0 LLVM 和 JAX 0.12.1 CPU。其中弹性形状优化、Warp jets 和整条流体轨迹的调度仅据对应版本源码。Forge 的版本、原型和部署测试见主报告。[Forge 基线](report.zh.md) · [对照脚本](reference_cpu.py) · [逐项数值](reference_cpu.json)

## 同一个采样，三种反向边界

沿用 Forge 原型，三个观测从节点 `[0,0,2]` 取值，加权种子为 `[2,-1,3]`。正确的速度梯度是 `[1,0,3]`。只要把索引改为下一步的 `[1,1,0]`，正确的贡献就换成 `[3,1,0]`。这让重复录制和读错历史很容易区分。

| CPU 对照 | 观测 | 对 Forge 的含义 |
|---|---|---|
| Warp 普通 launch、自定义 host callback | 普通反向为 `[1,0,3]`。同时录制 launch 和完整 callback 得 `[2,0,6]`。在内部 launch 使用 `record_tape=False` 后，Tape 只有 callback，恢复 `[1,0,3]`。 | Warp 把停止内部录制的责任交给包装者。Forge 的 `grad_replaced` 已对普通 kernel 承诺外层接管，而 native bridge 未服从同一决定。这是现有合同的一处缺口。 |
| Warp 复用索引，JAX 替换索引值 | Warp 在前向后原地改写同一数组，得到下一步的 `[3,1,0]`。保留一份独立索引即恢复正确结果。JAX 建立 pullback 后用 `.at[:].set(...)` 得到新的索引值，旧 pullback 仍给出 `[1,0,3]`。 | 两种更新的语义不同。Forge 的 field/ndarray 暴露可变存储，保存引用不能代替保留当时的值。静态拓扑可借用，动态映射可单独保存或从检查点重建。JAX 的结果不能用来推断需要复制哪些字节。 |
| Dr.Jit 两次自定义调用，各用一组索引 | 每个 `CustomOp` 实例保存自己的索引。两个输出的加权和对速度的 VJP 是 `[4,1,3]`，方向 `[0.5,-2,1]` 的 JVP 是 `3`。 | 可借鉴每次调用独立保存前向数据、向导数规则传入种子的做法。该实验使用两个逻辑索引值，未考察原地改写同一外部缓冲。 |

Warp 的 `Tape.record_func` 将回调追加到 launch 列表，数组参数用于梯度清零。Dr.Jit 的 `dr.custom` 为每次调用创建实例，将显式输入 detach 后执行 `eval`，随后把输出接到自定义 AD 节点。`set_grad_in` 累加输入余切。这两种实现解释了为什么相同的用户意图有不同的录制责任。Forge 可先在现有 Tape 下解决重复录制，是否另设每次调用的 residual 接口仍可独立决定。[Warp launch 与录制](https://github.com/NVIDIA/warp/blob/v1.20.0/warp/_src/context.py#L12510) · [Warp 回调](https://github.com/NVIDIA/warp/blob/v1.20.0/warp/_src/tape.py#L145-L229) · [Dr.Jit 自定义节点](https://github.com/mitsuba-renderer/drjit/blob/v1.5.0/src/python/autodiff.cpp#L530-L620)

## 同一个 Tape 接口可以求两种不同的物理导数

**Warp 压力投影保留有限步的语义。** 上游流体例子的每一步是 $p_{j+1}=Jp_j+c\,d$。固定系数使反向只需传播 $J^T\bar p_{j+1}$，并向散度的余切累加 $c\,\bar p_{j+1}$。我们直接调用发行包中的两套实现，在同一个 $512\times512$ 周期网格上做 3 次阻尼 Jacobi。逐 kernel AD 录下 3 次 launch，自定义实现录下 1 个回调。两者给出相同压力，初始压力与散度 VJP 的相对无穷范数误差分别为 $1.38\times10^{-7}$ 和 $8.67\times10^{-8}$。自定义反向仍执行 3 次伴随迭代，保留 warm start 的导数，又可复用两个工作网格。整段时间步如何划分检查点、恢复速度、密度和压力，再反向传递段首余切，由模拟代码决定。[回调与工作区](https://github.com/NVIDIA/warp/blob/v1.20.0/warp/examples/optim/example_fluid_checkpoint_custom_backward.py#L211-L292) · [段间重放](https://github.com/NVIDIA/warp/blob/v1.20.0/warp/examples/optim/example_fluid_checkpoint_custom_backward.py#L521-L572)

**Warp 弹性形状优化选择平衡解的语义。** 上游先解位移，再由回调对同一对称系统以位移余切为 RHS 解伴随，并处理边界投影。残差的弹性项留在 Tape 中，反向用更新后的位移计算。这给“保存哪个状态”提出了更具体的要求。这个应用需要收敛点的状态。盲目复制所有入口值也可能保留错的线性化点。[残差装配、前向与伴随](https://github.com/NVIDIA/warp/blob/v1.20.0/warp/examples/fem/example_elastic_shape_optimization.py#L377-L411)

**JAX 的线性求解规则让这个选择可以实验检验。** 在 Forge 的两质量点弹簧上，用 `custom_linear_solve` 配准确前向与转置求解，得到刚度梯度 `−0.269896194`。把前向限制为一次 CG，对该程序直接 AD 得 `−0.099185512`，与差分一致。故意把同一个单步前向交给方程求导规则，并保留准确的转置求解，前向损失仍为 `0.205314010`，梯度却成了 `−0.314009662`。此时规则把未收敛的 $u_1$ 代入 $-\lambda^T(\partial_k A)u_1$。接口明确要求 $Au=b$，运行时不检查这个不变量。对 Forge 而言，固定预算、warm start、收敛容差及失败策略都应由数值算法 owner 定义。库能提供可组合的求解与系数收缩接口。[JAX 求解合同](https://github.com/jax-ml/jax/blob/jax-v0.12.1/jax/_src/lax/control_flow/solves.py#L287-L325) · [JVP 与转置规则](https://github.com/jax-ml/jax/blob/jax-v0.12.1/jax/_src/lax/control_flow/solves.py#L440-L499)

## 会改变优先级的其他边界

- **设备函数。** Forge 的内联 `@ti.func` 可随调用者求导，`@ti.real_func` 在梯度 kernel 中被拒绝。Warp 的 `@wp.func_grad` 给指定重载提供局部反向，`@wp.func_replay` 可替代反向重放时的副作用。上游 CPU 用例让原子分配在前向保存每个线程拿到的槽号，反向重放只读取槽号。该用例和嵌套函数自定义梯度用例均通过。若 Forge 的需求是保持动态稀疏装配或采样路径，值得调查这种局部重放。若需求只是给一个内联材料函数换导数，可以先考察内联时替换规则。保留独立函数调用 ABI 的需求应另行举证。[Forge 函数分支](../../python/taichi_forge/lang/kernel_impl.py#L394) · [Warp 函数规则](https://github.com/NVIDIA/warp/blob/v1.20.0/warp/_src/context.py#L1734-L1858) · [槽号重放用例](https://github.com/NVIDIA/warp/blob/v1.20.0/warp/tests/test_grad_customs.py#L14-L63)
- **前向模式。** Forge 的 `FwdMode` 已能传播普通 kernel 的 dual，但进入 `grad_replaced` 时只运行内部 primal，自定义 VJP 没有相配的 JVP 入口。Dr.Jit 的实例可分别实现两种方向。JAX 的 `custom_vjp` 明示排除前向变换，另有 `custom_jvp`。Warp 的隐式投影算例还展示了一个局部求导的例子，在设备函数内用一阶、二阶 jet 计算标量场的梯度和 Hessian。材料切线或局部 Newton 步若只需这类导数，应与跨 `SolvePlan` 的 JVP 分别评估。[Forge 前向测试](../../tests/python/test_ad_suppressed_kernel_mode.py#L9) · [JAX 自定义 VJP](https://github.com/jax-ml/jax/blob/jax-v0.12.1/jax/_src/custom_derivatives.py#L526-L542) · [Warp 局部 jet](https://github.com/NVIDIA/warp/blob/v1.20.0/warp/examples/optim/example_implicit_projection.py#L51-L106)
- **Graph 与部署。** 在 Warp CPU 上，把已经捕获的 primal gather Graph 放进 Tape 回放，前向照常执行，Tape 新增 0 条记录，输入梯度为零。捕获时把 forward 和已生成的 adjoint 一起写入 Graph，再回放，得到 `[1,0,3]`。Forge 在活动 Tape 中明确拒绝普通 `Graph.run`，显式编排的梯度 Graph 和 AOT 已有 CPU 数值证据。对固定部署流程，优先核对反向入口、种子、缓冲绑定和状态寿命。只有应用确实需要对含运行时分支的任意 Graph 自动求导，才值得引入实际分支与写入版本的记录。这里的 Warp 对照使用进程内 CPU Graph。[Warp CPU replay](https://github.com/NVIDIA/warp/blob/v1.20.0/warp/_src/context.py#L14582-L14639) · [Forge Graph 的入口检查](../../python/taichi_forge/graph/_graph.py#L20165)

**对 Forge 的取舍。** Warp 的主机回调和设备重放解决不同尺度的问题，Dr.Jit 的每次调用实例适合借鉴保存值与种子传递，JAX 的方程规则适合借鉴隐式求解的前提。Forge 已有的 field AD 和矩形算子还给出另一条实际路线：从同一残差出发核对矩阵无关的方向作用、转置作用及参数收缩。录制所有权、写入语义、数值线性化、函数提升与部署应按各自的物理需求排期。主报告给出相应的 CPU 反例、负责层次与验收方式。[Forge 机制与候选路线](report.zh.md)

## 复现

从研究分支根目录在独立的 Python 3.12 venv 中运行。Pillow 用于导入 Warp 上游压力示例。对照依赖与 Forge 的默认测试脚本互相独立。

```bash
python -m pip install warp-lang==1.20.0 drjit==1.5.0 'jax[cpu]==0.12.1' Pillow==13.0.0
python opt_doc/ad_composition_cpu/reference_cpu.py
python -m unittest warp.tests.test_grad_customs.TestGradCustoms.test_custom_replay_grad_cpu \
  warp.tests.test_grad_customs.TestGradCustoms.test_nested_custom_grad_cpu
```
