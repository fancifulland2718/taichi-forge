# Python ndarray 兼容性与生命周期诊断

[English](python_array_migration.en.md) · [文档目录](index.zh.md)

以下变化随 Taichi Forge 0.7.2 发布。
参照是 Taichi 1.7.4 的公开 ndarray 编程模型。

## 本次变化

- `ti.types.ndarray(float/int)` 跟随当前 `default_fp/default_ip`，包括在
  `ti.init()` 前声明、reset 后复用的注解。Forge 此前把默认类型缓存于声明时。
  显式的 `ti.f32`、`ti.f64` 等仍然是固定类型。
- NumPy 和 PyTorch CPU kernel 参数支持上述 Python dtype 别名。类型不匹配时，错误包含参数名、
  期望类型和实际类型，不再产生内部 `AttributeError`。
- 只指定 `ndim`、不指定 `dtype` 时也检查维数；向量和矩阵注解同时检查标量 dtype
  及每个已指定的元素维度。未指定的类型与维度仍可随输入变化。
- 普通 kernel 的 `float`／`int` 标量注解遇到错误类型时，现在报告
  `TaichiRuntimeTypeError` 及当前期望的 `f32/f64`、`i32/i64` 等 dtype，
  避免错误处理自身触发内部 `AttributeError`；合法参数的转换规则不变。

第一项是 Forge 的行为退化。外部数组的几处校验缺口在上游 1.7.4 也存在；
这里拒绝不匹配的输入，依据的是其[公开文档约定](https://github.com/taichi-dev/taichi/blob/v1.7.4/docs/lang/articles/basic/ndarray.md#using-taichi-ndarrays-in-tikernel)，
没有把意外接受错误输入的行为作为兼容合同。

`ti.reset()` 后保留的旧 ndarray，在执行数据读写前会明确报告所属 runtime 已 reset。
覆盖标量／向量／矩阵传输、填充、`copy_from()`、`copy.deepcopy()`、Python 元素访问和 StructNdarray／成员传输；
原先这些路径可能产生 `NoneType` 属性错误，或在原生层才报空指针错误。
这项诊断改进没有延长数组的生命周期。

## 用法与迁移

```python
import numpy as np
import taichi_forge as ti

@ti.kernel
def increment(values: ti.types.ndarray(float, ndim=1)):
    for i in values:
        values[i] += 1

ti.init(arch=ti.cpu, default_fp=ti.f64)
values = np.array([1, 2, 3], dtype=np.float64)
increment(values)
np.testing.assert_array_equal(values, [2, 3, 4])
ti.reset()
```

对于 `ti.types.ndarray(ti.types.vector(3, ti.f32), ndim=1)`，应传入 shape 为
`(N, 3)`、dtype 为 `np.float32` 的数组。`ndim` 不计末尾的向量／矩阵元素轴。
若旧程序依赖不匹配的 dtype，应显式转换（如 `values.astype(np.float32)`），
或取消确实不想约束的类型；若维数需要泛化，则省略 `ndim`。
数组转换可能产生副本，kernel 修改的是实际传入的数组。

`ti.types.ndarray()` 仍然泛型化；历史 `element_dim`／`element_shape` 入口保留，
`field_dim` 仍按现有弃用规则拒绝。`field.from_numpy()` 与 `ndarray.from_numpy()`
仍允许 dtype 转换。CPU 普通 kernel 现在直接绑定 C／Fortran 连续 NumPy 存储，
不同 shape 的 Fortran reshape、连续列切片，以及同一存储的 flat／向量／矩阵参数
能在调用中看到彼此的更新。动态分量索引、整元素赋值、ArgPack 和 real_func 均有
CPU 执行回归；`full` 编译档也保留共享写入后的重新读取。原有调用无需改写。
CUDA 和 Vulkan 允许把同一个设备 ndarray 传给两个参数，通过其中一个写入后，另一个可以读到新值。
传入 NumPy 时，同一段 C 连续字节或布局相同的 Fortran 连续视图共用一次上传，需要回写时也只回写一次。
可写视图与另一个参数部分重叠，或两者需要不同的打包布局时，调用会在提交前报错。
需要共享更新时传入相同视图，需要独立更新时传入不重叠的数组。

两种情况仍沿用暂存：显式同时关闭 `real_matrix_scalarize` 与 `force_scalarize_matrix`，
以及调用含有读写效果不完整的只读 Fortran 参数。后一种情况整次调用的 Fortran 参数
保留共享暂存，避免分裂已有的同布局别名；不同布局的共享不在这两种路径的保证范围内。
需要这些特殊配置时，可以选定一份共享 C 连续数组，在 kernel 内显式索引同一存储。

现有 IR 读写摘要完整时，只读 Fortran 输入的合法读取不再因无条件回写而失败，包括
写入独立输出、归约到 field 和只读 NumPy mmap。只读 view 与可写别名保持共享，
不受参数顺序影响。已知的非法写入在 kernel 启动前
报告 `TaichiRuntimeTypeError`；修正为可写实参后，同一 kernel 可继续调用。
返回值和 debug 断言路径已用本分支匹配的 CPU 原生产物通过公共回归。
CPU 的可追溯、非递归 `real_func` 现在也支持合法只读输入，包括嵌套调用、结构体参数、
矩阵返回、ArgPack、mmap 及更新 dense field。不同调用点会分别映射输入／输出，
非法写入失败前保留原 field 和数组，改用可写实参后可继续调用同一 kernel。
非递归 CPU `ti.ref` 的标量引用现在也会追溯到实际数组、dense field 或局部变量；
不同形状的 C/F 连续别名保持真实共享，dense field 元素可以直接作为引用实参。
CPU 反向 AD 的 `.grad()` 依据求导后的实际读写处理只读 NumPy 输入，包括局部 AD 栈，
合法读取不再因无条件回写而失败。这里没有引入新的输入复制或修改默认编译档位。
旧 JIT 核缓存在首次调用时自动重建。若 CUDA 或 Vulkan 专用 AOT 包中的核依赖不同数组参数之间的别名，请重新导出。旧设备代码可能已经用旧值替代了读操作。
递归调用及未知效果仍有缺口，见问题清单 H-06；不承诺完整只读保护。
输入 flags 每次调用重新读取，不缓存第一次调用的可写性。

`ti.ad.FwdMode` 现在允许 kernel 读取 NumPy／`ti.ndarray` 的标量、向量和矩阵元素作为
固定系数，对 `param` field 正常传播 JVP。这里“只读”指 kernel 不写该实数数组，不要求
NumPy 的 `writeable` flag 必须为 False；每次调用都读取实参的当前值。
数组原有 `.grad` 仍属于 reverse AD，不作为 forward 种子或 dual，也不会被这条路径改写。
整数外部索引和输出保持无切向量的行为。实数外部数组写入的 forward AD 尚未支持，
会在执行前明确报告缺少 dual 存储；可微中间量应使用 `needs_dual=True` 的 field，
不能通过忽略写入导数获得正确 JVP。
此修复位于 CPU／CUDA／Vulkan 共用 AD 变换；本轮执行验证为 CPU，GPU 实机结果待补。

reset 后复用注解与复用数组分配是两回事：再次 `ti.init()` 后应创建新数组。
要保留数据，应在 reset 前调用 `to_numpy()`，再将主机副本载入新 ndarray。
保存的向量元素访问器和 StructNdarray 成员 view 也属于旧分配，需要从新数组重新取得。

field 同样属于创建它的 runtime：reset 后应重新创建 scalar/vector/matrix/struct field
及其梯度对象。旧 Field、保留的元素访问器和再次编译的旧 kernel 访问会报告生命周期错误，
避免原先的进程段错误。单独调用 `SNodeTree.destroy()` 后，保存的元素访问器也会明确
报告树已销毁；tree id 被新分配复用不会使旧元素重新有效。
reset 前独立取得的 `node = field.snode` 也属于旧 runtime，之后访问其 shape、parent
或操作该节点会报告过期错误，应从新 field 重新取得。
单独销毁树也会使保存的 SNode 失效，包括 finalize 前从 FieldsBuilder 取得的节点。
不要在销毁后继续读取节点信息或调用 `deactivate_all()`；若需要诊断 ID，应在销毁前保存。
reset 后应重建 FieldsBuilder，旧 builder 的 finalize、place 和建树操作会明确拒绝，
且不会把未完成的 builder 错误标记成已完成。

`ti.types.struct(...)`／`@ti.dataclass` 构造现在拒绝未知关键字、重复绑定和多余位置参数，
Python 和 kernel 内调用都报告 `TaichiSyntaxError`。例如 `Particle(mas=1)` 不会再
因拼错 `mass` 而静默得到零值；把含其他配置项的字典展开为参数前，应先选出成员键。
省略成员仍置零，合法的位置／关键字混合调用、嵌套构造及隐式数值转换保留。
这项错误诊断收紧也修补了上游 1.7.4 的静默忽略行为。

直接使用 PyTorch tensor 的自动微分时，Forge 的普通 primal 调用不会仅因
`requires_grad=True` 而分配 `.grad`。手动调用 `kernel.grad()` 前应显式设置输出种子，
例如 `output.grad = torch.ones_like(output)`；`ti.ad.Tape(loss)` 会设置 loss 种子。
不要依赖上游 1.7.4 在 primal 调用时顺带创建零梯度这一实现细节。
本次 `float` 注解修复也经这两种梯度路径验证。

## 有意差异与剩余范围

Forge 使用 `import taichi_forge as ti` 和独立版本号。StructNdarray、storage view、
受管理的 DLPack 互通以及 Graph 扩展是有意新增的能力，具有各自的 shape、设备及
生命周期要求，不属于上游 1.7.4 的功能。参见 [StructNdarray](struct_ndarray_api.zh.md)、
[互通](zero_copy_interop.zh.md)和 [Graph 迁移](graph_migration_guide.zh.md)。

`ti.init(require_version=...)` 检查 Forge 自身版本；迁移时不能把上游版本号
`1.7.4` 当成 Forge 的版本要求。当前源码有意默认 `compile_tier="fast"`，
其编译选项与上游并不相同，见[编译权衡](compilation_tradeoffs.zh.md)。
本任务保留这些选择，初始化选项、环境变量及显式覆盖已通过现有 CPU 回归。
无效的 `default_fp/default_ip` 现在报告包含允许类型的 `ValueError`，并且在
`python -O` 下也执行校验。允许集合仍为 `ti.f16/f32/f64` 和 `ti.i32/i64`；
这不扩展各设备的实际 dtype 支持。

再次 `ti.init()` 的 Python 配置准备现已放到替换 runtime 之前。如果配置名、dtype、
环境变量解析、日志级别、调试器开关转换或后端选择失败，捕获该异常后原来的 field、ndarray、kernel、
Tape 和 Graph 仍可继续使用；无需为一个配置错误重建整段计算状态。
只有准备成功才执行原有 reset／初始化过程。原生 Program 或驱动创建失败的回滚尚未覆盖，
显式 reset/destroy 的旧对象失效合同也没有变化。

field 工厂现在先准备完整布局和成员类型，再登记和建树。offset/order、非法 shape、
成员 dtype 或梯度类型错误后，捕获异常即可继续使用原有 field 和 kernel；之前成功声明
但尚未放置的字段也保留，仍可随后 place。矩阵成员先通过原生构造，再公开到 runtime，
避免构造失败留下无法取得句柄的未放置字段。这不改变合法的显式放置、量化成员和 AD 用法，
也不承诺任意手工 SNode 修改或原生分配失败都能回滚。

这些改动包含配置准备和字段登记的失败边界修复，不改变默认编译配置、JIT/AOT 机制或原生存储。
CPU 验证、上游／示例依据，以及开发源码与发行 runtime 的配套限制，见
[验证记录](python_array_validation.md)。
后续扩大检查、逐项状态及只读 NumPy 输入的未解决问题，见
[公开接口问题清单](python_api_issue_inventory.md)。
