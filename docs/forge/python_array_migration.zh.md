# Python ndarray 注解兼容性

[English](python_array_migration.en.md) · [文档目录](index.zh.md)

以下是 0.7.1 之后的开发源码修复，重新安装已发布的 0.7.1 wheel 不会获得这些变化。
参照是 Taichi 1.7.4 的公开 ndarray 编程模型。

## 本次变化

- `ti.types.ndarray(float/int)` 跟随当前 `default_fp/default_ip`，包括在
  `ti.init()` 前声明、reset 后复用的注解。Forge 此前把默认类型缓存于声明时。
  显式的 `ti.f32`、`ti.f64` 等仍然是固定类型。
- NumPy kernel 参数支持上述 Python dtype 别名。类型不匹配时，错误包含参数名、
  期望类型和实际类型，不再产生内部 `AttributeError`。
- 只指定 `ndim`、不指定 `dtype` 时也检查维数；向量和矩阵注解同时检查标量 dtype
  及每个已指定的元素维度。未指定的类型与维度仍可随输入变化。

第一项是 Forge 的行为退化。外部数组的几处校验缺口在上游 1.7.4 也存在；
这里拒绝不匹配的输入，依据的是其[公开文档约定](https://github.com/taichi-dev/taichi/blob/v1.7.4/docs/lang/articles/basic/ndarray.md#using-taichi-ndarrays-in-tikernel)，
没有把意外接受错误输入的行为作为兼容合同。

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
仍允许 dtype 转换。NumPy 的 C 连续数组直接绑定、Fortran 连续数组复制回写、
不支持的步长数组拒绝传入 kernel，均保留既有行为。

## 有意差异与剩余范围

Forge 使用 `import taichi_forge as ti` 和独立版本号。StructNdarray、storage view、
受管理的 DLPack 互通以及 Graph 扩展是有意新增的能力，具有各自的 shape、设备及
生命周期要求，不属于上游 1.7.4 的功能。参见 [StructNdarray](struct_ndarray_api.zh.md)、
[互通](zero_copy_interop.zh.md)和 [Graph 迁移](graph_migration_guide.zh.md)。

本次仅调整 Python 参数校验，不改变默认编译配置、JIT/AOT 机制或原生存储。
CPU 验证、上游／示例依据，以及开发源码与发行 runtime 的配套限制，见
[验证记录](python_array_validation.md)。
