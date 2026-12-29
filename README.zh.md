<p align="center">
  <img src="docs/enflame.png" alt="燧原科技" width="300">
</p>

<h1 align="center">tensorplay-gcu</h1>

**[TensorPlay]** 的燧原 GCU 原生加速后端 —— 隶属
[TensorPlay Mega](https://www.tensorplay.cn/zh-CN/) 开放全栈（轻装上阵，直抵前沿），通过
TopsRider SDK、算子库与 ECCL 让 TensorPlay 流畅运行在燧原 GCU 加速器上。

```python
import tensorplay as tp
import tensorplay_gcu            # 首次加载时编译原生部分

x = tp.randn(64, 64, device="gcu")
y = (x @ x).relu().sum()
print(y.item())
```

[![License](https://img.shields.io/badge/license-Apache--2.0-blue.svg)](LICENSE)
[![Python](https://img.shields.io/badge/python-3.11%2B-blue)](https://www.python.org/)
[![TensorPlay](https://img.shields.io/badge/powered%20by-TensorPlay-orange)](https://github.com/bluemoon-o2/TensorPlay)

<p align="center">
  <a href="./README.md">English</a> ·
  <a href="./README.zh.md"><strong>中文</strong></a> ·
  <a href="https://www.tensorplay.cn/docs/backends/gcu/">后端手册</a> ·
  <a href="https://www.tensorplay.cn/zh-CN/">官网</a> ·
  <a href="https://mega.tensorplay.cn/">MegaHub</a>
</p>

---

## 这是什么

TensorPlay 为框架之外的加速器保留了一个树外设备槽（`PrivateUse1`）。本包为燧原 GCU
填充该槽：

- 显存由 TopsRider 运行时提供，经**缓存分配器**分配；
- 热点算子家族运行在**厂商算子库内核**上；
- 尚无 GCU 内核的算子通过通用回退在**主机**上执行，因此模型从第一天起就能端到端运行；
- 设备在 TensorPlay 中写作 `"gcu"`（`tp.ones(3, device="gcu")`）。

围绕内核，后端还注册了设备运行时、Stream 与 Event、图捕获（`GCUGraph`）、
每设备随机数生成器、自动混合精度与损失缩放、性能分析钩子、`eccl` 分布式后端、
`transfer_to_gcu` 迁移辅助，以及 **TensorPlay Layer 0 Mega 统一契约**
（`tensorplay_gcu.mega_ops`）：

- 注册全部 **13 个 `tensorplay.ops.mega` 标准原语**（绑定 TopsRider 原生融合核
  `tp_gcu_fused_add_rms_norm` / `tp_gcu_fused_swiglu` / `tp_gcu_fused_rope` 等，并带可移植默认回退）；
- 将 **`GCUGraph`** 注册至 `tp.accelerator.Graph(device="gcu")`；
- 将非抛错 **VMM 探测钩子**注册至 `tensorplay.nn.cache`（自动降级到 `SlabPagedCache`）；
- 将 **`"gcu"` 推理后端**注册至 `tensorplay.serve.GraphRuntime`（`backend="auto"`）。

可复现的 GCU400 Layer 0 验证与 `tp_observability` 证据记录脚本见
[`benchmarks/bench_mega_ops_bringup.py`](benchmarks/bench_mega_ops_bringup.py)。

原生源码随 wheel 一起分发，首次加载后端时针对已安装的 TopsRider SDK 编译，并缓存到
`~/.cache/tensorplay_extensions`。

## 安装

### 依赖

- 已安装 **TopsRider SDK**（运行时、算子库与 ECCL）的燧原 GCU 加速卡
- 同一环境中已安装 TensorPlay（`pip install tensorplay`）

### 环境变量

```bash
export TOPSRIDER_HOME=/usr/local/tops   # TopsRider 安装路径
export LD_LIBRARY_PATH=$TOPSRIDER_HOME/lib:$LD_LIBRARY_PATH
```

`TP_GCU_HOME` 可覆盖 `TOPSRIDER_HOME`。

### 安装软件包

```bash
git clone https://github.com/ohtensorplay/tensorplay-gcu.git
cd tensorplay-gcu
pip install .            # 或：pip install -e .
```

当 SDK 存在时，`import tensorplay` 会通过 `tensorplay.backends` 入口自动加载后端。
也可以显式加载：

```python
import tensorplay_gcu
tensorplay_gcu.load()
```

### 验证

```python
import tensorplay as tp
import tensorplay_gcu

tensorplay_gcu.load()
a = tp.randn(2, 3, device="gcu")
print(a.abs().sum().cpu().item())   # 需要 GCU 加速卡
```

## 快速开始

```python
import tensorplay as tp
import tensorplay_gcu

tensorplay_gcu.load()
tp.manual_seed(0)

x = tp.randn(256, 256, device="gcu")
w = tp.randn(256, 256, device="gcu")

y = x @ w                # 原生矩阵乘
z = y.relu().softmax(-1) # 激活与归约
loss = z.sum()
loss.backward()          # 自动微分经由后端工作

print(z.cpu().shape, float(loss.cpu()))
```

## 支持的算子

后端在设备上原生实现热点路径：

| 类别 | 算子 |
| --- | --- |
| 内存 | `empty`、`*_like`、`copy_`（主机/设备、类型转换、广播）、`fill_`、`zero_`、`clone`、`contiguous`、`item` |
| 二元 | 支持广播、原地与标量形式的 `add`/`sub`/`mul`/`div` 及 `addcmul` |
| 一元 | `exp`、`log`、`sqrt`、`rsqrt`、`neg`、`abs`、`relu`、`sigmoid`、`tanh`、`silu`、`gelu`、三角函数与误差函数及其反向内核 |
| Blas | `mm`、`addmm`、`bmm`、`matmul`、`linear` |
| 归约 | `sum`、`mean`、`max`、`min`、`prod`、`var`/`std`，以及带反向的 `softmax`/`log_softmax` |
| 神经网络 | 卷积（1D/2D/3D、转置、空洞、分组）、池化、归一化（`layer_norm`、`group_norm`）、Embedding、Dropout、损失函数、缩放点积注意力与融合 AdamW |
| 索引与形状 | 索引、`scatter`/`gather`、`where`、三角辅助函数、`eye`/`linspace` 与广播形状算子 |
| 随机数 | `rand`、`randn`、`randint`、`randperm`、`bernoulli`、`uniform_`、`normal_`、`random_` 及生成器变体 |
| 分布式 | `eccl` 后端上的 `all_reduce`、`broadcast`、`all_gather`、`barrier` |
| 性能分析 | 通过性能分析钩子采集每算子设备时间与内核级记录 |

其余算子通过 `cpu_fallback::register_host_fallbacks` 在主机的通用回退中执行，
因此**任何模型都能运行**；设备不支持的数据类型同样走主机路径。

## 自定义算子

后端把 GCU 设备槽完整暴露给 TensorPlay 的自定义算子层：新算子只需声明一次，
再挂上设备内核，无需改动框架：

```python
import tensorplay as tp
import tensorplay_gcu
from tensorplay_gcu import library

tensorplay_gcu.load()

@library.custom_op("acme::scaled_relu", mutates_args=())
def scaled_relu(x: tp.Tensor, scale: float) -> tp.Tensor:
    return (x * scale).relu()            # 设备无关的参考实现

@library.register_kernel("acme::scaled_relu")   # 默认注册到 GCU 槽
def _scaled_relu_gcu(x, scale):
    return (x * scale).relu()            # 设备内核

@library.register_fake("acme::scaled_relu")
def _scaled_relu_meta(x, scale):
    return x.new_empty(x.shape)
```

`library` 同时提供 `register_autograd`、`register_vmap`、
`register_autocast` 与 `opcheck`；`register_kernel` 接受 `"gcu"`、
`"privateuseone"`、`"PrivateUse1"` 三种写法。

原生内核使用与后端完全相同的 TopsRider 工具链编译：

```python
from tensorplay_gcu import native

lib = native.load("acme_gcu_ops", ["csrc/acme_scale.cpp"])
kernel = native.function(
    lib, "acme_scale_f32",
    [ctypes.c_void_p, ctypes.c_void_p, ctypes.c_int64, ctypes.c_float],
)
```

`native.load` 会自动追加厂商头文件、`-ltopsrt`/`-ltopsaten`、rpath，并按
每个源文件的 depfile 做增量缓存——改一个头文件只重编包含它的 TU。
`native.load_inline` 可直接传源码字符串；`GCUExtension` + `BuildExtension`
提供 `setup.py` AOT 路径，二者共用同一套按 TU 的增量构建逻辑。
包内附带的 [`tp_gcu_custom_op.h`](tensorplay_gcu/include/tp_gcu_custom_op.h) 提供
`TP_GCU_LIBRARY_IMPL(NAME)` 用于 dispatcher 注册。预编译的自定义算库可在启动时
通过 `TENSORPLAY_GCU_CUSTOM_OPS`（`:` 分隔的文件或目录）加载。

完整指南见 [docs/custom-operators.md](docs/custom-operators.md)。完整融合算子示例见
[`examples/custom_ops`](examples/custom_ops/rmsnorm.py)，
[`benchmarks/custom_ops.py`](benchmarks/custom_ops.py) 可测自定义算子分发开销与
融合吞吐。

## 分布式（ECCL）

`dist.init_process_group("eccl")` 选择一个在 GCU 张量上通过燧原 **ECCL** 运行集合
通信的进程组。后端在扩展加载时自行注册，无需额外 import 或环境变量：

```python
import tensorplay as tp
import tensorplay_gcu

tensorplay_gcu.load()
import tensorplay.distributed as dist

dist.init_process_group("eccl", init_method="env://")
x = tp.ones(4, device="gcu") * dist.get_rank()
dist.all_reduce(x, op=dist.ReduceOp.SUM)
dist.destroy_process_group()
```

每张卡启动一个进程，使用常见的 `RANK` / `WORLD_SIZE` / `MASTER_ADDR` /
`MASTER_PORT` 环境变量。带 store 的进程组会引导建立真实通信器：rank 0 发布
unique id，各 rank 用各自的设备索引加入。集合通信库在运行时从 `libeccl.so` 加载
（可用 `TP_GCU_ECCL_LIB` 覆盖库名）。

## 性能分析

```python
from tensorplay.profiler import profile, ProfilerActivity

with profile(activities=[ProfilerActivity.CPU, ProfilerActivity.PrivateUse1]) as prof:
    train_step()
print(prof.key_averages().table(sort_by="device_time_total", row_limit=10))
prof.export_chrome_trace("gcu-step.json")
```

每个算子通过设备流上围绕它记录的一对事件得到 GCU 时间。
`tensorplay_gcu.gcu.profiler` 重新导出核心性能分析接口（`profile`、`schedule`、
`supported_activities`、`tensorboard_trace_handler`、`record_function`、
`ProfilerActivity`、`DeviceType`），并额外提供设备感知的会话辅助函数与一个在
停止时写出 chrome trace 的流式观察器。

## 版本与兼容性

`tensorplay-gcu` 独立于 TensorPlay 进行版本管理（语义化版本，见
`pyproject.toml`）。它面向 TensorPlay 为加速器保留的树外设备槽，因此两个项目可以
按各自的节奏演进：

| 组件 | 版本 / 分支 |
| --- | --- |
| `tensorplay-gcu` | `0.1.0`（本仓库，`main`） |
| TensorPlay | 任何提供 `PrivateUse1` 设备槽的版本（`pip install tensorplay`） |
| TopsRider SDK | 目标机器上安装的软件栈（运行时、算子库、ECCL） |
| 测试硬件 | 燧原 GCU |

原生源码在首次加载时针对已安装的 SDK 编译，并缓存到
`~/.cache/tensorplay_extensions`，因此 `pip install -U tensorplay-gcu` 即可获得新
内核，无需重新构建 TensorPlay。

## 开发

测试套件以主机实现为基准对后端进行比对，无需加速卡即可运行：

```bash
pip install pytest
pytest tests
```

树外设备槽的工作方式见 TensorPlay 仓库中的 [Adding a device backend]。

## 许可证

[Apache License 2.0](LICENSE)。

*燧原科技与燧原 Logo 是燧原科技（Enflame Technology Co., Ltd.）的商标；本项目与
燧原科技无从属关系，亦未获其背书。*

[TensorPlay]: https://github.com/bluemoon-o2/TensorPlay
[Adding a device backend]: https://github.com/bluemoon-o2/TensorPlay/blob/main/docs/source/notes/backends.md
