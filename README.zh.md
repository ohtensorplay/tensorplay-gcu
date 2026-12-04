<p align="center">
  <img src="docs/enflame.png" alt="燧原科技" width="300">
</p>

# TensorPlay 燧原 GCU 后端

`tensorplay-gcu` 是面向燧原 GCU 加速器的完整设备后端。它占用 TensorPlay 的树外设备槽，
把该设备命名为 `gcu`，因此同一份模型代码可以直接在主机与 GCU 硬件上运行：

```python
import tensorplay as tp
import tensorplay_gcu

x = tp.randn(64, 64, device="gcu")
y = (x @ x).relu().sum()
y.backward()
```

原生部分在首次导入时编译，链接到已安装的 GCU 软件栈（运行时、算子库与集合通信库），
并缓存到 `~/.cache/tensorplay_extensions`。

## 后端能力

| 层 | 实现 |
| --- | --- |
| 设备 | `gcu` 设备名、设备数量、当前设备、设备 guard、同步、设备间访问 |
| 内存 | 每设备分池的缓存分配器、大块直通、锁页主机内存、显存统计与快照 |
| 执行 | Stream、Event、跨流依赖、图捕获与重放、主机函数启动 |
| 算子 | 工厂、拷贝/转换/填充、逐元素、归约、归一化、注意力、随机数与矩阵乘的原生内核；其余算子走通用主机回退 |
| 随机数 | 每设备独立生成器，支持播种、状态快照，以及均匀/正态/伯努利/排列内核 |
| 自动微分 | 导数注册在设备槽上，`backward()` 直接经过后端内核 |
| AMP | `tp.autocast("gcu")` 下的自动混合精度与损失缩放 |
| 性能分析 | 设备计时钩子与算子级活动钩子，接入 `tensorplay.profiler`，可导出 chrome trace |
| 分布式 | ECCL 进程组，支持集合通信与点到点通信，注册名为 `eccl` |
| 编译器 | 图捕获辅助与捕获区域的 inductor 风格后端钩子 |
| 迁移 | `transfer_to_gcu` 将已有程序中的加速器放置调用改写为 `gcu` |

## 安装

```bash
pip install -e .
```

唯一必需依赖是 `tensorplay`。编译原生部分需要燧原软件开发包：设置
`TOPSRIDER_HOME`（默认 `/usr/local/tops`）。没有 SDK 时，包会编译同一套接口的
主机实现，此时设备检测报告无硬件，除非设置 `TP_GCU_FORCE_AVAILABLE=1`；
这样在没有加速卡的机器上也能完整测试 Python 与分发路径。

## 配置

| 变量 | 含义 |
| --- | --- |
| `TOPSRIDER_HOME` | SDK 根目录 |
| `TP_GCU_HOME` | SDK 根目录的覆盖项 |
| `TP_GCU_ARCH` | 算子库目标架构 |
| `TP_GCU_FORCE_AVAILABLE` | 测试时强制认为设备可用 |
| `TP_GCU_MAX_JOBS` | 原生构建并行数 |
| `TP_GCU_OP_DEBUG` | 输出算子上报与统计 |
| `TENSORPLAY_EXTENSIONS_DIR` | 编译库缓存目录 |
| `TENSORPLAY_DEVICE_BACKEND_AUTOLOAD` | 设为 `0` 可在 `import tensorplay` 时跳过加载 |

## 性能分析

```python
from tensorplay.profiler import profile, ProfilerActivity

with profile(activities=[ProfilerActivity.CPU, ProfilerActivity.PrivateUse1]) as p:
    train_step()
print(p.key_averages().table(sort_by="device_time_total"))
p.export_chrome_trace("gcu-step.json")
```

后端同时注册计时钩子（每个算子前后的事件对）与活动收集钩子（算子、拷贝及填充记录，
并通过关联 id 回连到发起它的算子）。`tensorplay_gcu.profiler` 在核心会话之上提供便捷接口。

## 分布式

```python
import tensorplay.distributed as dist
import tensorplay_gcu          # 导入时注册 "eccl" 后端
dist.init_process_group("eccl", rank=rank, world_size=world_size)
```
