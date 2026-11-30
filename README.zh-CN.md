# StrideLens 中文快速开始

[English](README.md)

## 快速开始与支持状态

### 问题
展示真实 CPU 张量是否共享存储、是否实际重叠，以及能否执行 view，而不导出张量值或原始地址。

### 安装
```sh
python -m pip install '.[capture]'
```

### 成功命令
```sh
python -m stridelens demo --out demo.html --json demo.json
```
预期：合成张量演示完成并写入本地 HTML/JSON 证据；退出码 0。

### 真实 Linear + BatchNorm 示例
运行真实的 `torch.nn.Linear` → `torch.nn.BatchNorm1d` 前向传播（eval 模式），并捕获输入、输出、参数和缓冲区：

```sh
python examples/linear_batchnorm.py --out linear-batchnorm.html --json linear-batchnorm.json
```

示例在捕获前显式调用 `detach()`。JSON 只包含布局元数据，不包含张量值、state_dict 内容、模型/源代码或原始进程地址；生成的 HTML 可离线打开。

### 故意失败命令
```sh
python -m stridelens render missing-report.json --out should-not-exist.html
```
预期：缺失输入被拒绝，以非零退出码结束，且不发布报告。

### 证据与覆盖边界
证据使用真实 CPU 张量、直接标量地址 oracle、所有支持的稠密类型、跨类型与未对齐共享缓冲区、已知重叠/不相交用例、旧版 v1 快照、真实 Linear/BatchNorm 前向传播、畸形报告、CLI 子进程和可选真实浏览器检查。结论受枚举预算限制；未知不会被当作不重叠。这不是性能分析器或 GPU 测量工具。

### 支持状态
版本 0.1.3 支持 Python 3.10+，以及 float16/bfloat16/float32/float64、整数和 bool 的精确 CPU strided torch.Tensor 输入。本地验证环境为 Python 3.12.3 与 torch 2.12.0+cpu；渲染已保存证据时 PyTorch 可选。维护为尽力而为，不提供 SLA。

### 限制
不支持 CUDA、稀疏、量化、meta、复数/float8、共轭/负位标志和张量子类。默认最多 32 个张量、16 个轴，每个张量最多枚举 4,096 个元素。名称和形状仍可能属于敏感元数据。

## 稠密 CPU 类型与跨类型重叠

每个张量记录自己的 `element_size`，偏移量、内部重叠、视图范围和两两重叠都按该字节宽度计算。同一存储的跨类型视图（例如 float32 与其 float64/uint8 视图）会按实际共享字节数报告；未对齐的不同存储包装器也会按字节求交。

快照格式仍为 `stridelens.snapshot.v1`。旧的 v1 报告（包括此前的 float32 捕获）可以继续渲染。稀疏、meta 和张量子类仍会被拒绝；参数必须先由调用方显式 `detach()`。
