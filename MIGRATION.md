# 兼容性迁移记录

## 环境与边界

目标是用户已经配置的环境：Python 3.14.9、PyTorch 2.14.1+cu132、
NumPy 2.5.2、pandas 3.1.0、Altair 6.3.0、spaCy 3.8.18。
保留原有 `pyproject.toml`、`uv.lock` 和 CUDA 源配置；没有降级依赖。
`requirements.txt` 改为读取同一份项目依赖，避免重新安装 2022 年版本。

## 修改范围

- TorchText 已停止开发。只用标准库补上本项目使用的词表接口和
  Multi30k 加载，不引入新的数据框架。
- 词表仍按频次降序、同频词字典序排列，保留 `min_freq=2`，以及
  `<s>`、`</s>`、`<blank>`、`<unk>` 的 0、1、2、3 编号。
  仍使用 train + valid + test 建词表，未顺便修改原来的数据划分方式。
- Multi30k 来自数据集官方仓库的原始 train、val、2016 Flickr test，
  保持德英句对顺序；返回普通列表供原有 DataLoader / DistributedSampler 使用。
  本地缓存可离线读取；下载通过临时文件完成后再替换，避免半份缓存。
- 词表缓存保存字符串列表和默认编号，使用 `weights_only=True` 读取，
  避免新版 PyTorch 无法读取旧的自定义对象。
  模型权重仍是相同的 `state_dict`，读取时显式指定 CPU 和 `weights_only=True`。
- spaCy 模型需按 README 安装，避免旧代码调用系统 `python` 安装到错误环境。
  没有改用空白 tokenizer 或其他分词算法。
- Altair 学习率图的带冒号列名改为显式字段编码；图中的学习率数据未变。
- 删除了一个新版 Flake8 报错的多余 `global` 声明。
- 同步 Notebook 的修改单元，清空这些单元的旧输出；CI 使用 Python 3.14
  和现有锁文件，并执行兼容性检查。

## 没有修改的算法

Encoder/Decoder、手写 attention、多头拆分和合并、前置 LayerNorm、
位置编码、mask、label smoothing、loss 归一化、greedy decode、Adam 参数、
学习率调度和梯度累积均保留原实现。

尤其没有替换成 `nn.Transformer`、融合 attention 或标准 `nn.LayerNorm`。
原 LayerNorm 的样本标准差计算和原训练循环的更新时机也不改动。

## 验证与限制

`tests/fixtures/legacy_model.npz` 来自修改前源码中的原始模型和训练定义，
在当前 PyTorch 上生成；不需要安装旧环境。来源与生成配置见同目录 README。
回归检查比较形状、输出数值、loss、全部参数梯度、训练后参数和未清空梯度。
CPU 和可用 CUDA 设备均检查，容差为 `rtol=1e-5`、`atol=1e-6`。
另外检查特殊编号、同频排序、OOV、缓存、句对顺序、padding/裁剪、图表和
Notebook 源码同步。测试使用小模型及本地数据，避免每次迁移验证都重训。

实际下载的 Multi30k 样本数为 29,000 / 1,014 / 1,000。
已在当前环境安装 spaCy 德英 3.8.0 模型，实际构建词表（德语 8,316、
英语 6,384）并验证缓存重读；真实 CUDA 批次形状为 `(2, 72)`，
解码器输出 `(2, 71, 8)`，归一化 loss 为约 7.59918，所有参数梯度有限。
这个小模型检查验证了数据加载到反向传播的完整路径，不衡量翻译质量。
未执行完整的 8 轮翻译训练，也未验证多 GPU 分布式训练；原有 NCCL 路径
在 Windows 上不可用，单 GPU CUDA 路径保持原样。

这证明的是同一现代环境下迁移前后的计算一致，不是跨 PyTorch 版本的
逐位复现，也不代表新版 spaCy 与 2022 年模型分词结果必然完全相同。
旧 TorchText `vocab.pt` 不能直接读取，遇到它会明确报错。若要复用历史
模型权重，必须先在可读取旧缓存的原环境中导出词表 token 顺序，确认
编号一致后再使用；不能仅重建词表就假定与旧权重兼容。

## 上游依据

- [TorchText 停止开发说明](https://docs.pytorch.org/text/stable/)
- [TorchText 0.12 词表排序和特殊符号逻辑](https://docs.pytorch.org/text/0.12.0/_modules/torchtext/vocab/vocab_factory.html)
- [TorchText 0.12 Multi30k 原始实现](https://github.com/pytorch/text/blob/v0.12.0/torchtext/datasets/multi30k.py)
- [Multi30k 官方原始数据](https://github.com/multi30k/dataset/tree/master/data/task1/raw)
- [PyTorch 序列化与 weights_only](https://docs.pytorch.org/docs/2.14/notes/serialization.html)
- [Altair 字段编码](https://altair-viz.github.io/user_guide/encodings/index.html)
