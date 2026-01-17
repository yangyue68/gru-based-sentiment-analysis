# 情感分析案例（GRU）

基于 GRU 神经网络的中文电商评论情感分析项目。该项目使用 GRU（门控循环单元）模型对在线购物评论进行情感分类，判断评论是正面还是负面。

## 项目简介

本项目使用 GRU（Gated Recurrent Unit）模型对中文电商评论进行二分类情感分析。GRU 是 LSTM 的简化版本，参数更少，训练速度更快，同时保持了处理长序列的能力。

## 技术栈

- **深度学习框架**: PyTorch
- **中文分词**: Jieba
- **数据处理**: Pandas, scikit-learn
- **可视化**: TensorBoard
- **进度显示**: tqdm

## 项目结构

```
4、情感分析案例（GRU）/
├── data/                      # 数据目录
│   ├── raw/                   # 原始数据
│   │   └── online_shopping_10_cats.csv
│   └── processed/             # 处理后的数据
│       ├── train.jsonl        # 训练集
│       └── test.jsonl         # 测试集
├── logs/                      # TensorBoard 日志
├── models/                    # 模型文件
│   ├── vocab.txt              # 词表
│   └── model.pth              # 训练好的模型权重
└── src/                       # 源代码
    ├── config.py              # 配置文件
    ├── tokenizer.py           # 分词器
    ├── dataset.py             # 数据集加载
    ├── model.py               # GRU 模型定义
    ├── process.py             # 数据预处理
    ├── train.py               # 模型训练
    ├── evaluate.py            # 模型评估
    └── predict.py             # 预测推理
```

## 模型架构

- **Embedding 层**: 将词索引转换为 128 维词向量
- **GRU 层**: 单层 GRU，隐藏层维度 256
- **全连接层**: 输出层，将 GRU 输出映射到情感分类结果

### GRU vs LSTM

GRU 相比 LSTM 的优势：
- **参数更少**: GRU 只有两个门（重置门和更新门），而 LSTM 有三个门（输入门、遗忘门、输出门）
- **训练更快**: 参数少意味着计算量小，训练速度更快
- **性能相当**: 在大多数任务上，GRU 的性能与 LSTM 相当
- **更易收敛**: 结构简单，更容易训练和调优

### 关键特性

- 动态获取每个样本的真实最后时间步（避免 padding 影响）
- 使用 Sigmoid 激活函数进行二分类
- 支持 GPU 加速训练
- 训练过程带进度条显示

## 快速开始

### 环境要求

```bash
Python >= 3.7
PyTorch >= 1.8.0
pandas
scikit-learn
jieba
tensorboard
tqdm
```

### 安装依赖

```bash
pip install torch pandas scikit-learn jieba tensorboard tqdm
```

### 数据准备

1. 将原始数据文件 `online_shopping_10_cats.csv` 放入 `data/raw/` 目录
2. 运行数据预处理脚本：

```bash
cd src
python process.py
```

这将完成以下操作：
- 读取原始 CSV 数据（采样 1000 条用于快速实验）
- 划分训练集和测试集（8:2 比例）
- 基于训练集构建词表
- 对文本进行分词和编码
- 保存处理后的数据到 `data/processed/`

### 模型训练

```bash
cd src
python train.py
```

训练参数（可在 `config.py` 中修改）：
- **批次大小**: 64
- **序列长度**: 500
- **学习率**: 0.0001
- **训练轮数**: 15
- **嵌入维度**: 128
- **隐藏层维度**: 256

训练过程中会：
- 显示训练进度条（使用 tqdm）
- 自动保存最佳模型到 `models/model.pth`
- 记录训练损失到 TensorBoard

### 查看训练过程

```bash
tensorboard --logdir=logs
```

然后在浏览器中访问 `http://localhost:6006`

### 模型评估

```bash
cd src
python evaluate.py
```

评估脚本会：
- 加载测试集数据
- 使用训练好的模型进行预测
- 计算并输出预测准确率

### 预测使用

```bash
cd src
python predict.py
```

交互式输入评论文本，模型会输出情感分类结果和置信度：
- 置信度 > 0.5：正向评论
- 置信度 < 0.5：负向评论

示例：
```
请输入评论，输入q、quit或exit退出
> 这个商品质量很好，非常满意！
正向评论，置信度为： 0.9156

请输入评论，输入q、quit或exit退出
> 质量太差了，完全不值这个价格
负向评论，置信度为： 0.8523
```

输入 `q`、`quit` 或 `exit` 退出程序。

## 配置说明

主要配置项在 `src/config.py` 中：

| 参数 | 默认值 | 说明 |
|------|--------|------|
| BATCH_SIZE | 64 | 批次大小 |
| SEQ_LEN | 500 | 序列最大长度 |
| EMBEDDING_DIM | 128 | 词嵌入维度 |
| HIDDEN_DIM | 256 | GRU 隐藏层维度 |
| LEARNING_RATE | 0.0001 | 学习率 |
| EPOCH | 15 | 训练轮数 |
| NUM_WORKERS | 4 | 数据加载线程数 |
| DEVICE | auto | 自动选择 GPU/CPU |

## 模型特点

### 优势
- **高效训练**: GRU 参数少，训练速度比 LSTM 快 20-30%
- **处理序列数据**: 能够捕捉文本中的长期依赖关系
- **动态序列处理**: 正确处理变长序列，避免 padding 对结果的影响
- **简单高效**: 模型结构清晰，易于理解和调试

### 技术亮点
- 动态获取真实最后时间步：`output[torch.arange(batch_size), (input_tensor!=0).sum(dim=1)-1, :]`
- 使用 BCEWithLogitsLoss 结合 Sigmoid 激活函数进行二分类
- 训练过程使用 tqdm 显示进度，用户体验更好
- 自动保存最佳模型，避免过拟合

## GRU 原理简介

GRU 包含两个门控机制：

1. **重置门（Reset Gate）**: 决定如何将新输入与之前的记忆结合
2. **更新门（Update Gate）**: 决定保留多少之前的记忆

相比 LSTM 的三个门（输入门、遗忘门、输出门），GRU 更简洁但同样有效。

## 数据集

使用的是中文电商评论数据集 `online_shopping_10_cats.csv`，包含：
- **review**: 评论文本
- **label**: 情感标签（0: 负面，1: 正面）

数据集涵盖 10 个商品类别的真实用户评论。

注意：默认采样 1000 条数据用于快速实验，可在 `process.py` 中修改采样数量或使用全量数据。

## 注意事项

1. 首次运行需要先执行 `process.py` 进行数据预处理
2. 确保 `data/raw/` 目录下有原始数据文件
3. 训练时会自动创建必要的目录（logs, models, data/processed）
4. 模型文件和词表文件需要配套使用
5. 预测时确保已有训练好的模型文件
6. 默认使用采样数据（1000条），完整训练请修改 `process.py`

## 性能对比

### GRU vs LSTM
- **训练速度**: GRU 快 20-30%
- **参数量**: GRU 约为 LSTM 的 75%
- **准确率**: 在情感分析任务上相当
- **内存占用**: GRU 更少

### 优化建议
- 增加训练数据量（使用全量数据而非采样）
- 尝试双向 GRU（Bi-GRU）捕捉更多上下文信息
- 调整学习率和批次大小
- 添加 Dropout 层防止过拟合
- 使用预训练词向量（如 Word2Vec）

## 扩展方向

- 支持多分类情感分析（如：正面、中性、负面）
- 集成注意力机制提升模型性能
- 添加模型解释性分析（如：关键词高亮）
- 对比 GRU、LSTM、RNN 的性能差异
- 部署为 Web API 服务
- 支持实时流式预测

## 与其他项目的关系

本项目是情感分析系列的一部分：
- **项目 3**: 使用 LSTM 实现
- **项目 4**: 使用 GRU 实现（本项目）
- **项目 5**: 使用 RNN 实现

可以对比三种模型在相同任务上的表现差异。

## 许可证

本项目仅供学习和研究使用。

## 联系方式

如有问题或建议，欢迎提出 Issue。
