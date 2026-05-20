# AI/ML 核心概念速查表

随时查阅，不用死记。

## 核心术语对照

| AI 术语 | 前端类比 | 含义 |
|---------|---------|------|
| 数据集 (Dataset) | API 返回的 JSON 数组 | 用于训练和测试的数据 |
| 特征 (Feature) | 对象的属性 `{ age, name }` | 输入变量 |
| 标签 (Label) | 要预测的目标值 | 输出变量 |
| 模型 (Model) | 一个函数 `f(x) → y` | 从特征到标签的映射 |
| 训练 (Training) | 编译/构建 | 让模型从数据中学习 |
| 预测 (Inference) | 运行/渲染 | 用训练好的模型处理新数据 |
| 过拟合 (Overfitting) | 针对每个元素写 `#id` 选择器 | 模型记住了训练数据，泛化差 |
| 欠拟合 (Underfitting) | 只写了 `* { color: black }` | 模型太简单，没学到规律 |
| 超参数 (Hyperparameter) | 组件的配置项 / props | 训练前手动设置的参数 |
| 损失函数 (Loss) | diff 算法的差异度量 | 衡量预测值和真实值的差距 |

## ML 三大类型

| 类型 | 数据特点 | 典型算法 | 应用场景 |
|------|---------|---------|---------|
| 监督学习 | 有标签 | 线性回归、决策树、随机森林、神经网络 | 分类、预测 |
| 无监督学习 | 无标签 | K-Means、PCA、DBSCAN | 聚类、降维 |
| 强化学习 | 奖惩信号 | Q-Learning、PPO | 游戏、机器人 |

## 常用算法速查

| 算法 | 类型 | 适用场景 | 优点 | 缺点 |
|------|------|---------|------|------|
| 线性回归 | 回归 | 预测连续值 | 简单、可解释 | 只能学线性关系 |
| 逻辑回归 | 分类 | 二分类 | 简单、快速 | 只能学线性边界 |
| 决策树 | 分类/回归 | 通用 | 可解释、不需要缩放 | 容易过拟合 |
| 随机森林 | 分类/回归 | 通用 | 效果好、不易过拟合 | 较慢、不可解释 |
| SVM | 分类 | 小数据集 | 效果好 | 大数据集慢 |
| KNN | 分类 | 简单任务 | 直觉简单 | 大数据集慢 |
| 神经网络 | 通用 | 复杂模式 | 能学任意函数 | 需要大量数据 |

## scikit-learn 常用 API

```python
from sklearn.model_selection import train_test_split, cross_val_score
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.metrics import accuracy_score, classification_report

# 划分数据
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

# 标准化
scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)   # fit + transform 训练集
X_test_scaled = scaler.transform(X_test)          # 只 transform 测试集！

# 训练模型（所有模型 API 一样）
model.fit(X_train, y_train)

# 预测
y_pred = model.predict(X_test)

# 评估
accuracy = accuracy_score(y_test, y_pred)
print(classification_report(y_test, y_pred))

# 交叉验证
scores = cross_val_score(model, X, y, cv=5)
print(f"平均准确率: {scores.mean():.2f} ± {scores.std():.2f}")
```

## Pandas 常用操作

```python
import pandas as pd

# 读取数据
df = pd.read_csv("data.csv")
df = pd.DataFrame({"col1": [1, 2], "col2": [3, 4]})

# 查看数据
df.head()              # 前 5 行
df.shape               # (行数, 列数)
df.dtypes              # 数据类型
df.describe()          # 统计摘要
df.isnull().sum()      # 缺失值统计

# 选择和筛选
df["col"]              # 选择列
df[df["age"] > 30]     # 条件筛选
df[["col1", "col2"]]   # 选择多列

# 处理缺失值
df.dropna()                        # 删除缺失行
df["col"].fillna(df["col"].mean()) # 均值填充
df["col"].fillna(0)                # 固定值填充

# 分组聚合
df.groupby("dept")["salary"].mean()
df.groupby("dept").agg({"salary": "mean", "age": "count"})

# 排序
df.sort_values("salary", ascending=False)

# 编码
pd.get_dummies(df["city"], prefix="city")  # 独热编码
df["level"].map({"低": 0, "中": 1, "高": 2})  # 手动映射
```

## NumPy 常用操作

```python
import numpy as np

# 创建数组
a = np.array([1, 2, 3])
b = np.zeros((3, 4))          # 3x4 全零矩阵
c = np.ones((2, 3))           # 2x3 全一矩阵
d = np.random.randn(3, 4)     # 3x4 随机矩阵（标准正态分布）

# 形状操作
a.reshape(-1, 1)     # 变成列向量
a.flatten()          # 展平
a.shape              # 查看形状

# 数学运算
a + b                # 逐元素加
a * b                # 逐元素乘
a @ b                # 矩阵乘法（≈ 点积）
np.dot(a, b)         # 同上
np.sum(a)            # 求和
np.mean(a)           # 均值
np.max(a)            # 最大值
np.exp(a)            # e^x
np.log(a)            # ln(x)
```

## 激活函数

| 函数 | 公式 | 输出范围 | 用途 |
|------|------|---------|------|
| Sigmoid | 1/(1+e^(-x)) | (0, 1) | 二分类输出层 |
| ReLU | max(0, x) | [0, +∞) | 隐藏层（最常用） |
| Softmax | e^xi / Σe^xj | (0, 1)，和为1 | 多分类输出层 |
| Tanh | (e^x-e^(-x))/(e^x+e^(-x)) | (-1, 1) | 隐藏层（较少用） |

## 模型评估指标

| 指标 | 含义 | 公式 | 适用场景 |
|------|------|------|---------|
| Accuracy | 整体正确率 | 正确数/总数 | 类别均衡时 |
| Precision | 预测为正的准确率 | TP/(TP+FP) | 误报代价高时 |
| Recall | 实际为正的召回率 | TP/(TP+FN) | 漏报代价高时 |
| F1 Score | Precision 和 Recall 的调和平均 | 2PR/(P+R) | 综合评估 |
| AUC-ROC | 分类器整体性能 | ROC 曲线下面积 | 二分类综合评估 |

## 数据预处理 Checklist

- [ ] 查看数据形状和类型 (`df.shape`, `df.dtypes`)
- [ ] 检查缺失值 (`df.isnull().sum()`)
- [ ] 处理缺失值（删除/填充）
- [ ] 检查异常值（`df.describe()` 看 min/max）
- [ ] 编码分类变量（Label/One-Hot）
- [ ] 特征缩放（StandardScaler/MinMaxScaler）
- [ ] 划分训练集/测试集
- [ ] 特征工程（创造新特征）

## LLM 关键概念

| 概念 | 含义 | 前端类比 |
|------|------|---------|
| Token | 模型处理的最小文本单位 | 虚拟 DOM 节点 |
| Context Window | 一次能处理的最大 Token 数 | 浏览器内存限制 |
| Temperature | 输出随机性控制 (0=确定, 1=随机) | random seed |
| Prompt | 给模型的输入文本 | 组件的 Props |
| Embedding | 文本的向量表示 | 哈希值 |
| Fine-tuning | 在特定数据上继续训练 | 主题定制 |
| RAG | 检索增强生成 | 搜索 + 生成 |
| Transformer | LLM 的核心架构 | React 的 Fiber 架构 |

## 常见陷阱

1. **数据泄露**：用测试集的信息做预处理（如用全部数据算均值再划分）→ 先划分再预处理
2. **忘记标准化**：神经网络和 SVM 对特征尺度敏感 → 记得 StandardScaler
3. **类别不均衡**：正负样本比例悬殊时，准确率没意义 → 看 F1/AUC
4. **过拟合**：训练集 99%，测试集 60% → 加正则化、减少特征、增加数据
5. **特征选择**：不是特征越多越好 → 无关特征会引入噪声
6. **随机种子**：不设 random_state 每次结果不同 → 实验时固定种子
7. **fit_transform vs transform**：训练集用 fit_transform，测试集只用 transform
