"""
Day 4: 神经网络入门 —— 从零理解深度学习

神经网络听起来很玄，但本质上就是一个"超级复杂的函数"。
前端类比：React 组件可以嵌套组合，神经网络也是一层层函数的组合。

本文件内容：
  1. 神经网络 = 函数的组合
  2. 核心概念：层、权重、激活函数
  3. 用 NumPy 手写一个最简单的神经网络
  4. 用 scikit-learn 的 MLPClassifier 体验真实神经网络

运行方式: python 02_neural_networks.py
"""

import numpy as np

# ============================================================
# 1. 神经网络 = 函数的组合
# ============================================================
#
# 前端类比：
#   React 组件:  App → Layout → Sidebar → MenuItem
#   神经网络:    输入层 → 隐藏层1 → 隐藏层2 → 输出层
#
# 每一层做的事情：
#   output = activation(weights * input + bias)
#
# 用 JS 来理解：
#   // 一个"神经元"就是这样一个函数
#   const neuron = (inputs, weights, bias) => {
#     const sum = inputs.reduce((acc, x, i) => acc + x * weights[i], 0) + bias
#     return activation(sum)  // 激活函数决定是否"激活"这个神经元
#   }

print("=" * 60)
print("1. 神经网络 = 函数的组合")
print("=" * 60)

print("""
一个神经网络的结构：

  输入层          隐藏层           输出层
  (特征)         (学习规律)        (预测结果)

  x1 ──┐
       ├──→ [h1] ──┐
  x2 ──┤           ├──→ [output]
       ├──→ [h2] ──┘
  x3 ──┘

  每条线 = 一个权重 (weight)
  每个节点 = 加权求和 + 激活函数

前端类比：
  - 输入层 ≈ props（组件接收的数据）
  - 隐藏层 ≈ 中间组件（数据转换和处理）
  - 输出层 ≈ 最终渲染的 UI
  - 权重 ≈ 组件内部的状态/配置
  - 训练 ≈ 不断调整配置直到 UI 看起来对
""")


# ============================================================
# 2. 激活函数 —— 给神经网络加入"非线性"
# ============================================================
#
# 如果没有激活函数，多层神经网络等价于单层（线性叠加还是线性）
# 激活函数让网络能学习复杂的非线性关系
#
# 前端类比：
# - 没有激活函数 ≈ 只用 <div>，无论嵌套多少层都是一样的
# - 有激活函数 ≈ 每层用不同的组件（div, span, button），组合出复杂 UI

print("=" * 60)
print("2. 常见激活函数")
print("=" * 60)


def sigmoid(x):
    """Sigmoid: 把任意数压缩到 (0, 1) 之间，≈ 概率"""
    return 1 / (1 + np.exp(-x))


def relu(x):
    """ReLU: 负数变 0，正数不变。简单粗暴但效果好"""
    return np.maximum(0, x)


def softmax(x):
    """Softmax: 把一组数变成概率分布（和为 1），用于多分类"""
    exp_x = np.exp(x - np.max(x))  # 减去最大值防止溢出
    return exp_x / exp_x.sum()


# 演示
x = np.array([-2, -1, 0, 1, 2])
print(f"输入:    {x}")
print(f"Sigmoid: {np.round(sigmoid(x.astype(float)), 3)}")
print(f"ReLU:    {relu(x)}")
print(f"Softmax: {np.round(softmax(x.astype(float)), 3)} (和={softmax(x.astype(float)).sum():.1f})")

print("""
选择指南：
  - 隐藏层：通常用 ReLU（计算快，效果好）
  - 二分类输出：用 Sigmoid（输出 0~1 的概率）
  - 多分类输出：用 Softmax（输出每个类别的概率）
""")


# ============================================================
# 3. 手写一个最简单的神经网络
# ============================================================
#
# 目标：学习 XOR（异或）运算
# XOR 是经典的非线性问题，单层感知器无法解决
#
# 输入    输出
# 0, 0 → 0
# 0, 1 → 1
# 1, 0 → 1
# 1, 1 → 0

print("=" * 60)
print("3. 手写神经网络：学习 XOR")
print("=" * 60)

# 训练数据
X = np.array([[0, 0], [0, 1], [1, 0], [1, 1]])
y = np.array([[0], [1], [1], [0]])

# 网络结构：2 输入 → 4 隐藏 → 1 输出
np.random.seed(42)

# 随机初始化权重（≈ 组件的初始 state）
weights_hidden = np.random.randn(2, 4) * 0.5   # 输入层 → 隐藏层
bias_hidden = np.zeros((1, 4))
weights_output = np.random.randn(4, 1) * 0.5   # 隐藏层 → 输出层
bias_output = np.zeros((1, 1))

learning_rate = 0.5  # 学习率（≈ 每次调整参数的步长）


def sigmoid_derivative(x):
    """Sigmoid 的导数，用于反向传播"""
    return x * (1 - x)


# 训练过程（≈ 反复调参直到结果正确）
print("开始训练...")
for epoch in range(10000):
    # --- 前向传播 (Forward Pass) ---
    # ≈ React 的渲染过程：数据从 props 一层层传到最终 UI
    hidden = sigmoid(X @ weights_hidden + bias_hidden)
    output = sigmoid(hidden @ weights_output + bias_output)

    # --- 计算误差 ---
    # ≈ 对比实际 UI 和设计稿的差异
    error = y - output

    # --- 反向传播 (Backpropagation) ---
    # ≈ React 的 reconciliation：找出哪里需要更新
    # 从输出层往回算，每一层的权重该怎么调
    output_delta = error * sigmoid_derivative(output)
    hidden_error = output_delta @ weights_output.T
    hidden_delta = hidden_error * sigmoid_derivative(hidden)

    # --- 更新权重 ---
    # ≈ setState：根据 diff 更新组件状态
    weights_output += hidden.T @ output_delta * learning_rate
    bias_output += np.sum(output_delta, axis=0, keepdims=True) * learning_rate
    weights_hidden += X.T @ hidden_delta * learning_rate
    bias_hidden += np.sum(hidden_delta, axis=0, keepdims=True) * learning_rate

    if epoch % 2000 == 0:
        loss = np.mean(np.abs(error))
        print(f"  Epoch {epoch:5d}, 平均误差: {loss:.4f}")

# 测试结果
print("\n训练完成！测试结果:")
hidden = sigmoid(X @ weights_hidden + bias_hidden)
output = sigmoid(hidden @ weights_output + bias_output)

for i in range(4):
    pred = output[i][0]
    expected = y[i][0]
    print(f"  输入: {X[i]} → 预测: {pred:.3f} (四舍五入: {round(pred)}) | 期望: {expected}")


# ============================================================
# 4. 用 scikit-learn 的 MLPClassifier
# ============================================================
#
# 实际工作中不会手写神经网络，用框架就好
# MLP = Multi-Layer Perceptron（多层感知器）= 最基础的神经网络

print("\n" + "=" * 60)
print("4. 用 scikit-learn 训练神经网络")
print("=" * 60)

from sklearn.neural_network import MLPClassifier
from sklearn.datasets import load_iris
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

# 加载鸢尾花数据
iris = load_iris()
X_iris, y_iris = iris.data, iris.target
X_train, X_test, y_train, y_test = train_test_split(
    X_iris, y_iris, test_size=0.2, random_state=42
)

# 数据标准化（≈ CSS normalize，让所有特征在同一尺度上）
# 神经网络对数据尺度敏感，不标准化可能训练不动
scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)

# 创建并训练神经网络
mlp = MLPClassifier(
    hidden_layer_sizes=(10, 5),  # 两个隐藏层，分别 10 和 5 个神经元
    activation='relu',            # 激活函数
    max_iter=1000,                # 最大训练轮数
    random_state=42,
)
mlp.fit(X_train_scaled, y_train)

# 评估
train_acc = mlp.score(X_train_scaled, y_train)
test_acc = mlp.score(X_test_scaled, y_test)
print(f"训练集准确率: {train_acc:.1%}")
print(f"测试集准确率: {test_acc:.1%}")
print(f"网络结构: 4(输入) → 10 → 5 → 3(输出)")
print(f"训练轮数: {mlp.n_iter_}")


# ============================================================
# 5. 从传统 ML 到深度学习的路线图
# ============================================================

print("\n" + "=" * 60)
print("5. 技术路线图")
print("=" * 60)

print("""
传统 ML（scikit-learn）：
  ├── 线性回归 → 预测连续值（房价、销量）
  ├── 逻辑回归 → 二分类（是/否、垃圾/正常）
  ├── 决策树/随机森林 → 分类 + 回归（可解释性强）
  ├── SVM → 分类（小数据集效果好）
  └── KNN → 分类（最简单直觉的算法）

深度学习（PyTorch / TensorFlow）：
  ├── CNN（卷积神经网络）→ 图像识别、计算机视觉
  ├── RNN/LSTM → 序列数据（时间序列、早期 NLP）
  ├── Transformer → NLP 革命（BERT, GPT 的基础）
  └── LLM（大语言模型）→ ChatGPT, Claude 等

作为 AI 全栈工程师，你需要：
  ✅ 理解基本概念（今天学的）
  ✅ 会用 API 调用模型（明天学 LLM）
  ✅ 了解 Transformer 架构（Day 5）
  ❌ 不需要从零训练大模型（那是研究员的事）
""")


print("\n✅ Day 4 - Part 2 完成！")
print("下一步: 03_data_preprocessing.py —— 数据预处理（ML 工程师 80% 的时间）")
