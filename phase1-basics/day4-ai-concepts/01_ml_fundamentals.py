"""
Day 4: AI/ML 核心概念 —— 对照前端工程师的思维模型

作为前端工程师，你每天都在做"输入 → 处理 → 输出"的事情：
- 用户输入表单 → 校验逻辑 → 显示结果
- API 返回数据 → 转换格式 → 渲染 UI

机器学习本质上也是这件事，只不过"处理逻辑"不是你手写的，
而是让机器从数据中自己学出来的。

本文件内容：
  1. 什么是机器学习（用前端类比）
  2. ML 的三大类型
  3. 用 scikit-learn 跑一个真实的 ML 模型
  4. 模型评估基础

运行方式: python 01_ml_fundamentals.py
依赖安装: uv add scikit-learn numpy pandas
"""

import numpy as np

# ============================================================
# 1. 什么是机器学习？—— 前端类比
# ============================================================
#
# 传统编程（你每天在做的）：
#   输入数据 + 手写规则 → 输出结果
#   例：if (age >= 18) return "成年人"
#
# 机器学习：
#   输入数据 + 期望输出 → 机器自己学出规则
#   例：给机器 1000 条 (年龄, 身高, 体重, ...) → "成年/未成年" 的数据
#       机器自己找出判断规则
#
# 前端类比：
# - 传统编程 ≈ 你手写 CSS 样式
# - 机器学习 ≈ 你给 AI 看一堆设计稿，它自己学会写 CSS
#
# 核心概念映射：
# - 数据集 (Dataset) ≈ API 返回的 JSON 数组
# - 特征 (Features) ≈ 对象的属性 { age, height, weight }
# - 标签 (Label) ≈ 你要预测的目标值 { category: "成年" }
# - 模型 (Model) ≈ 一个函数 f(features) → label
# - 训练 (Training) ≈ 让机器反复调参，直到函数输出接近正确答案
# - 预测 (Prediction) ≈ 用训练好的函数处理新数据

print("=" * 60)
print("1. 机器学习 = 从数据中学习规则")
print("=" * 60)

# 用代码感受一下"学习"的过程
# 假设我们要学一个简单规则：y = 2x + 1

# 训练数据（≈ 从 API 拿到的历史数据）
X_train = np.array([1, 2, 3, 4, 5]).reshape(-1, 1)  # 特征
y_train = np.array([3, 5, 7, 9, 11])                 # 标签（2x + 1）

print(f"训练数据 X: {X_train.flatten()}")
print(f"训练数据 y: {y_train}")
print("目标：让机器自己发现 y = 2x + 1 这个规则\n")


# ============================================================
# 2. 用 scikit-learn 训练第一个模型
# ============================================================
#
# scikit-learn ≈ ML 界的 React（最流行的 ML 框架之一）
# 它把复杂的数学封装成简单的 API：
#   model.fit(X, y)      → 训练（≈ 编译/构建）
#   model.predict(X_new) → 预测（≈ 运行/渲染）

from sklearn.linear_model import LinearRegression

print("=" * 60)
print("2. 第一个 ML 模型：线性回归")
print("=" * 60)

# 创建模型（≈ new LinearRegression()）
model = LinearRegression()

# 训练模型（≈ model.compile() + model.fit()）
# 机器会自动找到 y = wx + b 中的 w 和 b
model.fit(X_train, y_train)

# 查看机器学到的参数
w = model.coef_[0]       # 斜率（权重）
b = model.intercept_     # 截距（偏置）
print(f"机器学到的规则: y = {w:.1f}x + {b:.1f}")
print(f"实际规则:       y = 2.0x + 1.0")
print(f"学对了吗？ {'✅ 完美！' if abs(w - 2.0) < 0.01 and abs(b - 1.0) < 0.01 else '❌ 还差一点'}")

# 用模型预测新数据（≈ 调用训练好的函数）
X_new = np.array([6, 7, 8]).reshape(-1, 1)
predictions = model.predict(X_new)
print(f"\n预测 x={X_new.flatten()} 的结果: {predictions}")
print(f"实际值应该是:                    {[2*x+1 for x in [6, 7, 8]]}")


# ============================================================
# 3. ML 的三大类型 —— 对照前端场景
# ============================================================

print("\n" + "=" * 60)
print("3. ML 三大类型")
print("=" * 60)

print("""
┌─────────────────────────────────────────────────────────────┐
│  类型          │ 前端类比              │ 典型应用            │
├─────────────────────────────────────────────────────────────┤
│  监督学习       │ 有标准答案的考试       │ 分类、预测          │
│  (Supervised)  │ 给模型看带标签的数据    │ 垃圾邮件检测        │
│                │                       │ 房价预测            │
├─────────────────────────────────────────────────────────────┤
│  无监督学习     │ 自由分组讨论           │ 聚类、降维          │
│  (Unsupervised)│ 数据没有标签           │ 用户分群            │
│                │ 让模型自己发现规律      │ 异常检测            │
├─────────────────────────────────────────────────────────────┤
│  强化学习       │ 玩游戏通关            │ 游戏 AI             │
│  (Reinforcement)│ 通过奖惩学习策略      │ 机器人控制          │
│                │                       │ AlphaGo             │
└─────────────────────────────────────────────────────────────┘

对于 AI 全栈工程师，最常用的是监督学习。
LLM（大语言模型）本质上也是监督学习的一种变体。
""")


# ============================================================
# 4. 一个真实的分类问题 —— 鸢尾花分类
# ============================================================
#
# 这是 ML 界的 "Hello World"
# 任务：根据花的 4 个测量值（花萼长宽、花瓣长宽），判断是哪种鸢尾花
# 前端类比：根据用户行为数据（点击次数、停留时间、页面深度、设备类型），
#           判断用户是"高价值"还是"低价值"

from sklearn.datasets import load_iris
from sklearn.model_selection import train_test_split
from sklearn.tree import DecisionTreeClassifier
from sklearn.metrics import accuracy_score, classification_report

print("=" * 60)
print("4. 真实案例：鸢尾花分类")
print("=" * 60)

# 加载数据集（≈ fetch("/api/iris-data")）
iris = load_iris()
X = iris.data          # 特征：4 个测量值，shape = (150, 4)
y = iris.target        # 标签：0, 1, 2 三种花
feature_names = iris.feature_names
target_names = iris.target_names

print(f"数据集大小: {X.shape[0]} 条记录, {X.shape[1]} 个特征")
print(f"特征名称: {feature_names}")
print(f"类别名称: {list(target_names)}")
print(f"\n第一条数据: {dict(zip(feature_names, X[0]))}")
print(f"对应标签: {target_names[y[0]]}")

# --- 划分训练集和测试集 ---
# 前端类比：把数据分成"训练用"和"考试用"两部分
# 不能用考试题来训练，否则就是"作弊"（过拟合）
X_train, X_test, y_train, y_test = train_test_split(
    X, y,
    test_size=0.2,      # 20% 做测试（≈ 留 20% 数据做验证）
    random_state=42,     # 固定随机种子（≈ 保证每次结果一样，方便调试）
)
print(f"\n训练集: {len(X_train)} 条, 测试集: {len(X_test)} 条")

# --- 训练模型 ---
# 决策树 ≈ 一连串 if/else 判断
# 机器自动学习最优的判断条件和顺序
clf = DecisionTreeClassifier(random_state=42)
clf.fit(X_train, y_train)

# --- 预测 + 评估 ---
y_pred = clf.predict(X_test)
accuracy = accuracy_score(y_test, y_pred)

print(f"\n模型准确率: {accuracy:.1%}")
print(f"（意思是 {int(accuracy * len(y_test))}/{len(y_test)} 个预测正确）")

# 详细报告
print("\n分类报告:")
print(classification_report(y_test, y_pred, target_names=target_names))


# ============================================================
# 5. 模型评估 —— 不只是准确率
# ============================================================

print("=" * 60)
print("5. 模型评估指标")
print("=" * 60)

print("""
前端类比：你写了一个搜索功能，怎么评估好不好？

准确率 (Accuracy)：
  搜索结果中，正确的占多少？
  = 正确预测数 / 总预测数

精确率 (Precision)：
  搜索返回的结果中，有多少是真正相关的？
  ≈ "搜出来的东西靠不靠谱"
  例：垃圾邮件检测 → 标记为垃圾的邮件中，真的是垃圾的比例

召回率 (Recall)：
  所有相关结果中，有多少被搜索到了？
  ≈ "该搜出来的有没有漏掉"
  例：垃圾邮件检测 → 所有垃圾邮件中，被成功检测出来的比例

F1 Score：
  精确率和召回率的调和平均
  ≈ 综合评分

实际工作中的选择：
  - 宁可误报也不能漏报（医疗诊断）→ 重视召回率
  - 宁可漏报也不能误报（垃圾邮件）→ 重视精确率
""")


# ============================================================
# 6. 过拟合 vs 欠拟合 —— ML 最核心的概念
# ============================================================

print("=" * 60)
print("6. 过拟合 vs 欠拟合")
print("=" * 60)

print("""
前端类比：

欠拟合 (Underfitting)：
  ≈ 你的 CSS 太简单，只写了 * { color: black }
  模型太简单，没学到数据中的规律
  表现：训练集和测试集都表现差

过拟合 (Overfitting)：
  ≈ 你的 CSS 针对每个元素都写了 #id 选择器
  模型太复杂，把训练数据的噪声也学进去了
  表现：训练集表现好，测试集表现差（≈ 背答案但不会举一反三）

刚好 (Good Fit)：
  ≈ 你的 CSS 用了合理的 class 选择器
  模型复杂度适中，学到了真正的规律
  表现：训练集和测试集都表现好
""")

# 用代码演示过拟合
from sklearn.tree import DecisionTreeClassifier

# 过拟合的模型（不限制树的深度，会把每个训练样本都记住）
overfit_model = DecisionTreeClassifier(random_state=42)  # 不限制
overfit_model.fit(X_train, y_train)

# 适度的模型（限制树的深度）
good_model = DecisionTreeClassifier(max_depth=3, random_state=42)
good_model.fit(X_train, y_train)

print("过拟合模型:")
print(f"  训练集准确率: {overfit_model.score(X_train, y_train):.1%}")
print(f"  测试集准确率: {overfit_model.score(X_test, y_test):.1%}")

print("\n适度模型 (max_depth=3):")
print(f"  训练集准确率: {good_model.score(X_train, y_train):.1%}")
print(f"  测试集准确率: {good_model.score(X_test, y_test):.1%}")

print("\n如果训练集远高于测试集 → 过拟合")
print("如果两者都低 → 欠拟合")
print("如果两者都高且接近 → 刚好 ✅")


print("\n✅ Day 4 - Part 1 完成！")
print("下一步: 02_neural_networks.py —— 神经网络入门")
