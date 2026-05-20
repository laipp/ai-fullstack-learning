"""
Day 4 练习题 —— 动手巩固 AI/ML 核心概念

每道题都有提示和验证，写完后运行 python 06_exercises.py 验证。
"""

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import accuracy_score

# ============================================================
# 练习 1: 数据探索
# ============================================================
# 给你一份"员工离职预测"数据，先做数据探索
#
# 任务：
# 1. 找出数据中有多少缺失值
# 2. 计算各部门的平均满意度
# 3. 找出离职率最高的部门

np.random.seed(42)
n = 200
departments = np.random.choice(["工程", "销售", "市场", "HR"], n, p=[0.4, 0.3, 0.2, 0.1])
satisfaction = np.random.normal(0.6, 0.2, n).clip(0, 1)
# 销售部门满意度偏低
satisfaction[departments == "销售"] -= 0.15
satisfaction = satisfaction.clip(0, 1)

hours = np.random.normal(45, 8, n).clip(20, 80)
salary = np.random.choice(["低", "中", "高"], n, p=[0.4, 0.4, 0.2])

# 离职概率受满意度和工时影响
leave_prob = (0.3 - 0.4 * satisfaction + 0.005 * hours).clip(0.05, 0.9)
left = (np.random.random(n) < leave_prob).astype(int)

employee_df = pd.DataFrame({
    "department": departments,
    "satisfaction": np.round(satisfaction, 2),
    "hours_per_week": np.round(hours, 1),
    "salary_level": salary,
    "left": left,
})

# 制造缺失值
mask = np.random.random(n) < 0.08
employee_df.loc[mask, "satisfaction"] = np.nan

# TODO: 完成以下任务
# 1. 计算总缺失值数量
total_missing = employee_df.isnull().sum().sum()

# 2. 计算各部门平均满意度（提示：groupby）
dept_satisfaction = employee_df.groupby("department")["satisfaction"].mean()

# 3. 计算各部门离职率（left 列的均值就是离职率）
dept_turnover = employee_df.groupby("department")["left"].mean()
highest_turnover_dept = dept_turnover.idxmax()

# 验证
assert isinstance(total_missing, (int, np.integer)), "total_missing 应该是整数"
assert total_missing > 0, "数据中应该有缺失值"
assert isinstance(dept_satisfaction, pd.Series), "dept_satisfaction 应该是 Series"
assert len(dept_satisfaction) == 4, "应该有 4 个部门"
assert isinstance(highest_turnover_dept, str), "highest_turnover_dept 应该是字符串"
print(f"✅ 练习 1 通过")
print(f"   缺失值: {total_missing}")
print(f"   各部门满意度: {dict(np.round(dept_satisfaction, 3))}")
print(f"   离职率最高的部门: {highest_turnover_dept} ({dept_turnover[highest_turnover_dept]:.1%})")


# ============================================================
# 练习 2: 数据预处理
# ============================================================
# 对上面的员工数据做预处理，为建模做准备
#
# 任务：
# 1. 填充 satisfaction 的缺失值（用中位数）
# 2. 对 salary_level 做标签编码（低=0, 中=1, 高=2）
# 3. 对 department 做独热编码
# 4. 标准化数值特征

# TODO: 完成预处理
df_processed = employee_df.copy()

# 1. 填充缺失值
median_satisfaction = df_processed["satisfaction"].median()
df_processed["satisfaction"] = df_processed["satisfaction"].fillna(median_satisfaction)

# 2. 标签编码 salary_level（有序类别）
salary_map = {"低": 0, "中": 1, "高": 2}
df_processed["salary_encoded"] = df_processed["salary_level"].map(salary_map)

# 3. 独热编码 department
dept_dummies = pd.get_dummies(df_processed["department"], prefix="dept")
df_processed = pd.concat([df_processed, dept_dummies], axis=1)

# 4. 准备特征矩阵（去掉原始分类列和目标列）
feature_cols = ["satisfaction", "hours_per_week", "salary_encoded"] + list(dept_dummies.columns)
X = df_processed[feature_cols].values
y = df_processed["left"].values

# 5. 标准化
scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)

# 验证
assert df_processed["satisfaction"].isnull().sum() == 0, "还有缺失值"
assert set(df_processed["salary_encoded"].unique()) <= {0, 1, 2}, "salary 编码不对"
assert X_scaled.shape[1] == len(feature_cols), "特征数量不对"
assert abs(X_scaled.mean()) < 0.1, "标准化后均值应接近 0"
print(f"\n✅ 练习 2 通过")
print(f"   特征数量: {X_scaled.shape[1]}")
print(f"   标准化后均值: {X_scaled.mean():.4f}, 标准差: {X_scaled.std():.4f}")


# ============================================================
# 练习 3: 训练并对比模型
# ============================================================
# 用预处理好的数据训练模型，对比不同算法的效果
#
# 任务：
# 1. 划分训练集和测试集（80/20）
# 2. 训练逻辑回归和随机森林
# 3. 对比两个模型的准确率
# 4. 输出更好的模型名称

from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier

# TODO: 完成模型训练和对比

# 1. 划分数据
X_train, X_test, y_train, y_test = train_test_split(
    X_scaled, y, test_size=0.2, random_state=42
)

# 2. 训练逻辑回归
lr_model = LogisticRegression(random_state=42)
lr_model.fit(X_train, y_train)
lr_accuracy = lr_model.score(X_test, y_test)

# 3. 训练随机森林
rf_model = RandomForestClassifier(n_estimators=100, random_state=42)
rf_model.fit(X_train, y_train)
rf_accuracy = rf_model.score(X_test, y_test)

# 4. 选出更好的模型
better_model = "随机森林" if rf_accuracy > lr_accuracy else "逻辑回归"

# 验证
assert 0.4 < lr_accuracy < 1.0, f"逻辑回归准确率异常: {lr_accuracy}"
assert 0.4 < rf_accuracy < 1.0, f"随机森林准确率异常: {rf_accuracy}"
assert better_model in ["逻辑回归", "随机森林"], "better_model 值不对"
print(f"\n✅ 练习 3 通过")
print(f"   逻辑回归准确率: {lr_accuracy:.1%}")
print(f"   随机森林准确率: {rf_accuracy:.1%}")
print(f"   更好的模型: {better_model}")


# ============================================================
# 练习 4: 特征工程
# ============================================================
# 创造新特征，看能否提升模型效果
#
# 任务：
# 1. 创建 "overworked" 特征：hours_per_week > 50 且 satisfaction < 0.4
# 2. 创建 "satisfaction_hours_ratio" 特征：satisfaction / hours_per_week
# 3. 用新特征重新训练随机森林，对比效果

df_fe = df_processed.copy()

# TODO: 创建新特征
# 1. overworked: 过度工作且不满意
df_fe["overworked"] = ((df_fe["hours_per_week"] > 50) & (df_fe["satisfaction"] < 0.4)).astype(int)

# 2. satisfaction_hours_ratio: 满意度/工时比
df_fe["satisfaction_hours_ratio"] = df_fe["satisfaction"] / df_fe["hours_per_week"]

# 3. 重新准备特征
new_feature_cols = feature_cols + ["overworked", "satisfaction_hours_ratio"]
X_new = df_fe[new_feature_cols].values

scaler_new = StandardScaler()
X_new_scaled = scaler_new.fit_transform(X_new)

X_train_new, X_test_new, y_train_new, y_test_new = train_test_split(
    X_new_scaled, y, test_size=0.2, random_state=42
)

rf_model_new = RandomForestClassifier(n_estimators=100, random_state=42)
rf_model_new.fit(X_train_new, y_train_new)
rf_accuracy_new = rf_model_new.score(X_test_new, y_test_new)

improved = rf_accuracy_new > rf_accuracy

# 验证
assert "overworked" in df_fe.columns, "缺少 overworked 特征"
assert "satisfaction_hours_ratio" in df_fe.columns, "缺少 satisfaction_hours_ratio 特征"
assert 0.4 < rf_accuracy_new < 1.0, f"新模型准确率异常: {rf_accuracy_new}"
print(f"\n✅ 练习 4 通过")
print(f"   原始随机森林准确率: {rf_accuracy:.1%}")
print(f"   新特征随机森林准确率: {rf_accuracy_new:.1%}")
print(f"   特征工程{'提升了' if improved else '没有提升'}效果 {'✅' if improved else '（这很正常，不是所有特征都有用）'}")


# ============================================================
# 练习 5: 手写 Sigmoid 和简单前向传播
# ============================================================
# 用 NumPy 实现一个单层神经网络的前向传播
#
# 任务：
# 1. 实现 sigmoid 函数
# 2. 实现前向传播：output = sigmoid(X @ weights + bias)
# 3. 计算预测结果

# TODO: 实现 sigmoid
def my_sigmoid(x: np.ndarray) -> np.ndarray:
    """Sigmoid 激活函数: 1 / (1 + e^(-x))"""
    return 1 / (1 + np.exp(-x))


# TODO: 实现前向传播
def forward_pass(X: np.ndarray, weights: np.ndarray, bias: float) -> np.ndarray:
    """
    单层神经网络前向传播
    X: 输入矩阵 (n_samples, n_features)
    weights: 权重向量 (n_features, 1)
    bias: 偏置
    返回: 预测概率 (n_samples, 1)
    """
    z = X @ weights + bias
    return my_sigmoid(z)


# 测试数据
test_X = np.array([[1, 2], [3, 4], [5, 6]])
test_weights = np.array([[0.5], [-0.3]])
test_bias = 0.1

predictions = forward_pass(test_X, test_weights, test_bias)

# 验证
assert my_sigmoid(0) == 0.5, "sigmoid(0) 应该等于 0.5"
assert abs(my_sigmoid(100) - 1.0) < 0.001, "sigmoid(大数) 应该接近 1"
assert abs(my_sigmoid(-100) - 0.0) < 0.001, "sigmoid(小数) 应该接近 0"
assert predictions.shape == (3, 1), f"输出形状应该是 (3, 1)，得到 {predictions.shape}"
assert all(0 <= p <= 1 for p in predictions.flatten()), "所有预测值应该在 0~1 之间"
print(f"\n✅ 练习 5 通过")
print(f"   sigmoid(0) = {my_sigmoid(0)}")
print(f"   前向传播结果: {predictions.flatten().round(4)}")


print("\n🎉 所有练习完成！你已经掌握了 AI/ML 的核心概念")
print("明天我们进入 LLM 工程概念，学习 Prompt Engineering 和 RAG")
