"""
Day 4: 数据预处理 —— ML 工程师 80% 的时间花在这里

前端类比：
  你从 API 拿到的数据从来都不是直接能用的，总要做各种转换：
  - null 值处理 → 给默认值
  - 日期格式化 → dayjs(date).format()
  - 数据归一化 → 把不同单位的数据统一
  - 分类编码 → 把 "男/女" 变成 0/1

ML 的数据预处理也是一样的道理，只是用的工具不同。

本文件内容：
  1. Pandas 快速入门（≈ lodash/ramda 的数据处理）
  2. 缺失值处理
  3. 特征缩放（标准化/归一化）
  4. 类别编码
  5. 特征工程基础

运行方式: python 03_data_preprocessing.py
依赖安装: uv add pandas scikit-learn
"""

import pandas as pd
import numpy as np
from sklearn.preprocessing import StandardScaler, MinMaxScaler, LabelEncoder, OneHotEncoder
from sklearn.model_selection import train_test_split

# ============================================================
# 1. Pandas 快速入门 —— 数据处理的瑞士军刀
# ============================================================
#
# Pandas ≈ lodash + Excel 的结合体
# DataFrame ≈ 一个带列名的二维数组（≈ 前端的表格数据）
# Series ≈ 一列数据（≈ 数组）

print("=" * 60)
print("1. Pandas 基础")
print("=" * 60)

# 创建 DataFrame（≈ 从 API 拿到的 JSON 数组）
# JS: const users = [{ name: "Alice", age: 30, ... }, ...]
data = {
    "name": ["Alice", "Bob", "Charlie", "Diana", "Eve", "Frank"],
    "age": [30, 25, None, 28, 32, None],           # 有缺失值
    "salary": [50000, 35000, 60000, 45000, 55000, 40000],
    "city": ["北京", "上海", "北京", "深圳", "上海", "深圳"],
    "experience": [5, 2, 8, 3, 7, 1],
    "is_senior": [True, False, True, False, True, False],
}

df = pd.DataFrame(data)
print("原始数据:")
print(df)
print(f"\n数据形状: {df.shape}  (行, 列)")
print(f"数据类型:\n{df.dtypes}")

# --- 常用操作 ---
print("\n--- 常用操作 ---")

# 选择列（≈ users.map(u => u.name)）
names = df["name"]
print(f"所有名字: {names.tolist()}")

# 条件筛选（≈ users.filter(u => u.salary > 40000)）
high_salary = df[df["salary"] > 40000]
print(f"\n高薪员工:\n{high_salary[['name', 'salary']]}")

# 排序（≈ users.sort((a, b) => b.salary - a.salary)）
sorted_df = df.sort_values("salary", ascending=False)
print(f"\n按薪资排序:\n{sorted_df[['name', 'salary']]}")

# 聚合（≈ lodash.groupBy + 统计）
print(f"\n按城市统计平均薪资:")
print(df.groupby("city")["salary"].mean())

# 描述性统计（一键看数据概况）
print(f"\n数据概况:")
print(df.describe())


# ============================================================
# 2. 缺失值处理 —— ≈ 处理 null/undefined
# ============================================================

print("\n" + "=" * 60)
print("2. 缺失值处理")
print("=" * 60)

# 检查缺失值（≈ 检查哪些字段是 null）
print("缺失值统计:")
print(df.isnull().sum())

# 方法 1: 删除含缺失值的行（≈ users.filter(u => u.age != null)）
df_dropped = df.dropna()
print(f"\n删除缺失行后: {len(df_dropped)} 条 (原来 {len(df)} 条)")

# 方法 2: 填充缺失值（≈ u.age ?? defaultAge）
df_filled = df.copy()

# 用均值填充（最常用）
mean_age = df["age"].mean()
df_filled["age"] = df["age"].fillna(mean_age)
print(f"\n用均值 ({mean_age:.1f}) 填充 age 后:")
print(df_filled[["name", "age"]])

# 方法 3: 用中位数填充（对异常值更鲁棒）
# df["age"].fillna(df["age"].median())

# 方法 4: 用前一个值填充（时间序列常用）
# df["age"].fillna(method="ffill")

print("""
选择指南：
  - 缺失很少 (<5%) → 删除
  - 数值型 → 均值或中位数填充
  - 类别型 → 众数填充或新增 "未知" 类别
  - 时间序列 → 前向/后向填充
""")


# ============================================================
# 3. 特征缩放 —— 让所有特征在同一起跑线
# ============================================================
#
# 问题：age 范围 25~35，salary 范围 35000~60000
# 如果不缩放，salary 会主导模型（因为数值大）
#
# 前端类比：
# - 不缩放 ≈ 一个 div 宽 30px，另一个 50000px，布局全乱了
# - 缩放 ≈ 都用百分比或 rem，统一尺度

print("\n" + "=" * 60)
print("3. 特征缩放")
print("=" * 60)

# 准备数值特征
numeric_features = df_filled[["age", "salary", "experience"]].values
print("原始数据:")
print(f"  age:        {numeric_features[:, 0]}")
print(f"  salary:     {numeric_features[:, 1]}")
print(f"  experience: {numeric_features[:, 2]}")

# --- 标准化 (Standardization): 均值=0, 标准差=1 ---
# 最常用，适合大多数 ML 算法
scaler_std = StandardScaler()
scaled_std = scaler_std.fit_transform(numeric_features)
print("\n标准化后 (均值=0, 标准差=1):")
print(f"  age:        {np.round(scaled_std[:, 0], 2)}")
print(f"  salary:     {np.round(scaled_std[:, 1], 2)}")
print(f"  experience: {np.round(scaled_std[:, 2], 2)}")

# --- 归一化 (Normalization): 缩放到 [0, 1] ---
# 适合需要固定范围的场景
scaler_mm = MinMaxScaler()
scaled_mm = scaler_mm.fit_transform(numeric_features)
print("\n归一化后 (范围 0~1):")
print(f"  age:        {np.round(scaled_mm[:, 0], 2)}")
print(f"  salary:     {np.round(scaled_mm[:, 1], 2)}")
print(f"  experience: {np.round(scaled_mm[:, 2], 2)}")

print("""
选择指南：
  - 标准化 (StandardScaler) → 大多数情况，尤其是神经网络、SVM
  - 归一化 (MinMaxScaler) → 需要固定范围时（如图像像素 0~255 → 0~1）
  
⚠️ 重要：先 fit 训练集，再 transform 测试集！
   不能用测试集的统计量，否则就是"数据泄露"
""")


# ============================================================
# 4. 类别编码 —— 把文字变成数字
# ============================================================
#
# ML 模型只认数字，不认文字
# 前端类比：把 enum 转成数字
#   type City = "北京" | "上海" | "深圳"
#   → { "北京": 0, "上海": 1, "深圳": 2 }

print("\n" + "=" * 60)
print("4. 类别编码")
print("=" * 60)

# --- 方法 1: Label Encoding（标签编码）---
# 直接映射成数字：北京=0, 上海=1, 深圳=2
# ⚠️ 问题：模型可能认为 深圳(2) > 上海(1) > 北京(0)，但城市没有大小关系
le = LabelEncoder()
city_encoded = le.fit_transform(df_filled["city"])
print(f"标签编码: {dict(zip(df_filled['city'], city_encoded))}")
print(f"  {list(df_filled['city'])} → {city_encoded}")

# --- 方法 2: One-Hot Encoding（独热编码）---
# 每个类别变成一个二进制列
# 北京 → [1, 0, 0]
# 上海 → [0, 1, 0]
# 深圳 → [0, 0, 1]
# ≈ 前端的 radio button，同时只有一个被选中

city_onehot = pd.get_dummies(df_filled["city"], prefix="city")
print(f"\n独热编码:")
print(city_onehot)

# 合并回原数据
df_encoded = pd.concat([df_filled, city_onehot], axis=1)
df_encoded = df_encoded.drop("city", axis=1)  # 删除原始列
print(f"\n编码后的完整数据:")
print(df_encoded)

print("""
选择指南：
  - 有序类别（小/中/大, 低/中/高）→ Label Encoding
  - 无序类别（城市, 颜色, 性别）→ One-Hot Encoding
  - 类别太多（>20 个）→ 考虑 Target Encoding 或 Embedding
""")


# ============================================================
# 5. 特征工程 —— 创造新特征
# ============================================================
#
# 前端类比：computed property / useMemo
# 从已有数据派生出新的有用信息

print("\n" + "=" * 60)
print("5. 特征工程")
print("=" * 60)

df_fe = df_filled.copy()

# 派生特征
df_fe["salary_per_year"] = df_fe["salary"] / df_fe["experience"]  # 年均薪资
df_fe["age_group"] = pd.cut(df_fe["age"], bins=[0, 27, 32, 100], labels=["青年", "中年", "资深"])

print("新增特征:")
print(df_fe[["name", "salary", "experience", "salary_per_year", "age_group"]])

print("""
常见特征工程技巧：
  1. 数学组合：A/B, A*B, A-B, log(A)
  2. 时间特征：从日期提取 年/月/日/星期/是否周末
  3. 文本特征：字符串长度、包含特定词、TF-IDF
  4. 分箱：连续值变成区间（年龄 → 青年/中年/老年）
  5. 交叉特征：城市+职业 → "北京_工程师"
""")


# ============================================================
# 6. 完整的数据预处理流水线
# ============================================================

print("\n" + "=" * 60)
print("6. 完整预处理流水线")
print("=" * 60)

from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.compose import ColumnTransformer

print("""
实际项目中，用 sklearn Pipeline 把预处理步骤串起来：

  pipeline = Pipeline([
      ("imputer", SimpleImputer()),      # 1. 填充缺失值
      ("scaler", StandardScaler()),       # 2. 标准化
      ("model", SomeClassifier()),        # 3. 训练模型
  ])
  
  pipeline.fit(X_train, y_train)          # 一键训练
  pipeline.predict(X_test)                # 一键预测

好处：
  - 避免数据泄露（scaler 只 fit 训练集）
  - 代码整洁（≈ middleware pipeline）
  - 方便部署（整个 pipeline 可以序列化保存）
""")

# 实际演示
from sklearn.datasets import load_iris
from sklearn.ensemble import RandomForestClassifier

iris = load_iris()
X_train, X_test, y_train, y_test = train_test_split(
    iris.data, iris.target, test_size=0.2, random_state=42
)

# 创建 Pipeline
pipeline = Pipeline([
    ("scaler", StandardScaler()),
    ("classifier", RandomForestClassifier(n_estimators=100, random_state=42)),
])

# 一键训练 + 预测
pipeline.fit(X_train, y_train)
accuracy = pipeline.score(X_test, y_test)
print(f"Pipeline 模型准确率: {accuracy:.1%}")


print("\n✅ Day 4 - Part 3 完成！")
print("下一步: 04_practical_ml_workflow.py —— 完整的 ML 项目流程")
