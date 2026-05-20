"""
Day 4: 完整的 ML 项目流程 —— 从数据到部署

前端类比：
  前端项目流程：需求分析 → 设计 → 开发 → 测试 → 部署
  ML 项目流程：问题定义 → 数据收集 → 预处理 → 建模 → 评估 → 部署

本文件内容：
  1. ML 项目的标准流程
  2. 完整案例：预测泰坦尼克号生存率
  3. 模型选择与对比
  4. 模型保存与加载（≈ 打包部署）

运行方式: python 04_practical_ml_workflow.py
"""

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split, cross_val_score
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, classification_report
import warnings
warnings.filterwarnings('ignore')

# ============================================================
# 1. ML 项目标准流程
# ============================================================

print("=" * 60)
print("1. ML 项目标准流程")
print("=" * 60)

print("""
┌──────────────────────────────────────────────────────────┐
│  Step 1: 问题定义                                        │
│    "我要预测什么？" → 分类？回归？聚类？                    │
│    ≈ 前端的需求分析                                       │
├──────────────────────────────────────────────────────────┤
│  Step 2: 数据收集与探索                                   │
│    看数据长什么样、有多少、质量如何                          │
│    ≈ 前端看 API 文档、调试接口返回值                        │
├──────────────────────────────────────────────────────────┤
│  Step 3: 数据预处理                                       │
│    清洗、填充、编码、缩放                                   │
│    ≈ 前端的数据转换层（adapter/transformer）                │
├──────────────────────────────────────────────────────────┤
│  Step 4: 特征工程                                         │
│    创造有用的新特征                                        │
│    ≈ 前端的 computed/derived state                        │
├──────────────────────────────────────────────────────────┤
│  Step 5: 模型训练与选择                                    │
│    试多个模型，选最好的                                     │
│    ≈ 前端选技术栈（React vs Vue vs Svelte）                │
├──────────────────────────────────────────────────────────┤
│  Step 6: 模型评估                                         │
│    用测试集验证效果                                        │
│    ≈ 前端的 E2E 测试                                      │
├──────────────────────────────────────────────────────────┤
│  Step 7: 部署与监控                                       │
│    上线 + 持续观察                                         │
│    ≈ 前端的 CI/CD + 监控                                  │
└──────────────────────────────────────────────────────────┘
""")


# ============================================================
# 2. 完整案例：泰坦尼克号生存预测
# ============================================================
#
# 经典 ML 入门项目（≈ ML 界的 TodoMVC）
# 目标：根据乘客信息预测是否能生存
# 这是一个二分类问题

print("=" * 60)
print("2. 完整案例：泰坦尼克号生存预测")
print("=" * 60)

# --- Step 2: 数据收集与探索 ---
print("\n--- Step 2: 数据探索 ---")

# 创建模拟的泰坦尼克号数据（简化版）
np.random.seed(42)
n_samples = 800

# 生成特征
pclass = np.random.choice([1, 2, 3], n_samples, p=[0.25, 0.25, 0.5])
sex = np.random.choice(["male", "female"], n_samples, p=[0.6, 0.4])
age = np.random.normal(30, 12, n_samples).clip(1, 80)
sibsp = np.random.choice([0, 1, 2, 3, 4], n_samples, p=[0.6, 0.2, 0.1, 0.05, 0.05])
fare = np.where(pclass == 1, np.random.normal(80, 30, n_samples),
       np.where(pclass == 2, np.random.normal(30, 10, n_samples),
                np.random.normal(15, 8, n_samples))).clip(5, 300)

# 生成标签（生存概率受多个因素影响）
survival_prob = (
    0.3
    + 0.25 * (np.array(sex) == "female").astype(float)
    + 0.15 * (pclass == 1).astype(float)
    - 0.1 * (pclass == 3).astype(float)
    - 0.1 * (age > 50).astype(float)
    + 0.05 * (age < 15).astype(float)
).clip(0.05, 0.95)
survived = (np.random.random(n_samples) < survival_prob).astype(int)

df = pd.DataFrame({
    "Survived": survived,
    "Pclass": pclass,
    "Sex": sex,
    "Age": np.round(age, 1),
    "SibSp": sibsp,
    "Fare": np.round(fare, 2),
})

# 人为制造一些缺失值（真实数据总有缺失）
mask = np.random.random(n_samples) < 0.1
df.loc[mask, "Age"] = np.nan

print(f"数据集大小: {df.shape}")
print(f"\n前 5 条数据:")
print(df.head())
print(f"\n数据概况:")
print(df.describe())
print(f"\n缺失值:")
print(df.isnull().sum())
print(f"\n生存率: {df['Survived'].mean():.1%}")


# --- Step 3: 数据预处理 ---
print("\n--- Step 3: 数据预处理 ---")

# 填充缺失值
df["Age"] = df["Age"].fillna(df["Age"].median())
print(f"Age 缺失值填充完成 (中位数: {df['Age'].median():.1f})")

# 编码分类变量
df["Sex_encoded"] = LabelEncoder().fit_transform(df["Sex"])  # male=1, female=0
print(f"Sex 编码: male=1, female=0")


# --- Step 4: 特征工程 ---
print("\n--- Step 4: 特征工程 ---")

# 创建新特征
df["FamilySize"] = df["SibSp"] + 1                    # 家庭大小
df["IsAlone"] = (df["FamilySize"] == 1).astype(int)    # 是否独自一人
df["FarePerPerson"] = df["Fare"] / df["FamilySize"]    # 人均票价
df["IsChild"] = (df["Age"] < 15).astype(int)           # 是否儿童

print("新增特征: FamilySize, IsAlone, FarePerPerson, IsChild")
print(df[["Name" if "Name" in df.columns else "Sex", "FamilySize", "IsAlone", "FarePerPerson", "IsChild"]].head())


# --- Step 5: 模型训练与选择 ---
print("\n--- Step 5: 模型训练与选择 ---")

# 选择特征
features = ["Pclass", "Sex_encoded", "Age", "SibSp", "Fare",
            "FamilySize", "IsAlone", "FarePerPerson", "IsChild"]
X = df[features].values
y = df["Survived"].values

# 划分数据集
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)

# 标准化
scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)

# 试多个模型（≈ 前端选框架，先 POC 再决定）
models = {
    "逻辑回归": LogisticRegression(random_state=42),
    "决策树": DecisionTreeClassifier(max_depth=5, random_state=42),
    "随机森林": RandomForestClassifier(n_estimators=100, random_state=42),
}

print(f"\n{'模型':<12} {'训练集准确率':<14} {'测试集准确率':<14} {'交叉验证均值'}")
print("-" * 56)

best_model_name = ""
best_score = 0

for name, model in models.items():
    # 训练
    model.fit(X_train_scaled, y_train)

    # 评估
    train_acc = model.score(X_train_scaled, y_train)
    test_acc = model.score(X_test_scaled, y_test)

    # 交叉验证（更可靠的评估方式）
    # ≈ 把数据分成 5 份，轮流做测试集，取平均
    cv_scores = cross_val_score(model, X_train_scaled, y_train, cv=5)
    cv_mean = cv_scores.mean()

    print(f"{name:<12} {train_acc:<14.1%} {test_acc:<14.1%} {cv_mean:.1%}")

    if cv_mean > best_score:
        best_score = cv_mean
        best_model_name = name

print(f"\n🏆 最佳模型: {best_model_name} (交叉验证: {best_score:.1%})")


# --- Step 6: 详细评估最佳模型 ---
print("\n--- Step 6: 详细评估 ---")

best_model = models[best_model_name]
y_pred = best_model.predict(X_test_scaled)

print(f"\n{best_model_name} 的分类报告:")
print(classification_report(y_test, y_pred, target_names=["遇难", "生存"]))

# 特征重要性（如果模型支持）
if hasattr(best_model, "feature_importances_"):
    importances = best_model.feature_importances_
    feature_importance = sorted(zip(features, importances), key=lambda x: x[1], reverse=True)
    print("特征重要性排名:")
    for feat, imp in feature_importance:
        bar = "█" * int(imp * 50)
        print(f"  {feat:<18} {imp:.3f} {bar}")


# ============================================================
# 3. 模型保存与加载 —— ≈ 打包部署
# ============================================================

print("\n" + "=" * 60)
print("3. 模型保存与加载")
print("=" * 60)

import joblib
import os

# 保存模型（≈ npm run build → 生成 dist/）
model_path = "titanic_model.joblib"
scaler_path = "titanic_scaler.joblib"

joblib.dump(best_model, model_path)
joblib.dump(scaler, scaler_path)
print(f"模型已保存: {model_path} ({os.path.getsize(model_path) / 1024:.1f} KB)")
print(f"缩放器已保存: {scaler_path}")

# 加载模型（≈ 部署后加载 bundle）
loaded_model = joblib.load(model_path)
loaded_scaler = joblib.load(scaler_path)

# 用加载的模型预测新乘客
new_passenger = pd.DataFrame([{
    "Pclass": 1,
    "Sex_encoded": 0,  # female
    "Age": 25,
    "SibSp": 1,
    "Fare": 80,
    "FamilySize": 2,
    "IsAlone": 0,
    "FarePerPerson": 40,
    "IsChild": 0,
}])

new_scaled = loaded_scaler.transform(new_passenger[features])
prediction = loaded_model.predict(new_scaled)
probability = loaded_model.predict_proba(new_scaled) if hasattr(loaded_model, "predict_proba") else None

print(f"\n新乘客预测: {'生存 ✅' if prediction[0] == 1 else '遇难 ❌'}")
if probability is not None:
    print(f"生存概率: {probability[0][1]:.1%}")

# 清理临时文件
os.remove(model_path)
os.remove(scaler_path)


# ============================================================
# 4. ML 项目 vs 前端项目对照
# ============================================================

print("\n" + "=" * 60)
print("4. ML vs 前端项目对照")
print("=" * 60)

print("""
┌──────────────┬──────────────────────┬──────────────────────┐
│  环节         │  前端项目             │  ML 项目              │
├──────────────┼──────────────────────┼──────────────────────┤
│  数据来源     │  API / CMS           │  数据库 / CSV / API   │
│  数据处理     │  lodash / dayjs      │  Pandas / NumPy       │
│  核心逻辑     │  React 组件          │  ML 模型              │
│  验证         │  Jest / Cypress      │  交叉验证 / 测试集     │
│  打包         │  Webpack / Vite      │  joblib / pickle      │
│  部署         │  Vercel / AWS        │  FastAPI / Docker     │
│  监控         │  Sentry / GA         │   模型漂移检测          │
│  迭代         │  A/B 测试            │  模型重训练            │
│  版本管理     │  Git                 │  MLflow / DVC         │
└──────────────┴──────────────────────┴──────────────────────┘

作为 AI 全栈工程师，你的优势：
  ✅ 你已经会 API 开发（FastAPI）→ 可以把模型包装成 API
  ✅ 你已经会 Docker → 可以容器化部署模型
  ✅ 你已经会前端 → 可以做模型的可视化界面
  ✅ 你理解用户需求 → 知道什么问题值得用 ML 解决
""")


print("\n✅ Day 4 - Part 4 完成！")
print("下一步: 05_ai_landscape.py —— AI 技术全景图")
