import pandas as pd
import numpy as np
import xgboost as xgb
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.model_selection import train_test_split

# ---------------------- 1. 完全复现训练时的预处理（关键！必须和训练时一模一样） ----------------------
print("========== 1. 加载数据并复现预处理 ==========")
df = pd.read_csv("data/train.csv", encoding="utf-8")

# ❶ 保存训练时的编码器（预测时必须用同一个！）
le_class = LabelEncoder()
df["Class_encoded"] = le_class.fit_transform(df["Class"])
print(f"舱位等级编码映射（训练时）：{dict(zip(le_class.classes_, le_class.transform(le_class.classes_)))}")

# ❷ 其他类别特征编码
cat_features = ["Gender", "Customer Type", "Type of Travel"]
les = {}  # 保存所有编码器
for feat in cat_features:
    if feat in df.columns:
        les[feat] = LabelEncoder()
        df[f"{feat}_encoded"] = les[feat].fit_transform(df[feat])
        print(f"{feat} 编码映射：{dict(zip(les[feat].classes_, les[feat].transform(les[feat].classes_)))}")

# ❸ 数值特征+特征缩放
num_features = ["Age", "Flight Distance", "Inflight wifi service", 
                "Departure/Arrival time convenient", "Ease of Online booking"]
features = num_features + ["Class_encoded"] + [f"{f}_encoded" for f in cat_features if f in df.columns]
target = "satisfaction"

# 处理缺失值
df[features] = df[features].fillna(df[features].mean())

# 保存训练时的缩放器（预测时必须用同一个！）
scaler = StandardScaler()
df[num_features] = scaler.fit_transform(df[num_features])

# 训练模型
X = df[features]
y = LabelEncoder().fit_transform(df[target])
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

model = xgb.XGBClassifier(n_estimators=100, max_depth=5, random_state=42)
model.fit(X_train, y_train)
print("\n✅ 模型训练完成")

# ---------------------- 2. 测试单条预测：修改舱位等级，看概率变化 ----------------------
print("\n========== 2. 测试单条预测（重点看概率！） ==========")
# 取一条测试样本（用训练集的第0条，确保数据真实）
test_sample_original = X_train.iloc[0:1].copy()

# ❶ 原始舱位的预测
pred_original = model.predict(test_sample_original)[0]
prob_original = model.predict_proba(test_sample_original)[0]
print(f"\n【原始样本】")
print(f"  特征值：\n{test_sample_original.T}")
print(f"  预测分类：{pred_original}（0=不满意/中立，1=满意）")
print(f"  预测概率：不满意={prob_original[0]:.4f}, 满意={prob_original[1]:.4f}")

# ❷ 修改舱位等级（翻转编码值）
test_sample_changed = test_sample_original.copy()
original_class_code = test_sample_changed["Class_encoded"].values[0]
# 翻转编码（0变1，1变0，模拟从Business改到Economy）
test_sample_changed["Class_encoded"] = 1 - original_class_code

# ❸ 修改舱位后的预测
pred_changed = model.predict(test_sample_changed)[0]
prob_changed = model.predict_proba(test_sample_changed)[0]
print(f"\n【修改舱位后】")
print(f"  舱位编码变化：{original_class_code} → {test_sample_changed['Class_encoded'].values[0]}")
print(f"  特征值：\n{test_sample_changed.T}")
print(f"  预测分类：{pred_changed}（0=不满意/中立，1=满意）")
print(f"  预测概率：不满意={prob_changed[0]:.4f}, 满意={prob_changed[1]:.4f}")

# ---------------------- 3. 结论分析 ----------------------
print("\n========== 3. 结论分析 ==========")
if pred_original != pred_changed:
    print("✅ 【正常】修改舱位后，预测分类发生了变化！")
else:
    print("⚠️ 【分类未变，但概率变了】")
    print(f"   满意的概率变化：{prob_original[1]:.4f} → {prob_changed[1]:.4f}")
    if abs(prob_original[1] - prob_changed[1]) > 0.01:
        print("   ✅ 概率有明显变化（>1%），说明模型确实受到了舱位等级的影响！")
        print("   只是因为两个概率都在 0.5 的同一侧，所以分类结果没变。")
    else:
        print("   ❌ 概率几乎没变，检查预测时的特征编码/特征顺序是否和训练时一致！")