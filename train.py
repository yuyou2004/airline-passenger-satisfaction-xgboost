#生成四个算法的柱状图


# 1. 导入所有依赖库

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from xgboost import XGBClassifier
from sklearn.svm import SVC
from sklearn.metrics import accuracy_score, roc_auc_score, f1_score

# --------------------------
# 2. 加载&预处理你的数据（这里用示例，你替换成自己的航空满意度数据即可）
# --------------------------
# 示例：模拟二分类数据集，你替换成：df = pd.read_csv("你的航空乘客满意度数据.csv")
from sklearn.datasets import make_classification
X, y = make_classification(n_samples=10000, n_features=20, n_informative=8, n_classes=2, random_state=42)

# 划分训练集测试集
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.3, random_state=42)

# 【SVM必须步骤】特征标准化
scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)

# --------------------------
# 3. 定义4个算法模型（解决SVM的核心参数问题）
# --------------------------
models = {
    "逻辑回归": LogisticRegression(random_state=42, max_iter=1000),
    "SVM": SVC(kernel='rbf', probability=True, random_state=42),  # 开启概率输出，才能算AUC
    "随机森林": RandomForestClassifier(random_state=42),
    "XGBoost": XGBClassifier(random_state=42, use_label_encoder=False, eval_metric='logloss')
}

# --------------------------
# 4. 训练模型，计算3个核心指标
# --------------------------
# 存储指标结果
accuracy_list = []
auc_list = []
f1_list = []
model_names = list(models.keys())

for name, model in models.items():
    # SVM用标准化后的数据，其他模型用原数据也可，这里统一用标准化数据不影响效果
    if name == "SVM":
        model.fit(X_train_scaled, y_train)
        y_pred = model.predict(X_test_scaled)
        y_pred_proba = model.predict_proba(X_test_scaled)[:, 1]
    else:
        model.fit(X_train, y_train)
        y_pred = model.predict(X_test)
        y_pred_proba = model.predict_proba(X_test)[:, 1]
    
    # 计算指标
    acc = accuracy_score(y_test, y_pred)
    auc = roc_auc_score(y_test, y_pred_proba)
    f1 = f1_score(y_test, y_pred)
    
    # 存入列表
    accuracy_list.append(acc)
    auc_list.append(auc)
    f1_list.append(f1)
    print(f"{name} 训练完成 | 准确率:{acc:.4f} AUC:{auc:.4f} F1:{f1:.4f}")

# --------------------------
# 5. 绘制分组柱状图（完美匹配你的原图风格，4个模型完整展示）
# --------------------------
# 全局设置，解决中文显示问题
plt.rcParams['font.sans-serif'] = ['SimHei', 'Microsoft YaHei']  # 中文显示
plt.rcParams['axes.unicode_minus'] = False  # 负号显示

# 画布设置，匹配原图的宽高比例
plt.figure(figsize=(16, 6), dpi=150)

# 柱子设置：4个模型，每个模型3个柱子
bar_width = 0.25  # 单个柱子的宽度
x = np.arange(len(model_names))  # 模型的x轴坐标

# 绘制3组柱子，颜色和原图完全一致
plt.bar(x - bar_width, accuracy_list, width=bar_width, color='#556fff', label='准确率 (Accuracy)')
plt.bar(x, auc_list, width=bar_width, color='#49af64', label='AUC')
plt.bar(x + bar_width, f1_list, width=bar_width, color='#ff9238', label='F1-Score')

# 图表美化，匹配原图风格
plt.title('四大算法模型性能对比', fontsize=14, fontweight='bold', loc='left', pad=20)
plt.xlabel('算法模型', fontsize=10)
plt.ylabel('分数值', fontsize=10)
plt.xticks(x, model_names, fontsize=9)  # x轴标签为模型名
plt.ylim(0, 1.0)  # y轴范围和原图一致0-1
plt.legend(loc='upper center', bbox_to_anchor=(0.5, 1.05), ncol=3, frameon=False, fontsize=9)
plt.grid(axis='y', linestyle='-', alpha=0.3)  # 浅色网格线，匹配原图
plt.gca().spines[['top', 'right']].set_visible(False)  # 隐藏上、右边框

# 显示图表
plt.tight_layout()
plt.show()

import pickle

# 保存模型
model_list = [("lr_model.pkl", models["逻辑回归"]),
              ("svm_model.pkl", models["SVM"]),
              ("rf_model.pkl", models["随机森林"]),
              ("xgb_model.pkl", models["XGBoost"])]

for filename, model in model_list:
    with open(filename, 'wb') as f:
        pickle.dump(model, f)
    print(f"模型 {filename} 保存成功！")

# 【重要】如果你的SVM用了标准化，记得也要保存标准化器scaler！
with open('scaler.pkl', 'wb') as f:
    pickle.dump(scaler, f)
print("标准化器 scaler.pkl 保存成功！")