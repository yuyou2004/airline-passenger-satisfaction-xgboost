# ===================== 竖向SHAP瀑布图（完美适配A4，文字全水平） =====================
import pandas as pd
import numpy as np
import joblib
import shap
import matplotlib.pyplot as plt
import os
from sklearn.impute import SimpleImputer

# 配置
RAW_DATA_PATH = "data/train.csv"
MODEL_PATH = "model/best_xgb_model.pkl"
SAVE_DIR = "shap_final_result"
os.makedirs(SAVE_DIR, exist_ok=True)

# 中文显示
plt.rcParams['font.sans-serif'] = ['SimHei']
plt.rcParams['axes.unicode_minus'] = False

# ===================== 1. 复制训练时的完整预处理逻辑 =====================
print("正在处理数据...")
df = pd.read_csv(RAW_DATA_PATH)
df = df.drop(columns=['Unnamed: 0', 'id'], errors='ignore')

numeric_cols_raw = [
    'Age', 'Flight Distance', 'Inflight wifi service',
    'Departure/Arrival time convenient', 'Ease of Online booking',
    'Gate location', 'Food and drink', 'Online boarding', 'Seat comfort',
    'Inflight entertainment', 'On-board service', 'Leg room service',
    'Baggage handling', 'Checkin service', 'Inflight service', 'Cleanliness',
    'Departure Delay in Minutes', 'Arrival Delay in Minutes'
]
categorical_cols_raw = ['Gender', 'Customer Type', 'Type of Travel', 'Class']

for col in numeric_cols_raw:
    if col in df.columns:
        df[col] = pd.to_numeric(df[col], errors='coerce')
        df[col] = df[col].fillna(df[col].median())
for col in categorical_cols_raw:
    if col in df.columns:
        df[col] = df[col].astype(str).fillna(df[col].mode()[0])

LABEL_MAPPING = {'neutral or dissatisfied': 0, 'satisfied': 1}
df['satisfaction'] = df['satisfaction'].map(LABEL_MAPPING)
df = df.dropna(subset=['satisfaction'])
df = df.iloc[:500, :]

X_list = []
for _, row in df.iterrows():
    class_str = str(row['Class']).strip()
    if 'business' in class_str.lower():
        class_enc = 0
    elif 'eco plus' in class_str.lower() or 'eco+' in class_str.lower():
        class_enc = 2
    else:
        class_enc = 1
    
    gender_male = 1 if row['Gender'] == 'Male' else 0
    customer_disloyal = 1 if row['Customer Type'] == 'disloyal Customer' else 0
    travel_personal = 1 if row['Type of Travel'] == 'Personal Travel' else 0
    
    dep_delay = np.clip(row['Departure Delay in Minutes'], 0, 300)
    arr_delay = np.clip(row['Arrival Delay in Minutes'], 0, 300)
    dep_delay = np.log1p(dep_delay)
    arr_delay = np.log1p(arr_delay)
    arrival_delay_na = 1 if pd.isna(row['Arrival Delay in Minutes']) else 0

    X_list.append([
        row['Age'], class_enc, row['Flight Distance'],
        row['Inflight wifi service'], row['Departure/Arrival time convenient'],
        row['Ease of Online booking'], row['Gate location'], row['Food and drink'],
        row['Online boarding'], row['Seat comfort'], row['Inflight entertainment'],
        row['On-board service'], row['Leg room service'], row['Baggage handling'],
        row['Checkin service'], row['Inflight service'], row['Cleanliness'],
        dep_delay, arr_delay, gender_male, customer_disloyal, travel_personal, arrival_delay_na
    ])

X = np.array(X_list, dtype=np.float64)
imputer = SimpleImputer(strategy='median')
X = imputer.fit_transform(X)

feature_names = [
    'Age', 'Class', 'Flight Distance', 'Inflight wifi service',
    'Departure/Arrival time convenient', 'Ease of Online booking',
    'Gate location', 'Food and drink', 'Online boarding', 'Seat comfort',
    'Inflight entertainment', 'On-board service', 'Leg room service',
    'Baggage handling', 'Checkin service', 'Inflight service', 'Cleanliness',
    'Departure Delay in Minutes', 'Arrival Delay in Minutes',
    'Gender_Male', 'Customer Type_disloyal Customer',
    'Type of Travel_Personal Travel', 'Arrival Delay in Minutes_na'
]
X_shap = pd.DataFrame(X, columns=feature_names)
print(f"✅ 数据处理完成：{X_shap.shape}")

# ===================== 2. 加载模型，计算SHAP值 =====================
print("加载模型...")
model = joblib.load(MODEL_PATH)

print("计算SHAP值...")
explainer = shap.TreeExplainer(model)
shap_values = explainer.shap_values(X_shap, check_additivity=False)

sv = shap_values[1] if isinstance(shap_values, list) else shap_values
base_val = explainer.expected_value[1] if isinstance(explainer.expected_value, list) else explainer.expected_value

# ===================== 3. 生成【竖向瀑布图】（核心！） =====================
print("生成竖向SHAP瀑布图...")
# ✅ 整个图片是竖版：宽8英寸，高10英寸（高>宽，完美适配A4竖版）
plt.figure(figsize=(8, 10))

# 生成瀑布图：特征从上到下排，文字全水平，条是水平的
shap.waterfall_plot(
    shap.Explanation(
        values=sv[10], 
        base_values=base_val, 
        data=X_shap.iloc[10], 
        feature_names=feature_names
    ),
    show=False,
    max_display=10  # 只显示贡献最大的10个特征，避免太挤
)

plt.title("单样本满意度预测SHAP归因瀑布图", fontsize=14)
plt.tight_layout()
plt.savefig(f"{SAVE_DIR}/shap_waterfall_vertical.png", dpi=300, bbox_inches='tight')
plt.close()

# 同时保留蜂群图
plt.figure(figsize=(12, 8))
shap.summary_plot(sv, X_shap, plot_type="dot", show=False)
plt.title("SHAP全局特征贡献蜂群图", fontsize=14)
plt.tight_layout()
plt.savefig(f"{SAVE_DIR}/shap_beeswarm.png", dpi=300, bbox_inches='tight')
plt.close()

print(f"\n🎉 全部完成！图在：{os.path.abspath(SAVE_DIR)}")
print(f"   1. 蜂群图：{SAVE_DIR}/shap_beeswarm.png")
print(f"   2. 竖向瀑布图（你要的竖版图片！）：{SAVE_DIR}/shap_waterfall_vertical.png")