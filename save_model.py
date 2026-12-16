# 新建 save_model.py，运行后生成模型文件
import pickle
import xgboost as xgb
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder

# 加载数据（用你的训练数据路径）
df = pd.read_csv('./data/train.csv', encoding='utf-8')
# 简单预处理（和你训练时的逻辑一致）
label_encoders = {}
for col in ['Gender', 'Customer Type', 'Type of Travel', 'Class']:
    le = LabelEncoder()
    df[col] = le.fit_transform(df[col])
    label_encoders[col] = le  # 保存编码器（预测时要用）

# 特征和标签分离
X = df.drop('satisfaction', axis=1)
y = df['satisfaction']
X_train, _, y_train, _ = train_test_split(X, y, test_size=0.2, random_state=42)

# 训练XGBoost模型（用你调优后的参数）
model = xgb.XGBClassifier(
    learning_rate=0.1,
    max_depth=5,
    n_estimators=200,
    reg_alpha=0.0,
    reg_lambda=1.0,
    random_state=42
)
model.fit(X_train, y_train)

# 保存模型和编码器
os.makedirs('model', exist_ok=True)
with open('./model/xgb_best_model.pkl', 'wb') as f:
    pickle.dump(model, f)
with open('./model/label_encoders.pkl', 'wb') as f:
    pickle.dump(label_encoders, f)

print("✅ 模型和编码器保存完成！路径：model/xgb_best_model.pkl")