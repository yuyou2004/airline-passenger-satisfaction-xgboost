import pandas as pd
import joblib
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.pipeline import Pipeline

# ====================== 请修改这里的数据集路径 ======================
# 改成你的数据集文件的实际路径
CSV_FILE_PATH = "D:/Documents/Desktop/新建文件夹/基于XGBoost的航空乘客满意度预测系统设计与实现/data/train.csv"  # 比如 "data/train.csv" 或者 "processed_data.csv"
# ====================================================================

# 1. 读取数据集
print("📂 正在读取数据集...")
try:
    # 编码容错，自动适配utf-8和gbk
    try:
        df = pd.read_csv(CSV_FILE_PATH, encoding='utf-8')
    except UnicodeDecodeError:
        df = pd.read_csv(CSV_FILE_PATH, encoding='gbk')
    print(f"✅ 数据集读取成功，列名：{df.columns.tolist()}")
except Exception as e:
    print(f"❌ 数据集读取失败：{str(e)}")
    exit()

# 2. 拆分特征和标签（自动识别标签列）
if 'satisfaction' in df.columns:
    target_col = 'satisfaction'
else:
    target_col = df.columns[-1]
    print(f"⚠️ 自动使用最后一列作为标签列：{target_col}")

X = df.drop(target_col, axis=1)
y = df[target_col]

# 3. 自动区分类别特征和数值特征
categorical_cols = X.select_dtypes(include=['object', 'category']).columns.tolist()
numerical_cols = X.select_dtypes(include=['int64', 'float64']).columns.tolist()

print(f"📊 自动识别到：类别特征 {categorical_cols}，数值特征 {numerical_cols}")

# 4. 构建预处理管道（和绝大多数航空满意度项目的标准逻辑一致）
preprocessor = ColumnTransformer(
    transformers=[
        ('num', StandardScaler(), numerical_cols),  # 数值特征标准化
        ('cat', OneHotEncoder(handle_unknown='ignore'), categorical_cols)  # 类别特征独热编码
    ]
)

# 5. 拟合预处理管道
print("⚙️ 正在拟合预处理管道...")
preprocessor.fit(X)

# 6. 保存preprocessor.pkl文件到model文件夹
import os
save_dir = 'model'
if not os.path.exists(save_dir):
    os.makedirs(save_dir)

save_path = os.path.join(save_dir, 'preprocessor.pkl')
joblib.dump(preprocessor, save_path)
print(f"✅ 成功生成 preprocessor.pkl，保存路径：{save_path}")
print("🎉 现在重启你的Flask项目，预测功能就不会报缺失文件的错误了！")