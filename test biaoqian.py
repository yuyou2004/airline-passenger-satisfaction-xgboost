import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder

# 1. 加载数据（替换成你实际的数据集路径）
# 提示：航空乘客满意度数据集通常叫 'train.csv' 或 'airline_passenger_satisfaction.csv'
try:
    # 先尝试用常见的文件名
    data = pd.read_csv('train.csv')
except:
    # 如果找不到，让你手动输入路径
    data_path = input("请输入你的数据集完整路径（比如 D:\\Documents\\data.csv）：")
    data = pd.read_csv(data_path)

print("=== 数据集加载成功，前5行如下 ===")
print(data.head())
print("\n数据集列名：", data.columns.tolist())

# 2. 找到标签列（通常叫 'satisfaction' 或 '满意度'）
label_col = None
for col in data.columns:
    if 'satisfaction' in col.lower() or '满意度' in col:
        label_col = col
        break

if not label_col:
    label_col = input("请输入标签列的列名：")

print(f"\n使用的标签列：{label_col}")
print("标签原始值：", data[label_col].unique())

# 3. 如果标签是文字（比如 'satisfied'/'neutral or dissatisfied'），转成数字
if data[label_col].dtype == 'object':
    le = LabelEncoder()
    data[label_col] = le.fit_transform(data[label_col])
    print("标签编码映射：", dict(zip(le.classes_, le.transform(le.classes_))))

# 4. 划分特征和标签
X = data.drop(label_col, axis=1).select_dtypes(include=['number'])  # 只取数值型特征，简化处理
y = data[label_col]

# 5. 划分训练集和测试集
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

# 6. 执行核心调试
print("\n=== 核心调试结果 ===")
print(f"训练集标签分布：\n{y_train.value_counts()}")

# 找WiFi服务列
wifi_col = None
for col in X.columns:
    if 'wifi' in col.lower() or 'WiFi' in col:
        wifi_col = col
        break

if wifi_col:
    print(f"\n找到WiFi服务列：{wifi_col}")
    temp_df = X_train.copy()
    temp_df['label'] = y_train.values
    corr = temp_df[wifi_col].corr(temp_df['label'])
    print(f"WiFi服务与标签的相关系数：{corr:.4f}")
    
    if corr < 0:
        print("\n⚠️  警告：相关系数为负数！这意味着WiFi评分越高，模型越可能预测为'不满意'（或相反），大概率是标签标反了！")
    else:
        print("\n✅ 相关系数为正数，逻辑基本正常（WiFi评分越高越满意）")
else:
    print("\n未自动找到WiFi服务列，请在数据列名中手动确认。")