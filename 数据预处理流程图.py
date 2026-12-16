# 导入依赖库
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.feature_selection import VarianceThreshold

# 设置中文字体（避免乱码）
plt.rcParams['font.sans-serif'] = ['SimHei']
plt.rcParams['axes.unicode_minus'] = False

# ===================== 1. 加载数据集（替换为你的绝对路径） =====================
train_path = 'D:\\Documents\\Desktop\\新建文件夹\\基于XGBoost的航空乘客满意度预测系统设计与实现\\data\\train.csv'
test_path = 'D:\\Documents\\Desktop\\新建文件夹\\基于XGBoost的航空乘客满意度预测系统设计与实现\\data\\test.csv'

df_train = pd.read_csv(train_path)
df_test = pd.read_csv(test_path)

# 查看基本信息（确认数据加载成功）
print(f"训练集样本数：{len(df_train)}，特征数：{df_train.shape[1]}")
print(f"测试集样本数：{len(df_test)}，特征数：{df_test.shape[1]}")

# ===================== 2. 缺失值处理（核心：用训练集的统计量） =====================
# 2.1 可视化训练集缺失值分布（生成图3-2 缺失值分布柱状图）
def plot_missing_values(data, save_name):
    missing_percent = (data.isnull().sum() / len(data)) * 100
    missing_percent = missing_percent[missing_percent > 0].sort_values(ascending=False)
    
    plt.figure(figsize=(10, 6))
    ax = sns.barplot(x=missing_percent.values, y=missing_percent.index, palette='Reds_r')
    plt.title('训练集各特征缺失值占比分布', fontsize=14)
    plt.xlabel('缺失值占比 (%)', fontsize=12)
    plt.ylabel('特征名称', fontsize=12)
    for i, v in enumerate(missing_percent.values):
        ax.text(v + 0.1, i, f'{v:.2f}%', va='center', fontsize=10)
    plt.tight_layout()
    plt.savefig(save_name, dpi=300, bbox_inches='tight')
    plt.show()

# 绘制训练集缺失值分布图
plot_missing_values(df_train, 'train_missing_values.png')

# 2.2 处理缺失值（关键：用训练集的中位数/众数填充）
train_median = df_train['Arrival Delay in Minutes'].median()
df_train['Arrival Delay in Minutes'] = df_train['Arrival Delay in Minutes'].fillna(train_median)
df_test['Arrival Delay in Minutes'] = df_test['Arrival Delay in Minutes'].fillna(train_median)

# ===================== 3. 满意度标签编码（核心修复：字符串转数值） =====================
# Kaggle数据集的满意度取值：'satisfied' / 'neutral or dissatisfied'
def encode_satisfaction(data):
    # 替换为数值：satisfied→1，neutral or dissatisfied→0
    data['satisfaction'] = data['satisfaction'].map({
        'satisfied': 1,
        'neutral or dissatisfied': 0
    })
    return data

# 对训练集/测试集编码
df_train = encode_satisfaction(df_train)
df_test = encode_satisfaction(df_test)

# ===================== 4. 异常值处理（仅处理训练集） =====================
def remove_outliers(data, feature):
    Q1 = data[feature].quantile(0.25)
    Q3 = data[feature].quantile(0.75)
    IQR = Q3 - Q1
    lower_bound = Q1 - 1.5 * IQR
    upper_bound = Q3 + 1.5 * IQR
    return data[(data[feature] >= lower_bound) & (data[feature] <= upper_bound)]

# 仅清洗训练集的异常值
df_train_clean = remove_outliers(df_train, 'Flight Distance')
print(f"训练集清洗异常值后样本数：{len(df_train_clean)}")

# ===================== 5. 分类特征OneHot编码（修复特征名空格问题） =====================
cat_features = ['Class', 'Type of Travel', 'Customer Type']

# 初始化编码器（基于训练集拟合，自动替换空格为下划线）
encoder = OneHotEncoder(sparse_output=False, drop='first', handle_unknown='ignore')
encoder.fit(df_train_clean[cat_features])

# 对训练集/测试集分别编码
train_encoded = encoder.transform(df_train_clean[cat_features])
test_encoded = encoder.transform(df_test[cat_features])

# 转换为DataFrame并合并（特征名已自动替换空格为下划线）
encoded_cols = encoder.get_feature_names_out(cat_features)
df_train_encoded = pd.DataFrame(train_encoded, columns=encoded_cols, index=df_train_clean.index)
df_test_encoded = pd.DataFrame(test_encoded, columns=encoded_cols, index=df_test.index)

# 合并编码特征，删除原分类列
df_train_processed = pd.concat([df_train_clean.drop(cat_features, axis=1), df_train_encoded], axis=1)
df_test_processed = pd.concat([df_test.drop(cat_features, axis=1), df_test_encoded], axis=1)

# ===================== 6. 数值特征标准化 =====================
num_features = ['Age', 'Flight Distance', 'Inflight wifi service', 'Online boarding']

# 初始化标准化器（基于训练集拟合）
scaler = StandardScaler()
scaler.fit(df_train_processed[num_features])

# 对训练集/测试集分别标准化
df_train_processed[num_features] = scaler.transform(df_train_processed[num_features])
df_test_processed[num_features] = scaler.transform(df_test_processed[num_features])

# ===================== 7. 特征相关性可视化（修复特征名+数值标签） =====================
def plot_correlation_heatmap(data, save_name):
    # 修复特征名：OneHotEncoder自动把空格换成下划线，所以用Class_Eco_Plus而非Class_Eco Plus
    core_features = [
        'Age', 'Flight Distance', 'Online boarding', 'Inflight wifi service',
        'Class_Eco Plus'.replace(' ', '_'),  # 自动替换空格为下划线
        'Type of Travel_Personal Travel'.replace(' ', '_'),
        'satisfaction'
    ]
    # 过滤掉数据中不存在的特征（避免KeyError）
    core_features = [f for f in core_features if f in data.columns]
    print("用于计算相关性的核心特征：", core_features)
    
    # 计算相关性（此时satisfaction已为数值）
    corr = data[core_features].corr()
    
    # 绘制热力图
    plt.figure(figsize=(12, 8))
    sns.heatmap(corr, annot=True, cmap='RdYlBu_r', vmin=-1, vmax=1, fmt='.2f')
    plt.title('训练集核心特征相关性热力图', fontsize=14)
    plt.tight_layout()
    plt.savefig(save_name, dpi=300, bbox_inches='tight')
    plt.show()

# 绘制训练集相关性热力图（图3-3，此时无字符串错误）
plot_correlation_heatmap(df_train_processed, 'train_correlation_heatmap.png')

# ===================== 8. 方差筛选 + 方差分布折线图 =====================
# 筛选数值特征
df_train_numeric = df_train_processed.select_dtypes(include=['float64', 'int64'])

# 绘制训练集方差分布折线图（图3-4）
feature_var = df_train_numeric.var().sort_values(ascending=False)
plt.figure(figsize=(12, 6))
plt.plot(range(len(feature_var)), feature_var.values, marker='o', color='#457b9d')
plt.axhline(y=0.01, color='#e63946', linestyle='--', label='方差阈值（0.01）')
plt.title('训练集特征方差分布', fontsize=14)
plt.xlabel('特征序号（按方差降序）', fontsize=12)
plt.ylabel('方差值', fontsize=12)
plt.legend()
plt.tight_layout()
plt.savefig('train_feature_variance.png', dpi=300, bbox_inches='tight')
plt.show()

# 基于训练集拟合方差筛选器
selector = VarianceThreshold(threshold=0.01)
selector.fit(df_train_numeric)

# 对训练集/测试集分别筛选
df_test_numeric = df_test_processed[df_train_numeric.columns]  # 对齐列
df_train_selected = selector.transform(df_train_numeric)
df_test_selected = selector.transform(df_test_numeric)

# 输出筛选结果
selected_features = df_train_numeric.columns[selector.get_support()]
print(f"方差筛选后保留特征数：{len(selected_features)}")
print("保留的核心特征：", selected_features.tolist())

# ===================== 9. 保存预处理后的数据集 =====================
# 转换为DataFrame
df_train_final = pd.DataFrame(df_train_selected, columns=selected_features)
df_test_final = pd.DataFrame(df_test_selected, columns=selected_features)

# 补回满意度标签（已编码为0/1）
df_train_final['satisfaction'] = df_train_processed['satisfaction'].values
df_test_final['satisfaction'] = df_test_processed['satisfaction'].values

# 保存为CSV
df_train_final.to_csv('train_processed.csv', index=False)
df_test_final.to_csv('test_processed.csv', index=False)
print("预处理完成！已保存 train_processed.csv 和 test_processed.csv")