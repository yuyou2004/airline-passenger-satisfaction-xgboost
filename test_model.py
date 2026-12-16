import pandas as pd

# 加载训练数据
X_train = pd.read_csv('data/X_train.csv')
y_train = pd.read_csv('data/y_train.csv').squeeze()

# 合并特征和标签
train_data = pd.concat([X_train, y_train], axis=1)

# 定义“全1分”的样本（所有服务评分都是1）
service_cols = [
    'Inflight wifi service', 'Departure/Arrival time convenient',
    'Ease of Online booking', 'Gate location', 'Food and drink',
    'Online boarding', 'Seat comfort', 'Inflight entertainment',
    'On-board service', 'Leg room service', 'Baggage handling',
    'Checkin service', 'Inflight service', 'Cleanliness'
]
all_1_mask = (train_data[service_cols] == 1).all(axis=1)

# 统计“全1分”和“非全1分”的样本满意度
print("="*50)
print("📊 训练数据分布统计")
print("="*50)
print(f"全1分样本数：{all_1_mask.sum()}")
print(f"全1分样本中满意的比例：{train_data[all_1_mask]['satisfaction'].mean():.2%}")
print(f"\n非全1分样本数：{(~all_1_mask).sum()}")
print(f"非全1分样本中满意的比例：{train_data[~all_1_mask]['satisfaction'].mean():.2%}")