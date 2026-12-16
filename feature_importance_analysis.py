import pickle
import pandas as pd
import matplotlib.pyplot as plt
import xgboost as xgb
import numpy as np

# ---------------------- 1. 基础配置（纯中文+防字体警告） ----------------------
plt.rcParams['font.sans-serif'] = ['SimHei']  # 中文显示
plt.rcParams['axes.unicode_minus'] = False    # 负号显示
plt.rcParams['figure.figsize'] = (16, 10)    # 放大图表
plt.rcParams['font.size'] = 12               # 全局字体
plt.rcParams['axes.titlesize'] = 16          # 标题字体
plt.rcParams['axes.labelsize'] = 14          # 轴标签字体

# ---------------------- 2. 手动定义【纯中文】特征名（按训练顺序） ----------------------
# 索引和训练时完全对应，全中文展示
feature_names_manual = [
    '年龄',                      # 索引0
    '舱位等级',                  # 索引1
    '飞行距离',                  # 索引2
    '机上WiFi服务',              # 索引3
    '起降时间便利性',            # 索引4
    '在线预订便捷度',            # 索引5
    '登机口位置',                # 索引6
    '餐饮服务',                  # 索引7
    '在线登机服务',              # 索引8 （权重最高）
    '座位舒适度',                # 索引9
    '机上娱乐',                  # 索引10
    '机上乘务服务',              # 索引11（区分Inflight service）
    '腿部空间',                  # 索引12
    '行李处理',                  # 索引13
    '登机手续办理',              # 索引14
    '机上整体服务',              # 索引15（区分On-board service）
    '清洁度',                    # 索引16
    '起飞延误时长（分钟）',      # 索引17
    '到达延误时长（分钟）',      # 索引18
    '性别_男',                   # 索引19
    '客户类型_非忠诚客户',        # 索引20
    '出行类型_个人出行',          # 索引21
    '到达延误时长_缺失值标记'     # 索引22
]

# ---------------------- 3. 加载pkl模型 ----------------------
model_path = './model/best_xgb_model.pkl'
with open(model_path, 'rb') as f:
    model = pickle.load(f)

# ---------------------- 4. 提取权重+中文特征名映射 ----------------------
# 提取特征权重（按索引顺序）
feature_importance = model.feature_importances_

# 构建中文权重表
feat_imp_df = pd.DataFrame({
    '特征索引': range(len(feature_importance)),
    '特征名称': [feature_names_manual[i] for i in range(len(feature_importance))],
    '权重分数': feature_importance
}).sort_values(by='权重分数', ascending=False)  # 按权重降序

# 打印【纯中文】权重表（终端显示）
print("="*80)
print("📊 各特征权重分数（降序 | 全中文）")
print("="*80)
print(feat_imp_df)

# ---------------------- 5. 绘制【中文】特征重要性柱状图 ----------------------
plt.subplot(2, 1, 1)
# 只取前10个高权重特征，避免文字拥挤
top10_feat = feat_imp_df.head(10)
# 绘图：y轴=中文特征名，x轴=权重分数
plt.barh(top10_feat['特征名称'][::-1], top10_feat['权重分数'][::-1], color='#1f77b4')
plt.xlabel('权重分数（平均增益）')
plt.ylabel('特征名称')
plt.title('【前10核心特征权重分数对比】')  # 移除对勾，避免字体警告
plt.grid(axis='x', linestyle='--', alpha=0.7)

# ---------------------- 6. 绘制【中文】特征组合权重对比图 ----------------------
plt.subplot(2, 1, 2)

# 辅助函数：根据中文特征名取权重
def get_weight(feat_name):
    return feat_imp_df[feat_imp_df['特征名称'] == feat_name]['权重分数'].values[0]

# 核心特征权重（按业务逻辑调整符号）
weight_loyal = -get_weight('客户类型_非忠诚客户')    # 忠诚客户=正向（取反）
weight_business_travel = -get_weight('出行类型_个人出行')  # 商务出行=正向（取反）
weight_wifi_1 = -get_weight('机上WiFi服务')              # WiFi1分=负向（取反）
weight_class_business = -get_weight('舱位等级')          # 商务舱=正向（取反）

# 计算组合净权重
combo1_base = weight_loyal + weight_business_travel + weight_class_business  # 忠诚+商务出行+商务舱
combo2_base = -weight_loyal - weight_business_travel                        # 非忠诚+个人出行
combo1_net = combo1_base + weight_wifi_1  # 加WiFi1分负向
combo2_net = combo2_base + weight_wifi_1

# 绘图数据（中文标签）
x_labels = ['忠诚+商务出行+商务舱', '非忠诚+个人出行']
y_base = [combo1_base, combo2_base]
y_net = [combo1_net, combo2_net]
x = np.arange(len(x_labels))
width = 0.35

# 绘制分组柱状图
plt.bar(x - width/2, y_base, width, label='无WiFi负向（基础权重）', color='#2ca02c')
plt.bar(x + width/2, y_net, width, label='WiFi1分（净权重）', color='#d62728')

# 添加数值标签（适配正负值）
for i, v in enumerate(y_base):
    plt.text(i - width/2, v + (0.001 if v>0 else -0.002), f'{v:.3f}', ha='center')
for i, v in enumerate(y_net):
    plt.text(i + width/2, v + (0.001 if v>0 else -0.002), f'{v:.3f}', ha='center')

# 图表样式（全中文）
plt.xlabel('特征组合')
plt.ylabel('净权重（正向-负向）')
plt.title('【特征组合权重对比（WiFi1分的影响）】')  # 移除对勾
plt.xticks(x, x_labels)
plt.legend()
plt.grid(axis='y', linestyle='--', alpha=0.7)

# 调整子图间距，防重叠
plt.tight_layout()
plt.subplots_adjust(hspace=0.4)

# 保存高清中文图表
plt.savefig('./model/特征权重对比图_中文最终版.png', dpi=300, bbox_inches='tight')
plt.show()

# 打印中文总结
print("\n✅ 修复完成（无字体警告）！")
print("✅ 中文图表已保存至：./model/特征权重对比图_中文最终版.png")
print("✅ 权重最高的特征是：", feat_imp_df.iloc[0]['特征名称'], "（权重：", round(feat_imp_df.iloc[0]['权重分数'], 4), "）")