import pandas as pd
import joblib
import os

# ---------------------- 1. 配置模型路径 ----------------------
model_path = "D:/Documents/Desktop/新建文件夹/基于XGBoost的航空乘客满意度预测系统设计与实现/model/best_xgb_model.pkl"

# ---------------------- 2. 加载模型 ----------------------
model = joblib.load(model_path)
print(f"✅ 模型加载成功！特征数量：{model.n_features_in_}")

# ---------------------- 3. 【核心】按 modeltrain 索引0-22的顺序排列特征名 ----------------------
feature_names = [
    "Age",                                      # 索引0
    "Class",                                    # 索引1
    "Flight Distance",                          # 索引2
    "Inflight wifi service",                    # 索引3
    "Departure/Arrival time convenient",        # 索引4
    "Ease of Online booking",                   # 索引5
    "Gate location",                            # 索引6
    "Food and drink",                           # 索引7
    "Online boarding",                          # 索引8（权重最高）
    "Seat comfort",                             # 索引9
    "Inflight entertainment",                   # 索引10
    "On-board service",                         # 索引11
    "Leg room service",                         # 索引12
    "Baggage handling",                         # 索引13
    "Checkin service",                          # 索引14
    "Inflight service",                         # 索引15
    "Cleanliness",                              # 索引16
    "Departure Delay in Minutes",               # 索引17
    "Arrival Delay in Minutes",                 # 索引18
    "Gender_Male",                              # 索引19
    "Customer Type_disloyal Customer",          # 索引20
    "Type of Travel_Personal Travel",           # 索引21
    "Arrival Delay in Minutes_na"               # 索引22
]

# ---------------------- 4. 生成特征重要性（和 modeltrain 完全一致） ----------------------
feature_importance_df = pd.DataFrame({
    "索引": range(len(feature_names)),
    "特征名称": feature_names,
    "重要性分数": model.feature_importances_
}).sort_values(by="重要性分数", ascending=False).reset_index(drop=True)

# 打印结果
print("\n" + "="*80)
print("全量特征重要性排名（和 modeltrain 完全一致）")
print("="*80)
print(feature_importance_df.to_string(index=False))

# 单独看舱位等级
class_row = feature_importance_df[feature_importance_df['特征名称'] == 'Class']
print(f"\n📌 舱位等级(Class)的信息：")
print(f"   索引：{class_row['索引'].values[0]}")
print(f"   重要性分数：{class_row['重要性分数'].values[0]:.8f}")
print(f"   排名：{feature_importance_df[feature_importance_df['特征名称'] == 'Class'].index[0] + 1}")

# 导出CSV
output_path = "全量特征重要性_修正版.csv"
feature_importance_df.to_csv(output_path, index=False, encoding="utf-8-sig")
print(f"\n✅ 结果已导出至：{os.path.abspath(output_path)}")