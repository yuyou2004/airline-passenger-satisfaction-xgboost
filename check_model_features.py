import joblib
import os

# 加载你用来预测的模型文件
model_path = os.path.join('model', 'best_xgb_model.pkl')
model = joblib.load(model_path)

# 打印模型训练时的特征名和数量
print("✅ 模型训练时使用的特征列表（顺序、名称完全不能错）：")
try:
    # XGBoost模型的特征名
    feature_names = model.get_booster().feature_names
    print(f"特征总数：{len(feature_names)}")
    for i, name in enumerate(feature_names):
        print(f"{i}. {name}")
except Exception as e:
    print(f"获取特征名失败：{e}")
    # 如果是sklearn模型，看这个
    try:
        print("尝试获取sklearn模型的特征重要性：")
        print(model.feature_importances_)
    except:
        pass