import joblib
import xgboost as xgb
model = joblib.load('model/best_xgb_model.pkl')
model.save_model('model/best_xgb_model.json')
print("✅ 模型已转成 best_xgb_model.json")