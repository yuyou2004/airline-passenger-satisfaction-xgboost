import pandas as pd
import numpy as np
import os
import joblib
import json
import matplotlib.pyplot as plt
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.svm import SVC
from sklearn.preprocessing import StandardScaler
from sklearn.impute import SimpleImputer
from sklearn.model_selection import GridSearchCV, train_test_split
from sklearn.metrics import (
    accuracy_score, roc_auc_score, f1_score, recall_score, precision_score,
    classification_report, confusion_matrix
)
import xgboost as xgb
import warnings
warnings.filterwarnings('ignore')

plt.rcParams['font.sans-serif'] = ['SimHei']
plt.rcParams['axes.unicode_minus'] = False

# ===================== 配置 =====================
RAW_DATA_PATH = 'data/train.csv'
MODEL_SAVE_DIR = 'model'
FEATURE_NAMES_FILE = 'feature_names.txt'
LABEL_COLUMN = 'satisfaction'
LABEL_MAPPING = {'neutral or dissatisfied': 0, 'satisfied': 1}

TRAIN_FEATURES_STANDARD = [
    'Age', 'Class', 'Flight Distance', 'Inflight wifi service',
    'Departure/Arrival time convenient', 'Ease of Online booking',
    'Gate location', 'Food and drink', 'Online boarding', 'Seat comfort',
    'Inflight entertainment', 'On-board service', 'Leg room service',
    'Baggage handling', 'Checkin service', 'Inflight service', 'Cleanliness',
    'Departure Delay in Minutes', 'Arrival Delay in Minutes',
    'Gender_Male', 'Customer Type_disloyal Customer',
    'Type of Travel_Personal Travel', 'Arrival Delay in Minutes_na'
]

MODEL_FILES = {
    'logistic_regression': 'logistic_regression_model.pkl',
    'random_forest': 'random_forest_model.pkl',
    'xgboost': 'xgboost_model.pkl',
    'best_xgb': 'best_xgb_model.pkl',
    'svm': 'svm_model.pkl'
}

# ===================== 绘图函数：生成图4-3 迭代曲线 =====================
def plot_grid_search_curve(grid_search):
    """绘制XGBoost网格搜索超参数调优迭代曲线，自动保存高清论文图片"""
    cv_results = grid_search.cv_results_
    val_scores = cv_results['mean_test_score']
    iterations = list(range(1, len(val_scores) + 1))

    plt.figure(figsize=(10, 6))
    plt.plot(iterations, val_scores, 'b-o', linewidth=2.5, markersize=7, label='交叉验证AUC值')
    plt.grid(True, linestyle='--', alpha=0.6)

    # 标注最优参数点
    best_idx = val_scores.argmax()
    best_score = val_scores[best_idx]
    plt.scatter(iterations[best_idx], best_score, color='red', s=120, zorder=5)
    plt.annotate(f'最优值(迭代{iterations[best_idx]}次,AUC={best_score:.4f})',
                 xy=(iterations[best_idx], best_score),
                 xytext=(iterations[best_idx] + 0.5, best_score + 0.0003),
                 fontsize=12, color='red', weight='bold')

    plt.xlabel('网格搜索迭代次数', fontsize=12)
    plt.ylabel('AUC值', fontsize=12)
    plt.title('图4-3 XGBoost网格搜索超参数调优迭代曲线', fontsize=14, weight='bold')
    plt.legend(fontsize=11)
    plt.ylim(0.990, 0.996)
    plt.tight_layout()

    # 保存300DPI高清图片（直接插入论文）
    plt.savefig('图4-3_XGBoost网格搜索迭代曲线.png', dpi=300, bbox_inches='tight')
    plt.close()
    print("✅ 论文图表已保存：图4-3_XGBoost网格搜索迭代曲线.png")

# ===================== 核心修复：数据清洗与预处理 =====================
def load_and_preprocess_data():
    os.makedirs('data', exist_ok=True)
    os.makedirs(MODEL_SAVE_DIR, exist_ok=True)
    
    df = pd.read_csv(RAW_DATA_PATH)
    df = df.drop(columns=['Unnamed: 0', 'id'], errors='ignore')
    print(f"✅ 原始数据加载：{df.shape}")

    print("🔧 正在清洗原始数据缺失值...")
    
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

    df[LABEL_COLUMN] = df[LABEL_COLUMN].map(LABEL_MAPPING)
    df = df.dropna(subset=[LABEL_COLUMN])
    y = df[LABEL_COLUMN].astype(int).values

    print("🔧 正在进行特征工程...")
    X_list = []
    for idx, row in df.iterrows():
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
        arrival_delay_na = 1 if arr_delay == 0 else 0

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

    print(f"🔍 特征工程后检查：NaN数量 = {np.isnan(X).sum()}")
    imputer = SimpleImputer(strategy='median')
    X = imputer.fit_transform(X)
    joblib.dump(imputer, os.path.join(MODEL_SAVE_DIR, 'simple_imputer.pkl'))
    print(f"✅ Imputer处理后：NaN数量 = {np.isnan(X).sum()}")

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )

    svm_scaler = StandardScaler()
    X_train_svm = svm_scaler.fit_transform(X_train)
    X_test_svm = svm_scaler.transform(X_test)
    joblib.dump(svm_scaler, os.path.join(MODEL_SAVE_DIR, 'svm_scaler.pkl'))

    with open(FEATURE_NAMES_FILE, 'w', encoding='utf-8') as f:
        f.write('\n'.join(TRAIN_FEATURES_STANDARD))

    print(f"✅ 数据准备完成！")
    return X_train, X_test, X_train_svm, X_test_svm, y_train, y_test

# ===================== 模型部分 =====================
def build_models(y_train):
    scale_pos_weight = sum(y_train==0) / sum(y_train==1) if sum(y_train==1) else 1.0
    return {
        '逻辑回归': LogisticRegression(random_state=42, max_iter=2000, class_weight='balanced', C=0.1),
        '随机森林': RandomForestClassifier(random_state=42, n_estimators=200, max_depth=8, class_weight='balanced'),
        # 🔥 修复：XGBClassifier 正确写法
        'XGBoost(基础)': xgb.XGBClassifier(objective='binary:logistic', random_state=42, eval_metric='logloss', n_estimators=250),
        'SVM': SVC(kernel='rbf', class_weight='balanced', probability=True, random_state=42)
    }

# XGBoost网格搜索调优（集成绘图功能）
def tune_xgboost(X_train, y_train):
    print("\n🔧 XGBoost调优中...")
    xgb_base = xgb.XGBClassifier(objective='binary:logistic', random_state=42, eval_metric='logloss')
    param_grid = {'learning_rate': [0.05, 0.08], 'max_depth': [4, 5], 'n_estimators': [200, 250]}
    grid = GridSearchCV(xgb_base, param_grid, cv=5, scoring='roc_auc', n_jobs=-1, verbose=1)
    grid.fit(X_train, y_train)
    
    # 自动生成迭代曲线
    plot_grid_search_curve(grid)
    
    print(f"✅ 最优AUC: {grid.best_score_:.4f}")
    return grid.best_estimator_

# 完整评估指标计算函数
def calculate_metrics(y_true, y_pred, y_proba):
    metrics = {
        'accuracy': round(accuracy_score(y_true, y_pred), 3),
        'precision': round(precision_score(y_true, y_pred), 3),
        'recall': round(recall_score(y_true, y_pred), 3),
        'f1': round(f1_score(y_true, y_pred), 3),
        'auc': round(roc_auc_score(y_true, y_proba), 3)
    }
    return metrics

def train_and_evaluate(models, X_train, X_test, X_train_svm, X_test_svm, y_train, y_test):
    trained_models = {}
    all_metrics = {}
    
    print("\n" + "="*60)
    print("📊 模型训练与评估结果汇总")
    print("="*60)
    print(f"{'模型名称':<15} {'准确率':<8} {'精确率':<8} {'召回率':<8} {'F1值':<8} {'AUC':<8}")
    print("-"*60)
    
    for name, model in models.items():
        print(f"\n🚀 训练: {name}")
        if name == 'SVM':
            model.fit(X_train_svm, y_train)
            y_pred = model.predict(X_test_svm)
            y_proba = model.predict_proba(X_test_svm)[:, 1]
        else:
            model.fit(X_train, y_train)
            y_pred = model.predict(X_test)
            y_proba = model.predict_proba(X_test)[:, 1]
        
        metrics = calculate_metrics(y_test, y_pred, y_proba)
        all_metrics[name] = metrics
        trained_models[name] = model
        
        print(f"{name:<15} {metrics['accuracy']:<8} {metrics['precision']:<8} {metrics['recall']:<8} {metrics['f1']:<8} {metrics['auc']:<8}")
    
    print("\n" + "="*60)
    print("📝 论文用结果汇总（可直接复制）：")
    print("="*60)
    for name, metrics in all_metrics.items():
        print(f"{name}: 准确率={metrics['accuracy']}, 精确率={metrics['precision']}, 召回率={metrics['recall']}, F1值={metrics['f1']}, AUC={metrics['auc']}")
    
    return trained_models, all_metrics

def save_all_models(trained_models, best_xgb_model):
    key_mapping = {
        '逻辑回归': 'logistic_regression',
        '随机森林': 'random_forest',
        'XGBoost(基础)': 'xgboost',
        'SVM': 'svm'
    }
    for cn, en in key_mapping.items():
        if cn in trained_models:
            joblib.dump(trained_models[cn], os.path.join(MODEL_SAVE_DIR, MODEL_FILES[en]))
            print(f"💾 已保存: {MODEL_FILES[en]}")
    joblib.dump(best_xgb_model, os.path.join(MODEL_SAVE_DIR, MODEL_FILES['best_xgb']))
    print(f"💾 已保存主模型: {MODEL_FILES['best_xgb']}")

# ===================== 主函数 =====================
if __name__ == '__main__':
    try:
        X_train, X_test, X_train_svm, X_test_svm, y_train, y_test = load_and_preprocess_data()
        models = build_models(y_train)
        trained_models, all_metrics = train_and_evaluate(models, X_train, X_test, X_train_svm, X_test_svm, y_train, y_test)
        best_xgb = tune_xgboost(X_train, y_train)
        
        print("\n🔍 评估优化后的XGBoost模型：")
        y_best_pred = best_xgb.predict(X_test)
        y_best_proba = best_xgb.predict_proba(X_test)[:, 1]
        best_metrics = calculate_metrics(y_test, y_best_pred, y_best_proba)
        print(f"XGBoost(优化版): 准确率={best_metrics['accuracy']}, 精确率={best_metrics['precision']}, 召回率={best_metrics['recall']}, F1值={best_metrics['f1']}, AUC={best_metrics['auc']}")
        
        save_all_models(trained_models, best_xgb)
        print("\n🎉 全部完成！自动生成论文图表+模型文件")
    except Exception as e:
        print(f"\n❌ 错误: {e}")
        import traceback
        traceback.print_exc()