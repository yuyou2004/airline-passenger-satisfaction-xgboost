import pandas as pd
import numpy as np
import os
import joblib
import json
import matplotlib.pyplot as plt
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import GridSearchCV, train_test_split
from sklearn.metrics import (
    accuracy_score, roc_auc_score, f1_score, recall_score,
    classification_report
)
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
import xgboost as xgb
# ========== 新增：导入SVM相关库 ==========
from sklearn.svm import SVC
from sklearn.decomposition import PCA  # 可选：SVM高维数据降维用
import warnings
warnings.filterwarnings('ignore')

# 解决中文显示问题
plt.rcParams['font.sans-serif'] = ['SimHei']
plt.rcParams['axes.unicode_minus'] = False

# ===================== 核心配置项 =====================
# 数据文件路径
RAW_DATA_PATH = 'data/train.csv'  # 你的训练数据文件
MODEL_SAVE_DIR = 'model'
FEATURE_NAMES_FILE = 'feature_names.txt'
LABEL_COLUMN = 'satisfaction'  # 标签列名
# 标签映射（全局变量）
LABEL_MAPPING = {'neutral or dissatisfied': 0, 'satisfied': 1}
# 模型文件名配置（供前端调用）- 新增SVM
MODEL_FILES = {
    'logistic_regression': 'logistic_regression_model.pkl',  # 逻辑回归模型
    'random_forest': 'random_forest_model.pkl',              # 随机森林模型
    'xgboost': 'xgboost_model.pkl',                          # XGBoost基础模型
    'best_xgb': 'best_xgb_model.pkl',                         # 最优XGBoost模型（调优后）
    'svm': 'svm_model.pkl'                                   # 新增：SVM模型
}
# 关键：和app.py完全对齐的特征列表（解决特征数量/顺序不匹配）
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

# ===================== 1. 数据加载与预处理（核心修改：修复Class全为0） =====================
def load_and_preprocess_data():
    """
    加载原始数据并完成完整预处理：
    1. 修复类别平衡计算逻辑
    2. 增强延迟特征的权重（截断+对数变换）
    3. 确保特征和app.py完全对齐
    4. 修复OneHot编码特征名匹配问题
    5. 核心修复：解决Class列全为0的问题（兼容Kaggle原始数据格式）
    """
    # 创建目录
    os.makedirs('data', exist_ok=True)
    os.makedirs(MODEL_SAVE_DIR, exist_ok=True)
    
    # 1. 加载原始数据
    if not os.path.exists(RAW_DATA_PATH):
        raise FileNotFoundError(f"原始数据文件不存在：{RAW_DATA_PATH}\n请将原始CSV文件放在 {os.path.dirname(RAW_DATA_PATH)} 目录下")
    
    df = pd.read_csv(RAW_DATA_PATH)
    print(f"✅ 原始数据加载完成，形状：{df.shape}")
    print(f"✅ 原始特征列：{df.columns.tolist()}")
    
    # 2. 基础清洗（删除无用列）
    df = df.drop(columns=['Unnamed: 0', 'id'], errors='ignore')  # 删除无意义的索引列
    
    # 3. 定义列名（完全匹配你的CSV）
    numeric_cols = [
        'Age', 'Flight Distance', 'Inflight wifi service',
        'Departure/Arrival time convenient', 'Ease of Online booking',
        'Gate location', 'Food and drink', 'Online boarding', 'Seat comfort',
        'Inflight entertainment', 'On-board service', 'Leg room service',
        'Baggage handling', 'Checkin service', 'Inflight service', 'Cleanliness',
        'Departure Delay in Minutes', 'Arrival Delay in Minutes'
    ]
    categorical_cols = ['Gender', 'Customer Type', 'Type of Travel', 'Class']
    
    # 检查列是否存在
    missing_cols = []
    for col in numeric_cols + categorical_cols:
        if col not in df.columns:
            missing_cols.append(col)
    if missing_cols:
        raise ValueError(f"数据中缺少以下列：{missing_cols}\n请检查CSV文件列名是否匹配")
    
    # 4. 缺失值处理（增强版）
    # 数值列填充中位数
    for col in numeric_cols:
        df[col] = pd.to_numeric(df[col], errors='coerce')
        df[col] = df[col].fillna(df[col].median())
    
    # 分类列填充众数
    for col in categorical_cols:
        df[col] = df[col].astype(str).fillna(df[col].mode()[0])
    
    # ========== 核心修改1：增强延迟特征的权重 ==========
    # 截断极端延迟值（超过300分钟按300算）
    df['Departure Delay in Minutes'] = df['Departure Delay in Minutes'].clip(0, 300)
    df['Arrival Delay in Minutes'] = df['Arrival Delay in Minutes'].clip(0, 300)
    # 对数变换：放大长延迟的影响（避免模型对长延迟不敏感）
    df['Departure Delay in Minutes'] = np.log1p(df['Departure Delay in Minutes'])
    df['Arrival Delay in Minutes'] = np.log1p(df['Arrival Delay in Minutes'])
    # 添加延迟缺失标记（和app.py对齐）
    df['Arrival Delay in Minutes_na'] = (df['Arrival Delay in Minutes'] == 0).astype(int)
    numeric_cols.append('Arrival Delay in Minutes_na')  # 加入数值列
    
    # ========== 核心修复2：处理Class列（解决全为0的问题，兼容Kaggle数据） ==========
    print("\n🔧 正在处理Class列（兼容Kaggle原始数据格式）...")
    print("原始Class列唯一值：", df['Class'].unique())
    print("原始Class列分布：")
    print(df['Class'].value_counts(dropna=False))

    # 自动构建Class映射表（兼容Eco+ / Eco Plus / 带空格等格式）
    CLASS_MAP = {}
    for val in df['Class'].unique():
        val_str = str(val).strip().lower()  # 去除空格并转小写，避免匹配失败
        if 'business' in val_str:
            CLASS_MAP[val] = 0
        elif 'eco+' in val_str or 'eco plus' in val_str:
            CLASS_MAP[val] = 2
        elif 'eco' in val_str:
            CLASS_MAP[val] = 1
        else:
            CLASS_MAP[val] = 1  # 未知值默认映射为Eco

    # 执行映射
    df['Class'] = df['Class'].map(CLASS_MAP)
    print("\n映射后Class列分布：")
    print(df['Class'].value_counts(dropna=False))

    # 填充映射后的缺失值（用众数填充，避免直接fillna(0)导致全为0）
    if not df['Class'].isna().all():
        class_mode = df['Class'].mode()[0]
        df['Class'] = df['Class'].fillna(class_mode)
    else:
        df['Class'] = 1  # 极端情况，默认设为Eco
    print(f"\n填充缺失值后Class列分布（用{class_mode}填充）：")
    print(df['Class'].value_counts())

    # 将Class加入数值列，从分类列中移除（避免被OneHot编码删除）
    numeric_cols.append('Class')
    categorical_cols.remove('Class')  # Class已手动编码为数值，不再参与OneHot
    
    # 5. 标签编码（确认映射正确）
    if LABEL_COLUMN not in df.columns:
        raise ValueError(f"数据中缺少标签列：{LABEL_COLUMN}")
    
    # 兼容不同的标签值格式
    label_unique = df[LABEL_COLUMN].unique()
    print(f"\n✅ 标签列唯一值：{label_unique}")
    
    # 自动适配标签映射
    if 'satisfied' in label_unique or 'dissatisfied' in label_unique:
        global LABEL_MAPPING
        LABEL_MAPPING = {
            'neutral or dissatisfied': 0,
            'dissatisfied': 0,
            'satisfied': 1
        }
    else:
        # 如果是中文标签
        LABEL_MAPPING = {
            '不满意': 0,
            '中性或不满意': 0,
            '满意': 1
        }
    
    df[LABEL_COLUMN] = df[LABEL_COLUMN].map(LABEL_MAPPING)
    df = df.dropna(subset=[LABEL_COLUMN])  # 删除无法映射的标签行
    y = df[LABEL_COLUMN].astype(int)
    
    # ========== 核心修改3：构建预处理管道，确保特征和app.py对齐 ==========
    # 构建预处理管道
    preprocessor = ColumnTransformer(
        transformers=[
            ('num', StandardScaler(), numeric_cols),
            ('cat', OneHotEncoder(sparse_output=False, drop='first', handle_unknown='ignore'), categorical_cols)
        ],
        remainder='drop'
    )
    
    # 拟合并转换特征
    X_processed = preprocessor.fit_transform(df[numeric_cols + categorical_cols])
    
    # 获取处理后的特征名（关键：和app.py严格匹配）
    cat_encoder = preprocessor.named_transformers_['cat']
    cat_feature_names = cat_encoder.get_feature_names_out(categorical_cols)
    processed_feature_names = list(numeric_cols) + list(cat_feature_names)
    
    # 确保特征顺序/数量和app.py一致
    final_feature_names = []
    final_X = []
    for feat in TRAIN_FEATURES_STANDARD:
        if feat in processed_feature_names:
            idx = processed_feature_names.index(feat)
            final_X.append(X_processed[:, idx])
            final_feature_names.append(feat)
        else:
            # 缺失特征填充0
            final_X.append(np.zeros(X_processed.shape[0]))
            final_feature_names.append(feat)
    X_processed = np.array(final_X).T
    
    # 6. 划分训练/测试集（分层抽样，确保类别分布一致）
    X_train, X_test, y_train, y_test = train_test_split(
        X_processed, y, test_size=0.2, random_state=42, stratify=y
    )
    
    # ========== 新增：SVM专用特征标准化（单独保存） ==========
    # SVM对特征尺度极度敏感，单独做标准化（和预处理管道分离，方便预测时复用）
    svm_scaler = StandardScaler()
    X_train_svm = svm_scaler.fit_transform(X_train)
    X_test_svm = svm_scaler.transform(X_test)
    # 保存SVM专用scaler
    joblib.dump(svm_scaler, os.path.join(MODEL_SAVE_DIR, 'svm_scaler.pkl'))
    
    # 7. 保存处理后的数据
    pd.DataFrame(X_train, columns=final_feature_names).to_csv('data/X_train.csv', index=False)
    pd.DataFrame(X_test, columns=final_feature_names).to_csv('data/X_test.csv', index=False)
    pd.DataFrame(y_train, columns=[LABEL_COLUMN]).to_csv('data/y_train.csv', index=False)
    pd.DataFrame(y_test, columns=[LABEL_COLUMN]).to_csv('data/y_test.csv', index=False)
    # 保存SVM专用训练数据
    pd.DataFrame(X_train_svm, columns=final_feature_names).to_csv('data/X_train_svm.csv', index=False)
    pd.DataFrame(X_test_svm, columns=final_feature_names).to_csv('data/X_test_svm.csv', index=False)
    
    # 8. 保存特征名和预处理管道
    with open(FEATURE_NAMES_FILE, 'w', encoding='utf-8') as f:
        f.write('\n'.join(final_feature_names))
    joblib.dump(preprocessor, os.path.join(MODEL_SAVE_DIR, 'preprocessor.pkl'))
    
    # 打印完成信息
    print(f"\n✅ 数据预处理完成：")
    print(f"   训练集：特征{X_train.shape}，标签{y_train.shape}")
    print(f"   测试集：特征{X_test.shape}，标签{y_test.shape}")
    print(f"   SVM训练集（标准化后）：特征{X_train_svm.shape}")
    print(f"   最终特征数（和app.py对齐）：{len(final_feature_names)}")
    print(f"   标签分布 - 训练集：不满意{sum(y_train==0)}，满意{sum(y_train==1)}")
    print(f"   标签分布 - 测试集：不满意{sum(y_test==0)}，满意{sum(y_test==1)}")
    
    # 计算类别平衡权重（全局可用）
    global scale_pos_weight
    scale_pos_weight = sum(y_train==0)/sum(y_train==1) if sum(y_train==1) > 0 else 1.0
    print(f"   类别平衡权重scale_pos_weight：{scale_pos_weight:.2f}")
    
    return X_train, X_test, X_train_svm, X_test_svm, y_train, y_test, final_feature_names, preprocessor

# ===================== 2. 构建模型（核心修改：新增SVM） =====================
def build_models(y_train):
    """构建优化后的模型集合（新增SVM，修复类别平衡参数生效逻辑）"""
    # 计算类别平衡权重
    pos_count = sum(y_train == 1)
    neg_count = sum(y_train == 0)
    scale_pos_weight = neg_count / pos_count if pos_count != 0 else 1.0
    
    models = {
        '逻辑回归': LogisticRegression(
            random_state=42, 
            max_iter=2000, 
            class_weight='balanced',  # 强制平衡类别
            C=0.1  # 增加正则化，防止过拟合
        ),
        '随机森林': RandomForestClassifier(
            random_state=42, 
            n_estimators=200,  # 增加树数量，提升泛化能力
            max_depth=8,       # 减小深度，防止过拟合
            class_weight='balanced',
            min_samples_split=8,
            min_samples_leaf=4
        ),
        'XGBoost(基础)': xgb.XGBClassifier(
            objective='binary:logistic',
            random_state=42,
            eval_metric='logloss',
            learning_rate=0.08,
            max_depth=5,
            n_estimators=250,
            reg_alpha=0.2,     # 增加L1正则
            reg_lambda=1.5,    # 增加L2正则
            subsample=0.8,
            colsample_bytree=0.8,
            scale_pos_weight=scale_pos_weight,  # 确保平衡权重生效
            gamma=0.1,         # 增加分裂阈值，减少过拟合
            enable_categorical=False
        ),
        # ========== 新增：SVM模型（最优参数配置） ==========
        'SVM': SVC(
            kernel='rbf',                # 径向基核函数（适合非线性数据）
            C=1.0,                       # 惩罚系数（平衡训练误差和泛化）
            gamma='scale',               # 核函数参数（自动适配特征尺度）
            class_weight='balanced',     # 类别平衡
            probability=True,            # 开启概率预测（必须，否则无法输出置信度）
            random_state=42,
            cache_size=2000,             # 增大缓存（加速训练）
            max_iter=10000               # 最大迭代次数
        )
    }
    return models

# ===================== 3. 模型评估（修改：支持SVM） =====================
def evaluate_models(models, X_train, X_test, X_train_svm, X_test_svm, y_train, y_test):
    metrics_df = pd.DataFrame(columns=['模型', '准确率', 'AUC', 'F1-Score', '召回率'])
    
    print("\n📊 模型性能评估：")
    print("-" * 80)
    
    best_model = None
    best_auc = 0
    trained_models = {}  # 保存训练好的所有模型
    
    for name, model in models.items():
        # 训练模型（SVM使用标准化后的特征）
        if name == 'SVM':
            model.fit(X_train_svm, y_train)
            # 预测（SVM用标准化特征）
            y_pred = model.predict(X_test_svm)
            y_pred_proba = model.predict_proba(X_test_svm)[:, 1]
        else:
            model.fit(X_train, y_train)
            y_pred = model.predict(X_test)
            y_pred_proba = model.predict_proba(X_test)[:, 1]
        
        trained_models[name] = model  # 保存训练好的模型
        
        # 计算指标
        acc = accuracy_score(y_test, y_pred)
        auc = roc_auc_score(y_test, y_pred_proba)
        f1 = f1_score(y_test, y_pred)
        recall = recall_score(y_test, y_pred)
        
        # 保存指标
        metrics_df.loc[len(metrics_df)] = [name, round(acc, 4), round(auc, 4), round(f1, 4), round(recall, 4)]
        
        # 打印详细结果
        print(f"\n✅ {name}：")
        print(f"   准确率：{acc:.4f} | AUC：{auc:.4f} | F1-Score：{f1:.4f} | 召回率：{recall:.4f}")
        print("   分类报告：")
        print(classification_report(y_test, y_pred, target_names=['不满意', '满意']))
        
        # 记录最优模型
        if auc > best_auc:
            best_auc = auc
            best_model = model
    
    # 保存指标（包含SVM）
    metrics_df.to_csv(os.path.join(MODEL_SAVE_DIR, 'model_metrics.csv'), index=False)
    print(f"\n📄 模型指标已保存至 {MODEL_SAVE_DIR}/model_metrics.csv")
    print(f"🏆 最优模型：{metrics_df.loc[metrics_df['AUC'].idxmax(), '模型']} (AUC={best_auc:.4f})")
    
    # 新增：打印模型对比总结
    print(f"\n📈 核心模型对比（AUC）：")
    for idx, row in metrics_df.iterrows():
        print(f"   {row['模型']}：{row['AUC']:.4f}")
    
    return metrics_df, best_model, trained_models

# ===================== 4. XGBoost参数调优（增强版） =====================
def tune_xgboost(X_train, y_train):
    print("\n🔧 XGBoost参数调优（网格搜索）：")
    print("-" * 80)
    
    # 计算类别平衡权重
    pos_count = sum(y_train == 1)
    neg_count = sum(y_train == 0)
    scale_pos_weight = neg_count / pos_count if pos_count != 0 else 1.0
    
    # 基础模型
    xgb_base = xgb.XGBClassifier(
        objective='binary:logistic',
        random_state=42,
        eval_metric='logloss',
        scale_pos_weight=scale_pos_weight,
        enable_categorical=False
    )
    
    # 更精准的参数网格
    param_grid = {
        'learning_rate': [0.05, 0.08],
        'max_depth': [4, 5],
        'n_estimators': [200, 250],
        'reg_alpha': [0.1, 0.2],
        'reg_lambda': [1.0, 1.5],
        'gamma': [0.05, 0.1]
    }
    
    # 网格搜索（使用AUC评分，5折交叉验证）
    grid_search = GridSearchCV(
        estimator=xgb_base,
        param_grid=param_grid,
        cv=5,
        scoring='roc_auc',
        n_jobs=-1,
        verbose=1
    )
    grid_search.fit(X_train, y_train)
    
    best_params = grid_search.best_params_
    best_xgb = grid_search.best_estimator_
    
    print(f"\n🎉 XGBoost调优完成：")
    print(f"   最优参数：{best_params}")
    print(f"   5折交叉验证AUC：{grid_search.best_score_:.4f}")
    
    # 保存最优参数
    pd.DataFrame([best_params]).to_csv(
        os.path.join(MODEL_SAVE_DIR, 'xgb_best_params.csv'), index=False
    )
    return best_xgb, best_params

# ===================== 5. 特征重要性分析（核心增强：展示23个特征完整信息） =====================
def analyze_feature_importance(model, feature_names):
    print("\n🔍 特征重要性分析（23个特征完整展示）：")
    print("-" * 120)
    
    # 获取特征重要性
    if isinstance(model, xgb.XGBClassifier):
        importance = model.feature_importances_
    else:
        # 非XGBoost模型用系数/特征重要性
        if isinstance(model, LogisticRegression):
            importance = np.abs(model.coef_[0])
        elif isinstance(model, RandomForestClassifier):
            importance = model.feature_importances_
        # 新增：SVM无原生特征重要性，用替代方案
        elif isinstance(model, SVC):
            # SVM用核函数的特征贡献度（简化版）
            importance = np.zeros(len(feature_names))
            print("⚠️ SVM模型无原生特征重要性，跳过特征重要性分析")
            return pd.DataFrame()
    
    # ========== 核心新增：23个特征完整信息展示 ==========
    # 构建完整的特征重要性DataFrame（包含索引、特征名、权重、排名、影响等级）
    importance_df = pd.DataFrame({
        '索引': range(len(feature_names)),
        '特征名': feature_names,
        '权重(影响因数)': importance,
        '权重排名': importance.argsort()[::-1].argsort() + 1,  # 1为最高
        '影响等级': [''] * len(feature_names)
    })
    
    # 定义影响等级（按权重划分）
    high_threshold = np.percentile(importance, 90)  # 前10%为高影响
    mid_threshold = np.percentile(importance, 50)   # 50%-90%为中影响
    for idx in importance_df.index:
        weight = importance_df.loc[idx, '权重(影响因数)']
        if weight >= high_threshold:
            importance_df.loc[idx, '影响等级'] = '高'
        elif weight >= mid_threshold:
            importance_df.loc[idx, '影响等级'] = '中'
        else:
            importance_df.loc[idx, '影响等级'] = '低'
    
    # 按权重降序排序
    importance_df = importance_df.sort_values(by='权重(影响因数)', ascending=False).reset_index(drop=True)
    
    # ========== 1. 终端打印完整23个特征信息（表格形式） ==========
    print("\n📋 23个特征完整重要性信息（按影响因数降序）：")
    print("-" * 120)
    # 打印表头
    print(f"{'排名':<4} {'索引':<4} {'特征名':<40} {'权重(影响因数)':<15} {'影响等级':<6}")
    print("-" * 120)
    # 打印每行数据
    for idx in importance_df.index:
        rank = importance_df.loc[idx, '权重排名']
        feat_idx = importance_df.loc[idx, '索引']
        feat_name = importance_df.loc[idx, '特征名']
        weight = importance_df.loc[idx, '权重(影响因数)']
        level = importance_df.loc[idx, '影响等级']
        # 高亮高影响特征
        if level == '高':
            print(f"🔴 {rank:<3} {feat_idx:<3} {feat_name:<40} {weight:<15.6f} {level:<6}")
        elif level == '中':
            print(f"🟡 {rank:<3} {feat_idx:<3} {feat_name:<40} {weight:<15.6f} {level:<6}")
        else:
            print(f"⚪ {rank:<3} {feat_idx:<3} {feat_name:<40} {weight:<15.6f} {level:<6}")
    
    # ========== 2. 打印关键统计信息 ==========
    print("\n📊 特征重要性统计：")
    print(f"   高影响特征（前10%）：{len(importance_df[importance_df['影响等级']=='高'])} 个")
    print(f"   中影响特征（50%-90%）：{len(importance_df[importance_df['影响等级']=='中'])} 个")
    print(f"   低影响特征（后50%）：{len(importance_df[importance_df['影响等级']=='低'])} 个")
    print(f"   权重最高的特征：{importance_df.iloc[0]['特征名']}（权重={importance_df.iloc[0]['权重(影响因数)']:.6f}）")
    print(f"   舱位特征（Class）权重：{importance_df[importance_df['特征名']=='Class']['权重(影响因数)'].values[0]:.6f}")
    print(f"   WiFi特征权重：{importance_df[importance_df['特征名']=='Inflight wifi service']['权重(影响因数)'].values[0]:.6f}")
    print(f"   在线登机特征权重：{importance_df[importance_df['特征名']=='Online boarding']['权重(影响因数)'].values[0]:.6f}")
    
    # ========== 3. 保存完整的特征重要性文件 ==========
    importance_df.to_csv(os.path.join(MODEL_SAVE_DIR, 'full_feature_importance.csv'), index=False, encoding='utf-8')
    print(f"\n💾 完整特征重要性已保存至：{os.path.join(MODEL_SAVE_DIR, 'full_feature_importance.csv')}")
    
    # ========== 4. 绘制Top20特征重要性图（重点展示评分/延迟特征） ==========
    plt.figure(figsize=(16, 12))
    top20 = importance_df.head(20)
    colors = ['#165DFF' if any(key in f.lower() for key in ['delay', 'service', 'wifi', 'comfort']) else '#666666' 
              for f in top20['特征名']]
    plt.barh(top20['特征名'][::-1], top20['权重(影响因数)'][::-1], color=colors[::-1])
    plt.xlabel('特征重要性得分', fontsize=12)
    plt.ylabel('特征名称', fontsize=12)
    plt.title('特征重要性排名（Top20）', fontsize=14, fontweight='bold')
    plt.grid(axis='x', alpha=0.3)
    
    # 标注关键特征
    for i, (idx, row) in enumerate(top20[::-1].iterrows()):
        if 'Delay' in row['特征名'] or 'delay' in row['特征名']:
            plt.text(row['权重(影响因数)'] + 0.001, i, '⭐', color='red', fontsize=12)
    
    plt.tight_layout()
    plt.savefig(os.path.join(MODEL_SAVE_DIR, 'feature_importance.png'), dpi=300)
    plt.close()
    
    # ========== 5. 打印关键特征详情 ==========
    print(f"\n🔍 关键特征详情：")
    print(f"   评分类特征权重：")
    service_features = [f for f in feature_names if any(key in f for key in ['service', 'wifi', 'comfort', 'food', 'cleanliness'])]
    for f in service_features[:8]:  # 展示前8个
        score = importance_df[importance_df['特征名']==f]['权重(影响因数)'].values[0]
        print(f"     - {f}: {score:.6f}")
    print(f"   延迟类特征权重：")
    delay_features = [f for f in feature_names if any(key in f for key in ['Delay', 'delay'])]
    if delay_features:
        for f in delay_features:
            score = importance_df[importance_df['特征名']==f]['权重(影响因数)'].values[0]
            print(f"     - {f}: {score:.6f}")
    else:
        print(f"     - 未找到延迟相关特征")
    print(f"   舱位相关特征权重：")
    class_features = [f for f in feature_names if 'Class' in f]
    for f in class_features:
        score = importance_df[importance_df['特征名']==f]['权重(影响因数)'].values[0]
        print(f"     - {f}: {score:.6f}")
    
    return importance_df

# ===================== 6. 保存所有模型（修改：新增SVM） =====================
def save_all_models(trained_models, best_xgb_model, preprocessor, final_feature_names):
    """
    保存所有训练好的模型（供前端选择）：
    1. 逻辑回归模型：logistic_regression_model.pkl
    2. 随机森林模型：random_forest_model.pkl
    3. XGBoost基础模型：xgboost_model.pkl
    4. 最优XGBoost模型：best_xgb_model.pkl（按要求命名）
    5. SVM模型：svm_model.pkl（新增）
    6. 特征列表：train_features.json（新增，和app.py对齐）
    """
    # ✅ 核心新增：保存特征列表到JSON（和模型一起保存，确保预测时能找到）
    train_features_path = os.path.join(MODEL_SAVE_DIR, 'train_features.json')
    with open(train_features_path, 'w', encoding='utf-8') as f:
        json.dump(final_feature_names, f, ensure_ascii=False, indent=2)
    print(f"✅ 特征列表已保存至：{train_features_path}")
    
    # 1. 保存逻辑回归模型
    lr_model = trained_models['逻辑回归']
    lr_path = os.path.join(MODEL_SAVE_DIR, MODEL_FILES['logistic_regression'])
    joblib.dump(lr_model, lr_path)
    
    # 2. 保存随机森林模型
    rf_model = trained_models['随机森林']
    rf_path = os.path.join(MODEL_SAVE_DIR, MODEL_FILES['random_forest'])
    joblib.dump(rf_model, rf_path)
    
    # 3. 保存XGBoost基础模型
    xgb_base_model = trained_models['XGBoost(基础)']
    xgb_base_path = os.path.join(MODEL_SAVE_DIR, MODEL_FILES['xgboost'])
    joblib.dump(xgb_base_model, xgb_base_path)
    
    # 4. 保存最优XGBoost模型（按要求命名为best_xgb_model.pkl）
    best_xgb_path = os.path.join(MODEL_SAVE_DIR, MODEL_FILES['best_xgb'])
    joblib.dump(best_xgb_model, best_xgb_path)
    
    # 5. 新增：保存SVM模型
    svm_model = trained_models['SVM']
    svm_path = os.path.join(MODEL_SAVE_DIR, MODEL_FILES['svm'])
    joblib.dump(svm_model, svm_path)
    
    # 读取特征名
    with open(FEATURE_NAMES_FILE, 'r', encoding='utf-8') as f:
        feature_names = [line.strip() for line in f if line.strip()]
    
    # 保存预测工具（包含预处理管道和特征名）
    predict_utils = {
        'preprocessor': preprocessor,
        'feature_names': feature_names,
        'label_mapping': LABEL_MAPPING,
        'inverse_label_mapping': {v: k for k, v in LABEL_MAPPING.items()},
        'model_files': MODEL_FILES,
        'CLASS_MAP': {'Business': 0, 'Eco': 1, 'Eco Plus': 2},  # 和app.py对齐
        'svm_scaler_path': os.path.join(MODEL_SAVE_DIR, 'svm_scaler.pkl')  # 新增：SVM scaler路径
    }
    joblib.dump(predict_utils, os.path.join(MODEL_SAVE_DIR, 'predict_utils.pkl'))
    
    # 打印保存信息
    print(f"\n💾 所有模型保存完成：")
    print(f"   📌 逻辑回归模型：{lr_path}")
    print(f"   📌 随机森林模型：{rf_path}")
    print(f"   📌 XGBoost基础模型：{xgb_base_path}")
    print(f"   📌 最优XGBoost模型：{best_xgb_path}（按要求命名）")
    print(f"   📌 SVM模型：{svm_path}（新增）")
    print(f"   📌 SVM专用标准化器：{os.path.join(MODEL_SAVE_DIR, 'svm_scaler.pkl')}")
    print(f"   📌 预处理管道：{os.path.join(MODEL_SAVE_DIR, 'preprocessor.pkl')}")
    print(f"   📌 预测工具：{os.path.join(MODEL_SAVE_DIR, 'predict_utils.pkl')}")
    print(f"   📌 特征列表：{train_features_path}（新增，供app.py加载）")
    print(f"   📌 完整特征重要性：{os.path.join(MODEL_SAVE_DIR, 'full_feature_importance.csv')}")

# ===================== 7. 测试不同模型的预测效果（增强版：新增SVM） =====================
def test_all_models_prediction(model_dir, feature_names):
    """测试所有模型的预测效果（验证极端情况）"""
    print("\n📝 多模型预测效果测试（极端情况验证）：")
    print("-" * 80)
    
    # 构建极端测试样本（全1分+600分钟延迟）
    extreme_sample = np.zeros(len(feature_names))
    # 填充极端值
    for i, feat in enumerate(feature_names):
        if feat == 'Age':
            extreme_sample[i] = 35
        elif feat == 'Class':
            extreme_sample[i] = 0  # Business
        elif feat == 'Flight Distance':
            extreme_sample[i] = 1000
        elif 'service' in feat.lower() or 'wifi' in feat.lower() or 'comfort' in feat.lower() or 'cleanliness' in feat.lower():
            extreme_sample[i] = 1  # 全1分
        elif 'Delay' in feat or 'delay' in feat:
            extreme_sample[i] = np.log1p(600)  # 600分钟延迟（对数变换后）
        elif 'Gender_Male' in feat:
            extreme_sample[i] = 1
        elif 'Customer Type_disloyal Customer' in feat:
            extreme_sample[i] = 0
        elif 'Type of Travel_Personal Travel' in feat:
            extreme_sample[i] = 0
        elif 'Arrival Delay in Minutes_na' in feat:
            extreme_sample[i] = 0
    
    extreme_sample = extreme_sample.reshape(1, -1)
    
    # 加载SVM专用scaler
    svm_scaler = joblib.load(os.path.join(model_dir, 'svm_scaler.pkl'))
    extreme_sample_svm = svm_scaler.transform(extreme_sample)
    
    # 加载并测试每个模型（新增SVM）
    models_to_test = {
        '逻辑回归': MODEL_FILES['logistic_regression'],
        '随机森林': MODEL_FILES['random_forest'],
        '最优XGBoost': MODEL_FILES['best_xgb'],
        'SVM': MODEL_FILES['svm']  # 新增
    }
    
    for model_name, model_file in models_to_test.items():
        model_path = os.path.join(model_dir, model_file)
        if not os.path.exists(model_path):
            print(f"⚠️ {model_name} 模型文件不存在：{model_path}")
            continue
        
        model = joblib.load(model_path)
        # SVM使用标准化后的样本
        if model_name == 'SVM':
            pred_proba = model.predict_proba(extreme_sample_svm)[0][1]
            pred_label = '满意' if model.predict(extreme_sample_svm)[0] == 1 else '不满意'
        else:
            pred_proba = model.predict_proba(extreme_sample)[0][1]
            pred_label = '满意' if model.predict(extreme_sample)[0] == 1 else '不满意'
        
        print(f"✅ {model_name} 极端样本预测结果：")
        print(f"   满意概率：{pred_proba:.4f} | 最终结论：{pred_label}")
    
    print("\n✅ 极端情况预测测试完成！")

# ===================== 主函数（核心修改） =====================
if __name__ == '__main__':
    try:
        # 1. 数据加载与预处理（新增SVM专用数据）
        X_train, X_test, X_train_svm, X_test_svm, y_train, y_test, final_feature_names, preprocessor = load_and_preprocess_data()
        
        # ✅ 修复：打印训练时的特征列表（用final_feature_names，避免NameError）
        print("\n✅ 训练时的特征列表（顺序很重要）：", final_feature_names)
        print(f"✅ 特征总数：{len(final_feature_names)}（确认是23个）")
        
        # 2. 构建模型（传入y_train，确保类别平衡参数生效）
        models = build_models(y_train)
        
        # 3. 评估基准模型（传入SVM专用数据）
        metrics_df, base_best_model, trained_models = evaluate_models(models, X_train, X_test, X_train_svm, X_test_svm, y_train, y_test)
        
        # 4. XGBoost参数调优
        best_xgb, best_params = tune_xgboost(X_train, y_train)
        
        # 5. 评估调优后模型
        print("\n📊 调优后XGBoost测试集性能：")
        y_pred_best = best_xgb.predict(X_test)
        y_pred_proba_best = best_xgb.predict_proba(X_test)[:, 1]
        print(f"   准确率：{accuracy_score(y_test, y_pred_best):.4f}")
        print(f"   AUC：{roc_auc_score(y_test, y_pred_proba_best):.4f}")
        print(f"   F1-Score：{f1_score(y_test, y_pred_best):.4f}")
        print(f"   不满意样本召回率：{recall_score(y_test, y_pred_best, pos_label=0):.4f}")  # 重点关注不满意样本召回率
        
        # 6. 特征重要性分析（用最优XGBoost模型，展示23个特征完整信息）
        analyze_feature_importance(best_xgb, final_feature_names)
        
        # 7. 保存所有模型（包含SVM，传入final_feature_names）
        save_all_models(trained_models, best_xgb, preprocessor, final_feature_names)
        
        # 8. 测试多模型预测效果（极端情况，包含SVM）
        test_all_models_prediction(MODEL_SAVE_DIR, final_feature_names)
        
        print("\n🎉 模型训练全流程成功完成！")
        print(f"\n📌 输出文件位置：")
        print(f"   - 预处理数据：data/ 目录（含SVM专用数据）")
        print(f"   - 所有模型文件：{MODEL_SAVE_DIR}/ 目录（共5个模型文件）")
        print(f"   - 特征重要性图表：{MODEL_SAVE_DIR}/feature_importance.png")
        print(f"   - 最优模型文件：{os.path.join(MODEL_SAVE_DIR, 'best_xgb_model.pkl')}")
        print(f"   - SVM模型文件：{os.path.join(MODEL_SAVE_DIR, 'svm_model.pkl')}")
        print(f"   - 特征列表文件：{os.path.join(MODEL_SAVE_DIR, 'train_features.json')}（供app.py加载）")
        print(f"   - 完整特征重要性：{os.path.join(MODEL_SAVE_DIR, 'full_feature_importance.csv')}（23个特征详细信息）")
        
    except Exception as e:
        print(f"\n❌ 模型训练失败：{str(e)}")
        import traceback
        traceback.print_exc()