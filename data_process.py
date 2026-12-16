import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import os

# 解决中文显示问题
plt.rcParams['font.sans-serif'] = ['SimHei']
plt.rcParams['axes.unicode_minus'] = False
plt.rcParams['figure.dpi'] = 300  # 图片分辨率300dpi（论文要求）
plt.rcParams['savefig.dpi'] = 300

# ===================== 适配Kaggle原版数据集的配置 =====================
REDUNDANT_COLS = ['Unnamed: 0', 'id']
TARGET_COL = 'satisfaction'
MISSING_COL = 'Arrival Delay in Minutes'
SATISFACTION_MAP = {'neutral or dissatisfied': 0, 'satisfied': 1}
CLASS_MAP = {'Eco': 0, 'Eco Plus': 1, 'Business': 2}

# 1. 加载数据（保留你原有代码）
def load_data(data_dir='data'):
    train_path = os.path.join(data_dir, 'train.csv')
    test_path = os.path.join(data_dir, 'test.csv')
    
    if not os.path.exists(train_path):
        raise FileNotFoundError(f"训练集文件不存在：{train_path}")
    if not os.path.exists(test_path):
        raise FileNotFoundError(f"测试集文件不存在：{test_path}")
    
    train_df = pd.read_csv(train_path, encoding='utf-8')
    test_df = pd.read_csv(test_path, encoding='utf-8')
    
    all_df = pd.concat([train_df, test_df], ignore_index=True)
    print(f"✅ Kaggle数据集加载完成：训练集{len(train_df)}条，测试集{len(test_df)}条，合并后{len(all_df)}条")
    print(f"📋 数据集列名：\n{all_df.columns.tolist()}")
    return all_df, train_df, test_df

# 2. 数据清洗（保留你原有代码）
def clean_data(df):
    print("\n🔍 缺失值统计：")
    missing_info = df.isnull().sum()[df.isnull().sum() > 0]
    if len(missing_info) == 0:
        print("   无缺失值")
    else:
        print(missing_info)
    
    if MISSING_COL in df.columns:
        df[MISSING_COL] = df[MISSING_COL].fillna(df[MISSING_COL].mean())
    
    df = df[df['Flight Distance'] > 0]
    df = df[df['Age'] >= 0]
    df = df.drop(REDUNDANT_COLS, axis=1, errors='ignore')
    
    if TARGET_COL in df.columns:
        df[TARGET_COL] = df[TARGET_COL].map(SATISFACTION_MAP)
        if df[TARGET_COL].isnull().any():
            raise ValueError("❌ 满意度标签映射失败")
    
    print(f"✅ 数据清洗完成：剩余{len(df)}条数据")
    return df

# 3. 特征工程（保留你原有代码）
def feature_engineering(df):
    from sklearn.preprocessing import StandardScaler
    
    X = df.drop(TARGET_COL, axis=1)
    y = df[TARGET_COL]
    
    cat_feats = X.select_dtypes(include=['object']).columns.tolist()
    num_feats = X.select_dtypes(include=['int64', 'float64']).columns.tolist()
    print(f"\n📊 特征分类：")
    print(f"   分类特征：{cat_feats}")
    print(f"   连续特征：{num_feats}")
    
    if 'Class' in X.columns:
        X['Class'] = X['Class'].map(CLASS_MAP)
        cat_feats.remove('Class')
    
    X = pd.get_dummies(X, columns=cat_feats, drop_first=True)
    
    scaler = StandardScaler()
    X[num_feats] = scaler.fit_transform(X[num_feats])
    
    corr_matrix = X.corr().abs()
    upper = corr_matrix.where(np.triu(np.ones(corr_matrix.shape), k=1).astype(bool))
    to_drop = [col for col in upper.columns if any(upper[col] > 0.9)]
    X = X.drop(to_drop, axis=1)
    print(f"✅ 特征工程完成：剔除{len(to_drop)}个共线性特征，最终特征数{X.shape[1]}")
    
    with open('feature_names.txt', 'w', encoding='utf-8') as f:
        f.write('\n'.join(X.columns.tolist()))
    
    return X, y, scaler

# 4. 生成3.1专属描述性统计图片（核心修改部分）
def eda_analysis_3_1(df, save_path='eda_plots_3_1'):
    if not os.path.exists(save_path):
        os.makedirs(save_path)
    
    # ========== 图3-1：乘客满意度分布柱状图 ==========
    plt.figure(figsize=(8, 6))
    satisfaction_counts = df[TARGET_COL].value_counts()
    sns.barplot(x=['不满意', '满意'], y=[satisfaction_counts[0], satisfaction_counts[1]], palette=['#FF6B6B', '#4ECDC4'])
    # 添加数值标签
    for i, v in enumerate([satisfaction_counts[0], satisfaction_counts[1]]):
        plt.text(i, v + 1000, f'{v}\n({v/len(df)*100:.1f}%)', ha='center', fontsize=10)
    plt.title('图3-1 航空乘客满意度分布', fontsize=12, fontweight='bold')
    plt.xlabel('满意度标签', fontsize=10)
    plt.ylabel('样本数量', fontsize=10)
    plt.tight_layout()
    plt.savefig(os.path.join(save_path, '图3-1 满意度分布.png'), bbox_inches='tight')
    plt.close()
    
    # ========== 图3-2：乘客年龄分布直方图 ==========
    plt.figure(figsize=(10, 6))
    sns.histplot(df['Age'], bins=20, kde=True, color='#45B7D1', edgecolor='black')
    plt.axvline(df['Age'].mean(), color='red', linestyle='--', label=f'平均年龄：{df["Age"].mean():.1f}岁')
    plt.axvline(df['Age'].median(), color='orange', linestyle='--', label=f'中位数年龄：{df["Age"].median():.1f}岁')
    plt.title('图3-2 乘客年龄分布', fontsize=12, fontweight='bold')
    plt.xlabel('年龄（岁）', fontsize=10)
    plt.ylabel('频数', fontsize=10)
    plt.legend()
    plt.tight_layout()
    plt.savefig(os.path.join(save_path, '图3-2 年龄分布.png'), bbox_inches='tight')
    plt.close()
    
    # ========== 图3-3：航班飞行距离分布箱线图 ==========
    plt.figure(figsize=(8, 6))
    sns.boxplot(y=df['Flight Distance'], color='#96CEB4', width=0.5)
    plt.text(0.1, df['Flight Distance'].mean(), f'平均里程：{df["Flight Distance"].mean():.0f}公里', 
             fontsize=10, bbox=dict(boxstyle="round,pad=0.3", facecolor='yellow', alpha=0.5))
    plt.title('图3-3 航班飞行距离分布', fontsize=12, fontweight='bold')
    plt.ylabel('飞行距离（公里）', fontsize=10)
    plt.tight_layout()
    plt.savefig(os.path.join(save_path, '图3-3 飞行距离分布.png'), bbox_inches='tight')
    plt.close()
    
    # ========== 图3-4：核心服务特征与满意度关系箱线图 ==========
    plt.figure(figsize=(12, 6))
    # 选择2个核心服务特征（匹配你论文的Service类特征）
    service_feats = ['Online boarding', 'Inflight wifi service']
    df_melt = pd.melt(df, id_vars=[TARGET_COL], value_vars=service_feats, 
                      var_name='服务特征', value_name='评分')
    
    # 🔴 修改点1：将0/1数值映射为中文标签，避免图例颜色错乱
    df_melt[TARGET_COL] = df_melt[TARGET_COL].map({0: '不满意', 1: '满意'})
    
    # 🔴 修改点2：palette直接绑定中文标签，hue_order固定顺序
    sns.boxplot(x='服务特征', y='评分', hue=TARGET_COL, data=df_melt, 
                palette={'不满意': '#FF6B6B', '满意': '#4ECDC4'},  # 中文标签对应颜色
                hue_order=['不满意', '满意'])  # 固定图例顺序
    
    plt.title('图3-4 核心服务特征评分与满意度关系', fontsize=12, fontweight='bold')
    plt.xlabel('服务特征', fontsize=10)
    plt.ylabel('评分（1-5分）', fontsize=10)
    # 🔴 修改点3：删除手动设置legend，让seaborn自动生成（颜色已绑定）
    plt.legend(loc='upper right')
    plt.xticks([0,1], ['在线登机便利性', '机上WiFi服务'])  # 中文标注
    plt.tight_layout()
    plt.savefig(os.path.join(save_path, '图3-4 服务特征与满意度关系.png'), bbox_inches='tight')
    plt.close()
    
    # ========== 图3-5：特征相关性热力图（核心特征） ==========
    # 筛选核心特征（匹配你论文的相关性分析）
    core_feats = ['Age', 'Flight Distance', 'Online boarding', 'Inflight wifi service', 
                  'Arrival Delay in Minutes', TARGET_COL]
    corr = df[core_feats].corr()
    plt.figure(figsize=(10, 8))
    sns.heatmap(corr, annot=True, cmap='coolwarm', fmt='.2f', linewidths=0.5)
    plt.title('图3-5 核心特征相关性热力图', fontsize=12, fontweight='bold')
    plt.tight_layout()
    plt.savefig(os.path.join(save_path, '图3-5 核心特征相关性.png'), bbox_inches='tight')
    plt.close()
    
    print(f"✅ 3.1描述性统计图片生成完成：共5张，保存至{save_path}文件夹")

# 5. 拆分并保存数据（保留你原有代码）
def split_and_save(X, y, train_df, test_df):
    X_train = X.iloc[:len(train_df), :]
    y_train = y.iloc[:len(train_df)]
    X_test = X.iloc[len(train_df):, :]
    y_test = y.iloc[len(train_df):]
    
    if not os.path.exists('data'):
        os.makedirs('data')
    X_train.to_csv(os.path.join('data', 'X_train.csv'), index=False)
    X_test.to_csv(os.path.join('data', 'X_test.csv'), index=False)
    y_train.to_csv(os.path.join('data', 'y_train.csv'), index=False)
    y_test.to_csv(os.path.join('data', 'y_test.csv'), index=False)
    
    print(f"✅ 数据拆分完成：")
    print(f"   训练集特征：{X_train.shape}，训练集标签：{y_train.shape}")
    print(f"   测试集特征：{X_test.shape}，测试集标签：{y_test.shape}")
    return X_train, X_test, y_train, y_test

# 主函数：执行并生成3.1图片
if __name__ == '__main__':
    try:
        all_df, train_df, test_df = load_data()
        all_df_clean = clean_data(all_df)
        eda_analysis_3_1(all_df_clean)  # 生成3.1专属图片
        X, y, scaler = feature_engineering(all_df_clean)
        X_train, X_test, y_train, y_test = split_and_save(X, y, train_df, test_df)
        
        print("\n🎉 数据预处理+3.1图片生成全流程完成！")
    except Exception as e:
        print(f"\n❌ 执行失败：{str(e)}")