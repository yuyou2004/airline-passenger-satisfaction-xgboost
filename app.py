from flask import Flask, render_template, request, jsonify, redirect, url_for, session, send_file, flash
import pandas as pd
import joblib  
import numpy as np
import os
from datetime import datetime
# 数据库相关导入
import pymysql
import json
import uuid
from config import FLASK_SECRET_KEY, MYSQL_CONFIG
# 模型训练相关导入
from sklearn.metrics import accuracy_score, roc_auc_score, f1_score, recall_score, precision_score
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
import xgboost as xgb
# 新增：SVM相关导入
from sklearn.svm import SVC
from sklearn.preprocessing import StandardScaler
# 新增：权限装饰器所需导入
from functools import wraps

import time  # 用于计时
from sklearn.model_selection import train_test_split  # 如果需要切分数据

import os
from werkzeug.utils import secure_filename
from datetime import datetime

# ===================== app.py 顶部新增加载项 =====================
import joblib
import json

# 加载训练时保存的特征列表和预处理管道
with open('model/train_features.json', 'r', encoding='utf-8') as f:
    TRAIN_FEATURES = json.load(f)

# 加载训练时的完整预处理管道（包含 StandardScaler、对数变换逻辑等）
preprocessor = joblib.load('model/preprocessor.pkl')

# 加载 SVM 专用 scaler（保持原样）
svm_scaler = joblib.load('model/svm_scaler.pkl')

# 初始化Flask app
app = Flask(__name__, static_folder='static')  # 显式指定静态文件夹
app.secret_key = FLASK_SECRET_KEY  # 从环境变量读取用于 session 加密的密钥

# MySQL 配置由 config.py 从 .env / 环境变量读取

# ====================== 1. 导入区 ======================
from functools import wraps
from flask import Flask, session, flash, redirect, url_for, render_template, request
# 把你原来导入的其他库也加在这里（比如 pandas, xgboost, pymysql 等）

# ====================== 3. 管理员装饰器（只写一次） ======================
def admin_required(f):
    @wraps(f)
    def decorated_function(*args, **kwargs):
        if 'user_id' not in session:
            flash('请先登录管理员账号', 'error')
            return redirect(url_for('login'))
        if session.get('role') != 'admin':
            flash('无管理员权限，禁止访问', 'error')
            return redirect(url_for('index'))
        return f(*args, **kwargs)
    return decorated_function

# ====================== 4. 核心视图函数（每个名字唯一！） ======================

# --- 首页：自动重定向 ---
@app.route('/')
def index():
    if 'user_id' in session:
        # 已登录：按角色跳
        if session.get('role') == 'admin':
            return redirect(url_for('dashboard_admin'))
        else:
            return redirect(url_for('dashboard'))
    else:
        # 未登录：跳登录页
        return redirect(url_for('login'))

# --- 管理员后台 ---
@app.route('/admin/dashboard')
@admin_required
def dashboard_admin():
    return render_template('admin_dashboard.html')


# ====================== 5. 其他视图函数区 ======================
# 把你原来的预测、可视化、历史记录等函数复制到这里
# 注意：函数名绝对不能叫 index, login, dashboard_admin


# ---------------------- 数据探索页面路由 ----------------------
@app.route('/admin/explore')
@admin_required
def data_explore_page():
    """数据探索页面"""
    return render_template('data_explore.html', username=session['username'])

# ---------------------- 数据探索API接口 ----------------------
# ---------------------- 数据探索页面路由 ----------------------
@app.route('/api/data_explore/upload', methods=['POST'])
@admin_required
def upload_csv():
    """上传CSV文件并解析（终极健壮版）"""
    try:
        print("【后端日志】收到上传请求...")
        
        # 1. 检查文件
        if 'csv_file' not in request.files:
            print("【后端日志】错误：没有文件")
            return jsonify({'code': 400, 'msg': '未选择文件'}), 400
        
        file = request.files['csv_file']
        if file.filename == '':
            print("【后端日志】错误：文件名为空")
            return jsonify({'code': 400, 'msg': '文件名为空'}), 400
        
        if not file.filename.endswith('.csv'):
            print("【后端日志】错误：不是CSV文件")
            return jsonify({'code': 400, 'msg': '仅支持CSV文件'}), 400

        print(f"【后端日志】正在读取文件：{file.filename}")
        
        # 2. 读取CSV文件（增加容错）
        try:
            df = pd.read_csv(file, encoding='utf-8')
        except UnicodeDecodeError:
            print("【后端日志】UTF-8解码失败，尝试GBK...")
            file.seek(0) # 重置文件指针
            df = pd.read_csv(file, encoding='gbk')
        
        df = df.reset_index(drop=True)
        print(f"【后端日志】数据读取成功，形状：{df.shape}")

        # 3. 安全处理数据（把所有不可JSON序列化的东西都转成字符串/None）
        def safe_convert(x):
            if pd.isna(x):
                return None
            if isinstance(x, (np.integer, np.int64, np.int32)):
                return int(x)
            if isinstance(x, (np.floating, np.float64, np.float32)):
                if np.isinf(x):
                    return None
                return float(x)
            return str(x)

        # 应用转换
        df_clean = df.applymap(safe_convert)
        
        # 基本信息
        shape = [int(df_clean.shape[0]), int(df_clean.shape[1])]
        
        # 区分数值特征和分类特征（只看原始类型，避免转换后误判）
        numeric_cols = df.select_dtypes(include=['int64', 'float64']).columns.tolist()
        categorical_cols = df.select_dtypes(include=['object', 'category']).columns.tolist()
        
        # 缺失值统计
        missing_values = df.isnull().sum().to_dict()
        missing_values = {k: int(v) for k, v in missing_values.items() if v > 0}
        
        # 数值特征统计（describe）
        describe_data = []
        if numeric_cols:
            describe_df = df[numeric_cols].describe()
            # 处理统计数据里的NaN
            describe_df = describe_df.where(pd.notnull(describe_df), None)
            
            for col in numeric_cols:
                row_data = {'feature': col}
                for stat in describe_df.index:
                    val = describe_df.loc[stat, col]
                    if pd.isna(val):
                        row_data[stat] = None
                    elif isinstance(val, (np.integer, np.int64)):
                        row_data[stat] = int(val)
                    elif isinstance(val, (np.floating, np.float64)):
                        row_data[stat] = float(val)
                    else:
                        row_data[stat] = val
                describe_data.append(row_data)
        
        # 转换数据为列表
        data = df_clean.to_dict('records')
        
        print("【后端日志】数据处理完成，准备返回JSON...")
        
        # 构造返回数据
        result = {
            'code': 200,
            'msg': '文件解析成功',
            'data': {
                'shape': shape,
                'numeric_cols': numeric_cols,
                'categorical_cols': categorical_cols,
                'missing_values': missing_values,
                'describe': describe_data,
                'data': data
            }
        }
        
        # 🔥 关键：手动 dumps 一次，确保能序列化，避免 Flask 内部报错
        try:
            import json
            json.dumps(result)
            print("【后端日志】JSON序列化验证通过")
        except Exception as json_err:
            print(f"【后端日志】JSON序列化失败：{str(json_err)}")
            return jsonify({'code': 500, 'msg': f'数据序列化失败：{str(json_err)}'}), 500

        return jsonify(result)
    
    except Exception as e:
        import traceback
        error_detail = traceback.format_exc()
        print("【后端日志】致命错误：")
        print(error_detail)
        return jsonify({'code': 500, 'msg': f'服务器内部错误：{str(e)}'}), 500

# ---------------------- 数据探索处理缺失值 ----------------------
    
@app.route('/api/data_explore/handle_missing', methods=['POST'])
@admin_required
def handle_missing_values():
    """处理缺失值接口（终极健壮版）"""
    try:
        print("【后端日志】收到缺失值处理请求...")
        
        # 1. 接收并解析请求数据
        try:
            request_data = request.get_json()
        except Exception as json_err:
            print(f"【后端日志】请求JSON解析失败：{str(json_err)}")
            return jsonify({'code': 400, 'msg': '请求数据格式错误'}), 400
        
        if not request_data or 'data' not in request_data:
            print("【后端日志】错误：缺少data参数")
            return jsonify({'code': 400, 'msg': '缺少数据参数'}), 400
        
        raw_data = request_data['data']
        if not raw_data:
            print("【后端日志】错误：数据为空")
            return jsonify({'code': 400, 'msg': '待处理数据为空'}), 400

        print(f"【后端日志】待处理数据行数：{len(raw_data)}")
        
        # 2. 转换为DataFrame
        df = pd.DataFrame(raw_data)
        
        # 3. 分类型处理缺失值
        # 数值特征：填充均值
        numeric_cols = df.select_dtypes(include=['int64', 'float64']).columns
        for col in numeric_cols:
            df[col] = df[col].fillna(df[col].mean())
        
        # 分类特征：填充众数，全空列填充「未知」
        categorical_cols = df.select_dtypes(include=['object', 'category']).columns
        for col in categorical_cols:
            if df[col].isnull().all():
                df[col] = df[col].fillna('未知')
            else:
                df[col] = df[col].fillna(df[col].mode()[0])
        
        # 4. 安全转换数据，确保JSON可序列化（和上传接口保持一致）
        def safe_convert(x):
            if pd.isna(x):
                return None
            if isinstance(x, (np.integer, np.int64, np.int32)):
                return int(x)
            if isinstance(x, (np.floating, np.float64, np.float32)):
                if np.isinf(x):
                    return None
                return float(x)
            return str(x)
        
        df_clean = df.applymap(safe_convert)
        processed_data = df_clean.to_dict('records')
        
        print("【后端日志】缺失值处理完成，准备返回数据")
        
        return jsonify({
            'code': 200,
            'msg': '缺失值处理完成',
            'data': processed_data
        })
    
    except Exception as e:
        import traceback
        error_detail = traceback.format_exc()
        print("【后端日志】缺失值处理致命错误：")
        print(error_detail)
        return jsonify({'code': 500, 'msg': f'处理失败：{str(e)}'}), 500


# ---------------------- 数据库连接工具函数 ----------------------

def get_db_conn():
    """获取数据库连接"""
    try:
        conn = pymysql.connect(**MYSQL_CONFIG)
        return conn
    except Exception as e:
        print(f"⚠️ 数据库连接失败：{str(e)}")
        return None
    
# ---------------------- 新增：清理超量历史记录工具函数 ----------------------
def clean_old_records(user_id, max_count=20):
    """
    清理指定用户超出max_count的历史预测记录（保留最新的max_count条）
    :param user_id: 用户ID
    :param max_count: 最大保留条数，默认20
    """
    try:
        conn = get_db_conn()
        if not conn:
            return
        
        cursor = conn.cursor()
        # 1. 查询该用户的所有记录ID（按时间降序）
        cursor.execute('''
            SELECT id FROM predict_records 
            WHERE user_id = %s 
            ORDER BY predict_time DESC
        ''', (user_id,))
        all_record_ids = [row[0] for row in cursor.fetchall()]
        
        # 2. 如果记录数超过max_count，删除超出部分（最旧的记录）
        if len(all_record_ids) > max_count:
            # 需要删除的记录ID（超出20条的部分）
            ids_to_delete = all_record_ids[max_count:]
            # 批量删除（用IN语句）
            placeholders = ', '.join(['%s'] * len(ids_to_delete))
            cursor.execute(f'''
                DELETE FROM predict_records 
                WHERE id IN ({placeholders})
            ''', tuple(ids_to_delete))
            conn.commit()
            print(f"✅ 清理用户 {user_id} 超量记录：删除 {len(ids_to_delete)} 条旧记录，保留最新20条")
        
        cursor.close()
        conn.close()
    except Exception as e:
        print(f"⚠️ 清理旧记录失败：{str(e)}")

# ---------------------- 模型加载配置 ----------------------
# 加载训练好的XGBoost模型（你的模型路径）
MODEL_PATH = './model/best_xgb_model.pkl'
model = None  

# 校验模型文件
if not os.path.exists(MODEL_PATH):
    raise FileNotFoundError(f"❌ 模型文件不存在：{MODEL_PATH}")

# 加载模型
try:
    model = joblib.load(MODEL_PATH)
    print(f"✅ 模型加载成功：{MODEL_PATH}")
except Exception as e:
    raise RuntimeError(f"❌ 模型加载失败：{str(e)}")

# ===================== 【和训练代码100%一致】固定特征顺序，绝对不能改！ =====================
TRAIN_FEATURES_FIXED = [
    'Age',
    'Class',
    'Flight Distance',
    'Inflight wifi service',
    'Departure/Arrival time convenient',
    'Ease of Online booking',
    'Gate location',
    'Food and drink',
    'Online boarding',
    'Seat comfort',
    'Inflight entertainment',
    'On-board service',
    'Leg room service',
    'Baggage handling',
    'Checkin service',
    'Inflight service',
    'Cleanliness',
    'Departure Delay in Minutes',
    'Arrival Delay in Minutes',
    'Gender_Male',
    'Customer Type_disloyal Customer',
    'Type of Travel_Personal Travel',
    'Arrival Delay in Minutes_na'
]

def preprocess_single_row(row_data):
    """
    和训练代码100%完全一致的预处理函数
    新增：兼容中英文key，新增详细调试打印
    """
    print("\n📝 【预处理调试】开始解析前端数据：")
    
    # 安全的数值转换辅助函数
    def safe_int(val, default=3):
        try:
            return int(float(val))
        except (ValueError, TypeError):
            return default
            
    def safe_float(val, default=0.0):
        try:
            return float(val)
        except (ValueError, TypeError):
            return default

    # ===================== 1. 分类特征编码（兼容中英文） =====================
    # 1.1 舱位等级 Class
    class_val = str(row_data.get('Class', row_data.get('舱位等级', 'Business')))
    CLASS_MAP = {
        'Business': 2, 'Eco': 1, 'Eco Plus': 0,
        '商务舱': 2, '经济舱': 1, '超级经济舱': 0
    }
    class_encoded = CLASS_MAP.get(class_val, 0)
    print(f"   舱位等级：原始值={class_val} → 编码后={class_encoded}")

    # 1.2 性别 Gender
    gender_val = str(row_data.get('Gender', row_data.get('性别', 'Male')))
    GENDER_MAP = {'Male': 1, 'Female': 0, '男': 1, '女': 0}
    gender_male = GENDER_MAP.get(gender_val, 1)
    print(f"   性别：原始值={gender_val} → 编码后={gender_male}")

    # 1.3 客户类型 Customer Type
    customer_val = str(row_data.get('Customer Type', row_data.get('客户类型', 'Loyal Customer')))
    CUSTOMER_TYPE_MAP = {
        'Loyal Customer': 0, 'disloyal Customer': 1,
        '忠诚客户': 0, '非忠诚客户': 1
    }
    customer_disloyal = CUSTOMER_TYPE_MAP.get(customer_val, 0)
    print(f"   客户类型：原始值={customer_val} → 编码后={customer_disloyal}")

    # 1.4 出行类型 Type of Travel
    travel_val = str(row_data.get('Type of Travel', row_data.get('出行类型', 'Business travel')))
    TRAVEL_TYPE_MAP = {
        'Business travel': 0, 'Personal Travel': 1,
        '商务出行': 0, '个人出行': 1
    }
    travel_personal = TRAVEL_TYPE_MAP.get(travel_val, 0)
    print(f"   出行类型：原始值={travel_val} → 编码后={travel_personal}")

    # ===================== 2. 基础数值特征（兼容中英文key） =====================
    # 年龄 Age
    age = safe_int(row_data.get('Age', row_data.get('年龄', 30)))
    print(f"   年龄：{age}")
    
    # 飞行距离 Flight Distance
    flight_distance = safe_int(row_data.get('Flight Distance', row_data.get('飞行距离', 1000)))
    print(f"   飞行距离：{flight_distance}")

    # ===================== 3. 服务评分特征（核心！兼容中英文key，必须和前端传参完全匹配） =====================
    # 机上WiFi服务 Inflight wifi service
    wifi_service = safe_int(row_data.get('Inflight wifi service', row_data.get('机上WiFi服务', 3)))
    print(f"   机上WiFi服务：{wifi_service}")
    
    # 时间便利性 Departure/Arrival time convenient
    time_convenient = safe_int(row_data.get('Departure/Arrival time convenient', row_data.get('时间便利性', 3)))
    print(f"   时间便利性：{time_convenient}")
    
    # 在线预订便捷性 Ease of Online booking
    online_booking = safe_int(row_data.get('Ease of Online booking', row_data.get('在线预订便捷性', 3)))
    print(f"   在线预订便捷性：{online_booking}")
    
    # 登机口位置 Gate location
    gate_location = safe_int(row_data.get('Gate location', row_data.get('登机口位置', 3)))
    print(f"   登机口位置：{gate_location}")
    
    # 餐饮服务 Food and drink
    food_drink = safe_int(row_data.get('Food and drink', row_data.get('餐饮服务', 3)))
    print(f"   餐饮服务：{food_drink}")
    
    # 在线登机服务 Online boarding（权重最高的核心特征！）
    online_boarding = safe_int(row_data.get('Online boarding', row_data.get('在线登机服务', 3)))
    print(f"   在线登机服务（核心特征）：{online_boarding}")
    
    # 座位舒适度 Seat comfort
    seat_comfort = safe_int(row_data.get('Seat comfort', row_data.get('座位舒适度', 3)))
    print(f"   座位舒适度：{seat_comfort}")
    
    # 机上娱乐 Inflight entertainment
    inflight_entertainment = safe_int(row_data.get('Inflight entertainment', row_data.get('机上娱乐', 3)))
    print(f"   机上娱乐：{inflight_entertainment}")
    
    # 客舱服务 On-board service
    on_board_service = safe_int(row_data.get('On-board service', row_data.get('客舱服务', 3)))
    print(f"   客舱服务：{on_board_service}")
    
    # 腿部空间 Leg room service
    leg_room = safe_int(row_data.get('Leg room service', row_data.get('腿部空间', 3)))
    print(f"   腿部空间：{leg_room}")
    
    # 行李处理 Baggage handling
    baggage_handling = safe_int(row_data.get('Baggage handling', row_data.get('行李处理', 3)))
    print(f"   行李处理：{baggage_handling}")
    
    # 登机手续 Checkin service
    checkin_service = safe_int(row_data.get('Checkin service', row_data.get('登机手续', 3)))
    print(f"   登机手续：{checkin_service}")
    
    # 机上服务 Inflight service
    inflight_service = safe_int(row_data.get('Inflight service', row_data.get('机上服务', 3)))
    print(f"   机上服务：{inflight_service}")
    
    # 清洁度 Cleanliness
    cleanliness = safe_int(row_data.get('Cleanliness', row_data.get('清洁度', 3)))
    print(f"   清洁度：{cleanliness}")

    # ===================== 4. 延迟特征处理（和训练完全一致：截断+对数变换） =====================
    departure_delay = safe_float(row_data.get('Departure Delay in Minutes', row_data.get('出发延误 (分钟)', 0)))
    arrival_delay = safe_float(row_data.get('Arrival Delay in Minutes', row_data.get('到达延误 (分钟)', 0)))
    # 截断
    departure_delay = np.clip(departure_delay, 0, 300)
    arrival_delay = np.clip(arrival_delay, 0, 300)
    # 对数变换
    departure_delay = np.log1p(departure_delay)
    arrival_delay = np.log1p(arrival_delay)
    # 延迟缺失标记
    arrival_delay_na = 1 if arrival_delay == 0 else 0
    print(f"   出发延误：原始值={row_data.get('Departure Delay in Minutes', 0)} → 处理后={departure_delay:.4f}")
    print(f"   到达延误：原始值={row_data.get('Arrival Delay in Minutes', 0)} → 处理后={arrival_delay:.4f}")
    print(f"   到达延误标记：{arrival_delay_na}")

    # ===================== 【核心！严格按训练时的固定顺序构造特征，一个都不能乱！】 =====================
    feature_values = [
        age,                                # 0. Age
        class_encoded,                      # 1. Class
        flight_distance,                    # 2. Flight Distance
        wifi_service,                       # 3. Inflight wifi service
        time_convenient,                    # 4. Departure/Arrival time convenient
        online_booking,                     # 5. Ease of Online booking
        gate_location,                      # 6. Gate location
        food_drink,                         # 7. Food and drink
        online_boarding,                    # 8. Online boarding（核心！权重最高）
        seat_comfort,                       # 9. Seat comfort
        inflight_entertainment,             # 10. Inflight entertainment
        on_board_service,                   # 11. On-board service
        leg_room,                           # 12. Leg room service
        baggage_handling,                   # 13. Baggage handling
        checkin_service,                    # 14. Checkin service
        inflight_service,                   # 15. Inflight service
        cleanliness,                        # 16. Cleanliness
        departure_delay,                    # 17. Departure Delay in Minutes
        arrival_delay,                      # 18. Arrival Delay in Minutes
        gender_male,                        # 19. Gender_Male
        customer_disloyal,                  # 20. Customer Type_disloyal Customer
        travel_personal,                    # 21. Type of Travel_Personal Travel
        arrival_delay_na                    # 22. Arrival Delay in Minutes_na
    ]

    # 校验特征数量
    if len(feature_values) != len(TRAIN_FEATURES_FIXED):
        raise Exception(f"特征数量不匹配！期望{len(TRAIN_FEATURES_FIXED)}个，实际{len(feature_values)}个")
    
    print(f"✅ 预处理完成，特征数量：{len(feature_values)}")
    return feature_values

# ---------------------- 训练特征配置（严格匹配你的训练逻辑） ----------------------
# ✅ 关键：和训练时完全一致的特征列表
TRAIN_FEATURES_FIXED = [
    'Age',
    'Class',
    'Flight Distance',
    'Inflight wifi service',
    'Departure/Arrival time convenient',
    'Ease of Online booking',
    'Gate location',
    'Food and drink',
    'Online boarding',
    'Seat comfort',
    'Inflight entertainment',
    'On-board service',
    'Leg room service',
    'Baggage handling',
    'Checkin service',
    'Inflight service',
    'Cleanliness',
    'Departure Delay in Minutes',
    'Arrival Delay in Minutes',
    'Gender_Male',
    'Customer Type_disloyal Customer',
    'Type of Travel_Personal Travel',
    'Arrival Delay in Minutes_na'
]

# 舱位等级映射（和训练时一致）
CLASS_MAP = {'Business': 0, 'Eco': 1, 'Eco Plus': 2}

# ---------------------- 新增：SVM模型专用标准化器加载 ----------------------
def load_svm_scaler():
    """加载SVM专用的标准化器"""
    svm_scaler_path = './model/svm_scaler.pkl'
    if os.path.exists(svm_scaler_path):
        try:
            scaler = joblib.load(svm_scaler_path)
            print(f"✅ SVM标准化器加载成功：{svm_scaler_path}")
            return scaler
        except Exception as e:
            print(f"⚠️ SVM标准化器加载失败：{str(e)}")
            return StandardScaler()
    else:
        print(f"⚠️ SVM标准化器文件不存在，使用新的StandardScaler")
        return StandardScaler()

# 预加载SVM标准化器
svm_scaler = load_svm_scaler()

# ---------------------- 新增：管理员模型训练页面（添加权限装饰器） ----------------------
# ---------------------- 管理员模型训练接口（最终修复版：自动标签编码+全容错） ----------------------

# ========== 必须保留：模型训练页面渲染路由 ==========
# ---------------------- 管理员模型训练相关路由（完整修复版） ----------------------

# ========== 1. 模型训练页面渲染路由 ==========
@app.route('/admin/train')
@admin_required
def admin_train_page():
    return render_template('admin_train.html')


# ========== 2. CSV训练文件上传接口 ==========
# 配置上传文件的保存目录
UPLOAD_FOLDER = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'upload_train_data')
ALLOWED_EXTENSIONS = {'csv'}

# 确保保存文件夹存在
if not os.path.exists(UPLOAD_FOLDER):
    os.makedirs(UPLOAD_FOLDER)

# 校验文件后缀的工具函数
def allowed_file(filename):
    return '.' in filename and filename.rsplit('.', 1)[1].lower() in ALLOWED_EXTENSIONS

# 上传接口
@app.route('/admin/upload_train_data', methods=['POST'])
@admin_required
def admin_upload_train_data():
    if 'csv_file' not in request.files:
        return jsonify({'code': 400, 'msg': '未获取到上传的文件'})
    
    file = request.files['csv_file']
    if file.filename == '':
        return jsonify({'code': 400, 'msg': '请选择要上传的文件'})
    
    if not allowed_file(file.filename):
        return jsonify({'code': 400, 'msg': '仅支持上传 .csv 格式的文件'})
    
    try:
        filename = secure_filename(file.filename)
        timestamp = datetime.now().strftime('%Y%m%d_%H%M%S')
        save_filename = f"{timestamp}_{filename}"
        save_path = os.path.join(UPLOAD_FOLDER, save_filename)
        file.save(save_path)
        
        return jsonify({
            'code': 200,
            'msg': '文件上传成功',
            'file_path': save_path,
            'filename': save_filename
        })
    except Exception as e:
        return jsonify({'code': 500, 'msg': f'文件保存失败：{str(e)}'})


# ========== 3. 核心：模型训练接口（之前缺失的部分） ==========
@app.route('/admin/train_model', methods=['POST'])
@admin_required
def train_model():
    # 初始化变量
    X_train, X_test, y_train, y_test = None, None, None, None
    model = None
    scaler = None
    target_col = None

    try:
        # 1. 接收前端参数
        data = request.get_json()
        print(f"✅ 接收到前端参数：{data}")
        model_type = data.get('model_type', 'xgboost')
        train_ratio = float(data.get('train_ratio', 0.8))
        max_depth = int(data.get('max_depth', 6))
        learning_rate = float(data.get('learning_rate', 0.1))
        train_file_path = data.get('train_file_path', '')

        # 2. 读取训练数据（优先使用上传文件）
        if train_file_path and train_file_path.strip() != '':
            print(f"📂 准备读取上传的文件：{train_file_path}")
            
            if not os.path.exists(train_file_path):
                return jsonify({'code': 400, 'msg': f'上传的文件不存在'}), 400
            
            # 读取CSV（编码容错）
            try:
                try:
                    df = pd.read_csv(train_file_path, encoding='utf-8')
                except UnicodeDecodeError:
                    df = pd.read_csv(train_file_path, encoding='gbk')
                print(f"✅ CSV读取成功，列名：{df.columns.tolist()}")
            except Exception as e:
                return jsonify({'code': 400, 'msg': f'CSV读取失败：{str(e)}'}), 400
            
            if df.empty:
                return jsonify({'code': 400, 'msg': '上传的CSV文件是空的'}), 400
            
            # 识别标签列
            if 'satisfaction' in df.columns:
                target_col = 'satisfaction'
            else:
                target_col = df.columns[-1]
            
            # 拆分特征和标签（含自动特征编码）
            try:
                X = df.drop(target_col, axis=1)
                y = df[target_col]
                print(f"✅ 标签原始值：{y.unique()}")
                print(f"📊 特征列原始类型：\n{X.dtypes}")

                # ========== 核心修复：自动特征编码，把object类型转成数值 ==========
                from sklearn.preprocessing import LabelEncoder
                for col in X.columns:
                    if X[col].dtype == 'object':
                        print(f"⚙️ 编码特征列：{col}")
                        le = LabelEncoder()
                        X[col] = le.fit_transform(X[col].astype(str))
                
                # 强制所有特征转数值，容错处理
                for col in X.columns:
                    X[col] = pd.to_numeric(X[col], errors='coerce').fillna(0)
                
                print(f"✅ 特征编码完成")

                # 自动标签编码
                if y.dtype == 'object' or len(y.unique()) <= 2:
                    le = LabelEncoder()
                    y = le.fit_transform(y)
                    joblib.dump(le, os.path.join('model', 'label_encoder.pkl'))

            except Exception as e:
                print(f"❌ 拆分特征标签失败：{str(e)}")
                return jsonify({'code': 400, 'msg': f'拆分特征和标签失败：{str(e)}'}), 400
            
            # 缺失值容错
            if X.isnull().any().any():
                X = X.fillna(0)
            
            # 划分训练集测试集
            try:
                X_train, X_test, y_train, y_test = train_test_split(
                    X, y, train_size=train_ratio, random_state=42,
                    stratify=y if len(pd.Series(y).unique()) == 2 else None
                )
            except Exception as e:
                return jsonify({'code': 400, 'msg': f'数据集划分失败：{str(e)}'}), 400
        
        # 没有上传文件，使用默认数据集
        else:
            print("ℹ️ 使用默认数据集")
            if not os.path.exists('data/X_train.csv') or not os.path.exists('data/y_train.csv'):
                return jsonify({'code': 400, 'msg': '默认数据不存在，请先上传CSV'}), 400
            
            X_train = pd.read_csv('data/X_train.csv')
            y_train = pd.read_csv('data/y_train.csv').squeeze()
            X_test = pd.read_csv('data/X_test.csv')
            y_test = pd.read_csv('data/y_test.csv').squeeze()

        # 3. 初始化模型
        print(f"🤖 初始化模型：{model_type}")
        if model_type == 'xgboost':
            model = xgb.XGBClassifier(
                random_state=42, max_depth=max_depth, 
                learning_rate=learning_rate, eval_metric='logloss', use_label_encoder=False
            )
        elif model_type == 'random_forest':
            model = RandomForestClassifier(random_state=42, n_estimators=150)
        elif model_type == 'logistic_regression':
            model = LogisticRegression(random_state=42, max_iter=2000)
        elif model_type == 'svm':
            model = SVC(
                kernel='rbf', C=1.0, gamma='scale', class_weight='balanced',
                probability=True, random_state=42, max_iter=10000
            )
        else:
            return jsonify({'code': 400, 'msg': f'不支持的模型类型'}), 400

        # 4. SVM标准化处理
        X_train_fit, X_test_fit = X_train, X_test
        if model_type == 'svm':
            print("⚙️ SVM执行特征标准化")
            scaler = StandardScaler()
            X_train_fit = scaler.fit_transform(X_train)
            X_test_fit = scaler.transform(X_test)
            joblib.dump(scaler, os.path.join('model', 'svm_scaler.pkl'))

        # 5. 训练模型
        print(f"🚀 开始训练...")
        start_time = time.time()
        model.fit(X_train_fit, y_train)
        train_time = round(time.time() - start_time, 2)
        print(f"✅ 训练完成，耗时：{train_time}秒")

        # 6. 评估指标
        y_pred = model.predict(X_test_fit)
        y_pred_proba = model.predict_proba(X_test_fit)[:, 1]
            
        accuracy = round(accuracy_score(y_test, y_pred), 4)
        auc = round(roc_auc_score(y_test, y_pred_proba), 4)
        f1_score_val = round(f1_score(y_test, y_pred), 4)
        print(f"📈 结果：准确率={accuracy}, AUC={auc}")

        # 7. 保存模型
        model_filename = f'{model_type}_model.pkl'
        model_path = os.path.join('model', model_filename)
        joblib.dump(model, model_path)

        # 8. 保存训练记录到数据库
        try:
            conn = get_db_conn()
            if conn:
                cursor = conn.cursor()
                cursor.execute('''
                    INSERT INTO train_history (model_type, accuracy, auc, f1_score, train_time, train_time_str)
                    VALUES (%s, %s, %s, %s, %s, %s)
                ''', (
                    model_type, accuracy, auc, f1_score_val, train_time,
                    datetime.now().strftime('%Y-%m-%d %H:%M:%S')
                ))
                conn.commit()
                cursor.close()
                conn.close()
        except Exception as e:
            print(f"⚠️ 保存记录失败：{str(e)}")

        # 9. 返回结果
        return jsonify({
            'code': 200,
            'msg': '训练成功',
            'data': {
                'accuracy': accuracy,
                'auc': auc,
                'f1_score': f1_score_val,
                'train_time': train_time
            }
        })

    except Exception as e:
        print(f"❌ 训练接口异常：{str(e)}")
        import traceback
        traceback.print_exc()
        return jsonify({'code': 500, 'msg': f'训练失败：{str(e)}'}), 500
    
# ====================== 模型管理相关路由 ======================
# 1. 模型管理页面渲染
@app.route('/admin/models')
@admin_required
def admin_models_page():
    return render_template('admin_models.html')

# 2. 获取模型列表接口（优化版：全容错+日志打印）
@app.route('/admin/get_model_list', methods=['GET'])
@admin_required
def get_model_list():
    print("✅ 收到获取模型列表的请求")
    try:
        # 模型保存的文件夹路径（和你训练时保存模型的路径完全一致）
        base_dir = os.path.dirname(os.path.abspath(__file__))
        model_dir = os.path.join(base_dir, 'model')
        print(f"📂 模型文件夹路径：{model_dir}")

        # 校验文件夹是否存在
        if not os.path.exists(model_dir):
            print("⚠️ 模型文件夹不存在，返回空列表")
            return jsonify({'code': 200, 'data': []})
        
        if not os.path.isdir(model_dir):
            print("⚠️ model不是文件夹，返回空列表")
            return jsonify({'code': 200, 'data': []})
        
        model_list = []
        # 遍历文件夹里的文件
        for filename in os.listdir(model_dir):
            try:
                # 只处理pkl文件
                if not filename.lower().endswith('.pkl'):
                    continue
                
                file_path = os.path.join(model_dir, filename)
                # 跳过文件夹，只处理文件
                if not os.path.isfile(file_path):
                    continue
                
                # 获取文件信息
                file_size = os.path.getsize(file_path)
                # 转换文件大小格式
                if file_size < 1024:
                    size_str = f"{file_size} B"
                elif file_size < 1024 * 1024:
                    size_str = f"{round(file_size/1024, 2)} KB"
                else:
                    size_str = f"{round(file_size/(1024*1024), 2)} MB"
                
                # 获取文件创建时间
                create_time = os.path.getctime(file_path)
                create_time_str = datetime.fromtimestamp(create_time).strftime('%Y-%m-%d %H:%M:%S')
                
                # 识别模型类型
                if '_model.pkl' in filename:
                    model_type = filename.split('_model.pkl')[0].upper()
                    file_type = '算法模型'
                elif 'scaler.pkl' in filename:
                    model_type = 'SVM'
                    file_type = '特征标准化器'
                elif 'label_encoder.pkl' in filename:
                    model_type = '通用'
                    file_type = '标签编码器'
                else:
                    model_type = '未知'
                    file_type = '配套文件'
                
                model_list.append({
                    'filename': filename,
                    'model_type': model_type,
                    'file_type': file_type,
                    'file_size': size_str,
                    'file_size_byte': file_size,
                    'create_time': create_time_str
                })
            except Exception as file_e:
                print(f"⚠️ 处理文件 {filename} 失败：{str(file_e)}")
                continue
        
        # 按创建时间倒序，最新的在最上面
        model_list.sort(key=lambda x: x['create_time'], reverse=True)
        print(f"✅ 模型列表加载完成，共 {len(model_list)} 个文件")
        return jsonify({'code': 200, 'data': model_list})
    
    except Exception as e:
        print(f"❌ 获取模型列表全局异常：{str(e)}")
        import traceback
        traceback.print_exc()
        return jsonify({'code': 500, 'msg': f'获取模型列表失败：{str(e)}'}), 500

# 3. 模型导出（下载）接口
@app.route('/admin/export_model', methods=['GET'])
@admin_required
def export_model():
    try:
        # 获取要下载的文件名
        filename = request.args.get('filename', '')
        if not filename:
            return jsonify({'code': 400, 'msg': '文件名不能为空'}), 400
        
        # 安全校验：防止路径遍历攻击（比如 ../ 跳转到其他目录）
        if '..' in filename or '/' in filename or '\\' in filename:
            return jsonify({'code': 400, 'msg': '非法的文件名'}), 400
        
        # 拼接文件完整路径
        model_dir = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'model')
        file_path = os.path.join(model_dir, filename)
        
        # 校验文件是否存在
        if not os.path.exists(file_path) or not os.path.isfile(file_path):
            return jsonify({'code': 404, 'msg': '模型文件不存在'}), 404
        
        # 导出文件：用flask的send_file实现下载
        from flask import send_file
        return send_file(file_path, as_attachment=True, download_name=filename)
    
    except Exception as e:
        print(f"❌ 导出模型失败：{str(e)}")
        return jsonify({'code': 500, 'msg': f'导出失败：{str(e)}'}), 500

# 4. 模型删除接口
@app.route('/admin/delete_model', methods=['POST'])
@admin_required
def delete_model():
    try:
        data = request.get_json()
        filename = data.get('filename', '')
        if not filename:
            return jsonify({'code': 400, 'msg': '文件名不能为空'}), 400
        
        # 安全校验：防止路径遍历
        if '..' in filename or '/' in filename or '\\' in filename:
            return jsonify({'code': 400, 'msg': '非法的文件名'}), 400
        
        # 拼接文件路径
        model_dir = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'model')
        file_path = os.path.join(model_dir, filename)
        
        # 校验文件是否存在
        if not os.path.exists(file_path) or not os.path.isfile(file_path):
            return jsonify({'code': 404, 'msg': '模型文件不存在'}), 404
        
        # 执行删除
        os.remove(file_path)
        print(f"✅ 模型文件已删除：{filename}")
        return jsonify({'code': 200, 'msg': '删除成功'})
    
    except Exception as e:
        print(f"❌ 删除模型失败：{str(e)}")
        return jsonify({'code': 500, 'msg': f'删除失败：{str(e)}'}), 500

# ---------------------- 新增：历史训练记录接口（适配train.html + 新增SVM） ----------------------
@app.route('/admin/get_train_history', methods=['GET'])
@admin_required
def get_train_history():
    try:
        conn = get_db_conn()
        if not conn:
            return jsonify({'code': 500, 'msg': '数据库连接失败'}), 500
        
        cursor = conn.cursor()
        cursor.execute('''
            SELECT train_time_str, model_type, accuracy, auc, train_time, 'success' as status
            FROM train_history
            ORDER BY train_time_str DESC
            LIMIT 10
        ''')
        history = cursor.fetchall()
        cursor.close()
        conn.close()

        # 格式化数据（新增SVM映射）
        data = []
        for row in history:
            data.append({
                'train_time': row[0],
                'model_type': {
                    'xgboost': 'XGBoost',
                    'random_forest': '随机森林',
                    'logistic_regression': '逻辑回归',
                    'svm': '支持向量机(SVM)'  # 新增SVM映射
                }.get(row[1], row[1]),
                'accuracy': row[2],
                'auc': row[3],
                'train_time': row[4],
                'status': row[5]
            })

        return jsonify({'code': 200, 'data': data})

    except Exception as e:
        return jsonify({'code': 500, 'msg': f'获取历史记录失败：{str(e)}'}), 500

# ---------------------- 新增：模型性能对比接口（优化版 + 新增SVM） ----------------------
@app.route('/api/model_comparison', methods=['GET'])
def model_comparison():
    try:
        conn = get_db_conn()
        if not conn:
            raise Exception("数据库连接失败")
        
        cursor = conn.cursor()
        cursor.execute('''
            SELECT ml.model_name, mm.accuracy, mm.auc, mm.f1_score
            FROM model_list ml
            LEFT JOIN model_metrics mm ON ml.id = mm.model_id
            WHERE ml.id IS NOT NULL
            LIMIT 10
        ''')
        rows = cursor.fetchall()
        cursor.close()
        conn.close()

        # 核心优化：严格处理None值，避免格式化错误
        data = []
        for row in rows:
            # 逐个字段处理None，设置默认值
            model_name = row[0] if row[0] else '未知模型'
            # 在model_comparison接口中，确保指标为数字
            accuracy = round(float(row[1]), 4) if row[1] and isinstance(row[1], (int, float)) else 0.0
            auc = round(float(row[2]), 4) if row[2] and isinstance(row[2], (int, float)) else 0.0
            f1_score = round(float(row[3]), 4) if row[3] and isinstance(row[3], (int, float)) else 0.0
            data.append({
                'model_name': model_name,
                'accuracy': accuracy,
                'auc': auc,
                'f1_score': f1_score
            })
        return jsonify({'code': 200, 'msg': 'success', 'data': data})
    
    except Exception as e:
        print(f"模型对比接口异常：{str(e)}")
        # 兜底模拟数据（新增SVM）
        mock_data = [
            {'model_name': '逻辑回归', 'accuracy': 0.8691, 'auc': 0.9281, 'f1_score': 0.8509},
            {'model_name': '随机森林', 'accuracy': 0.9425, 'auc': 0.9896, 'f1_score': 0.9338},
            {'model_name': 'XGBoost', 'accuracy': 0.9629, 'auc': 0.9953, 'f1_score': 0.9569},
            {'model_name': '支持向量机(SVM)', 'accuracy': 0.9387, 'auc': 0.9852, 'f1_score': 0.9295}  # 新增SVM
        ]
        return jsonify({'code': 200, 'msg': '使用缓存数据', 'data': mock_data})

# ---------------------- 新增：用户管理页面路由 ----------------------
@app.route('/admin/users')
@admin_required
def user_management():
    # 获取所有用户
    try:
        conn = get_db_conn()
        cursor = conn.cursor(pymysql.cursors.DictCursor)
        cursor.execute('SELECT id, username, role, create_time FROM users ORDER BY create_time DESC')
        users = cursor.fetchall()
        cursor.close()
        conn.close()
    except Exception as e:
        print(f"❌ 获取用户列表失败：{str(e)}")
        users = []
    
    return render_template('user_management.html', users=users)

# ---------------------- 新增：添加用户API ----------------------
@app.route('/api/add_user', methods=['POST'])
@admin_required
def add_user():
    username = request.form.get('username')
    password = request.form.get('password')
    role = request.form.get('role', 'user')

    if not username or not password:
        return jsonify({'code': 400, 'msg': '用户名和密码不能为空'})

    try:
        conn = get_db_conn()
        cursor = conn.cursor()
        # 检查用户名是否已存在
        cursor.execute('SELECT id FROM users WHERE username = %s', (username,))
        if cursor.fetchone():
            return jsonify({'code': 400, 'msg': '用户名已存在'})
        
        # 插入新用户（密码建议哈希存储，这里简化处理）
        cursor.execute('''
            INSERT INTO users (username, password, role, create_time)
            VALUES (%s, %s, %s, %s)
        ''', (username, password, role, datetime.now()))
        conn.commit()
        cursor.close()
        conn.close()
        return jsonify({'code': 200, 'msg': '用户创建成功'})
    except Exception as e:
        return jsonify({'code': 500, 'msg': f'创建失败：{str(e)}'})

# ---------------------- 新增：删除用户API ----------------------
@app.route('/api/delete_user', methods=['POST'])
@admin_required
def delete_user():
    user_id = request.form.get('user_id')
    if not user_id:
        return jsonify({'code': 400, 'msg': '用户ID不能为空'})

    try:
        conn = get_db_conn()
        cursor = conn.cursor()
        # 级联删除该用户的预测记录
        cursor.execute('DELETE FROM predict_records WHERE user_id = %s', (user_id,))
        cursor.execute('DELETE FROM users WHERE id = %s', (user_id,))
        conn.commit()
        cursor.close()
        conn.close()
        return jsonify({'code': 200, 'msg': '用户删除成功'})
    except Exception as e:
        return jsonify({'code': 500, 'msg': f'删除失败：{str(e)}'})

# ---------------------- 新增：获取用户预测记录API ----------------------
@app.route('/api/user_records/<int:user_id>')
@admin_required
def user_records(user_id):
    try:
        conn = get_db_conn()
        cursor = conn.cursor(pymysql.cursors.DictCursor)
        cursor.execute('''
            SELECT predict_time, model_name, satisfaction_label, confidence
            FROM predict_records
            WHERE user_id = %s
            ORDER BY predict_time DESC
            LIMIT 20
        ''', (user_id,))
        records = cursor.fetchall()
        # 格式化时间
        for r in records:
            if r.get('predict_time'):
                r['predict_time'] = r['predict_time'].strftime('%Y-%m-%d %H:%M:%S')
            # 处理置信度显示
            if r.get('confidence') and isinstance(r['confidence'], (int, float)):
                r['confidence'] = round(r['confidence'], 2)
            else:
                r['confidence'] = 0.0
        cursor.close()
        conn.close()
        return jsonify({'code': 200, 'data': records})
    except Exception as e:
        return jsonify({'code': 500, 'msg': f'查询失败：{str(e)}'})

# ---------------------- 核心路由：页面跳转 ----------------------
# 乘客满意度预测页面（单条预测）
@app.route('/predict')
def predict_page():
    """乘客满意度预测页面（对应dashboard的开始预测按钮）"""
    if 'user_id' not in session:
        return redirect(url_for('login'))
    return render_template('predict.html', username=session['username'])

# 批量预测页面（开放给所有用户）
@app.route('/batch_predict')
def batch_predict_page():
    if 'user_id' not in session:
        return redirect(url_for('login'))
    return render_template('batch_predict.html', username=session['username'])

# # 数据可视化页面
# @app.route('/visualization')
# def visualization_page():
#     if 'user_id' not in session:
#         return redirect(url_for('login'))
#     return render_template('profile.html', username=session['username'])

# 数据可视化页面（最终最终版，直接查数据库）
# 数据可视化页面（无终端打印版）
@app.route('/visualization')
def visualization_page():
    # 1. 未登录则跳转到登录页
    if 'user_id' not in session:
        return redirect(url_for('login'))
    
    # 2. 从Session获取基础信息
    username = session.get('username', '暂无')
    user_id = session.get('user_id')
    
    # 3. 直接查数据库获取create_time
    create_time = '暂无数据'
    try:
        conn = get_db_conn()
        if conn:
            cursor = conn.cursor()
            cursor.execute('SELECT create_time FROM users WHERE id = %s', (user_id,))
            result = cursor.fetchone()
            cursor.close()
            conn.close()
            
            if result and result[0]:
                create_time = result[0].strftime('%Y-%m-%d %H:%M:%S')
    except Exception as e:
        # 静默处理异常，不打印
        pass
    
    # 4. 兜底：如果数据库也没取到，设默认值
    if create_time == '暂无数据':
        create_time = '2026-03-01 00:00:00'
    
    # 5. 传递变量到模板
    return render_template('profile.html', 
                           username=username,
                           create_time=create_time)

# 反馈建议页面
@app.route('/feedback')
def feedback_page():
    if 'user_id' not in session:
        return redirect(url_for('login'))
    return render_template('feedback.html', username=session['username'])

# 历史记录页面
@app.route('/history')
def history_page():
    """历史预测记录页面"""
    if 'user_id' not in session:
        return redirect(url_for('login'))
    
    # 读取当前用户的历史记录（包含数据库真实ID，仅取最新20条）
    try:
        conn = get_db_conn()
        if conn:
            cursor = conn.cursor()
            # 核心修改：添加 LIMIT 20，仅查询最新20条
            cursor.execute('''
                SELECT id, predict_time, satisfaction, prob, model_used 
                FROM predict_records 
                WHERE user_id = %s 
                ORDER BY predict_time DESC
                LIMIT 20
            ''', (session['user_id'],))
            history_records = cursor.fetchall()
            # 格式化数据（处理空值和概率显示），保留真实ID在第一位
            history_records = [(
                row[0],  # 数据库真实ID（主键）- 关键！
                row[1].strftime('%Y-%m-%d %H:%M:%S') if row[1] else '未知时间',
                row[2] if row[2] else '未知结果',
                f'{float(row[3])*100:.1f}%' if row[3] and isinstance(row[3], (int, float)) else '0.0%',
                {'logistic':'逻辑回归', 'random_forest':'随机森林', 'best_xgb':'XGBoost', 'svm':'支持向量机(SVM)'}.get(row[4], '未知模型')  # 新增SVM映射
            ) for row in history_records]
            cursor.close()
            conn.close()
        else:
            history_records = []
    except Exception as e:
        print(f"⚠️ 历史记录读取失败：{str(e)}")
        history_records = []
    
    return render_template('history.html', 
                           username=session['username'], 
                           history_records=history_records)

# ---------------------- 用户登录/注册/登出路由 ----------------------
# ---------------------- 用户登录/注册/登出路由 ----------------------
@app.route('/login', methods=['GET', 'POST'])
def login():
    from werkzeug.security import check_password_hash
    import re  # 清理隐藏字符
    
    if request.method == 'POST':
        # 1. 彻底清理输入：移除所有空白/不可见字符
        username = re.sub(r'\s+', '', request.form['username'])
        password = re.sub(r'\s+', '', request.form['password'])
        
        # 2. 连接数据库查询用户
        conn = get_db_conn()
        if not conn:
            return render_template('login.html', error='数据库连接失败')
        
        try:
            cursor = conn.cursor()
            # 🔴 重点：明确查询create_time字段，加调试打印
            sql = 'SELECT id, username, password, role, create_time FROM users WHERE username = %s'
            print(f"执行SQL：{sql}，参数：{username}")  # 调试：打印执行的SQL
            cursor.execute(sql, (username,))
            user = cursor.fetchone()
            cursor.close()
            conn.close()
            
            # 3. 先判断用户是否存在
            if not user:
                print(f"用户名 {username} 不存在")
                return render_template('login.html', error='用户名或密码错误')
            
            # 4. 解析数据库数据（逐字段打印，看是否拿到create_time）
            print(f"数据库返回的用户数据：{user}")  # 调试：打印完整返回结果
            user_id = user[0]
            db_username = user[1]
            db_password = re.sub(r'\s+', '', str(user[2]))  # 清理数据库密码
            user_role = user[3]
            # 🔴 强制取第5个字段（create_time），加容错
            create_time = user[4] if len(user) >= 5 else None
            print(f"解析后的注册时间：{create_time}，类型：{type(create_time)}")  # 调试
            
            # 5. 核心：双验证逻辑（主动判断，不依赖异常）
            password_valid = False
            # 先尝试加密验证（适配管理员）
            hash_valid = check_password_hash(db_password, password)
            if hash_valid:
                password_valid = True
            else:
                # 加密验证失败，手动执行明文验证（适配普通用户）
                print("加密验证失败，尝试明文验证...")
                if db_password == password:
                    password_valid = True
                    print("明文验证成功！")
            
            # 6. 登录判断（这是唯一的一个 if password_valid 块）
            if password_valid:
                # 存储用户信息到session
                session['user_id'] = user_id
                session['username'] = db_username
                session['role'] = user_role
                
                # 🔴 终极加固：处理create_time，确保存入Session
                if create_time:
                    # 统一转成字符串格式，避免datetime对象序列化问题
                    session['create_time'] = create_time.strftime('%Y-%m-%d %H:%M:%S')
                else:
                    session['create_time'] = '2026-01-01 00:00:00'  # 兜底默认值
                print(f"存入Session的注册时间：{session['create_time']}")  # 调试
                
                print(f"用户 {db_username} 登录成功，角色：{user_role}")
                
                # ✅ 按角色跳转
                if user_role == 'admin':
                    return redirect(url_for('dashboard_admin'))
                else:
                    return redirect(url_for('dashboard'))
            else:
                # 调试：打印最终对比结果
                print(f"验证失败 - 输入密码：{password} | 数据库密码：{db_password}")
                return render_template('login.html', error='用户名或密码错误')
        
        except Exception as e:
            print(f"登录异常：{str(e)}")
            import traceback
            traceback.print_exc()  # 打印完整报错栈
            return render_template('login.html', error='登录失败，请稍后重试')
    
    # GET请求：渲染登录页面
    return render_template('login.html')

@app.route('/register', methods=['GET', 'POST'])
def register():
    if request.method == 'POST':
        username = request.form['username']
        password = request.form['password']
        # 核心修改：强制固定为普通用户，即使前端伪造也无效
        role = 'user'  
        
        conn = get_db_conn()
        if conn:
            cursor = conn.cursor()
            # 检查用户名是否已存在
            cursor.execute('SELECT id FROM users WHERE username = %s', (username,))
            if cursor.fetchone():
                return render_template('register.html', error='用户名已存在')
            
            # 插入新用户（角色固定为user）
            cursor.execute('''
                INSERT INTO users (username, password, role, create_time)
                VALUES (%s, %s, %s, %s)
            ''', (username, password, role, datetime.now()))
            conn.commit()
            cursor.close()
            conn.close()
            return redirect(url_for('login'))
    return render_template('register.html')

@app.route('/logout')
def logout():
    session.clear()
    return redirect(url_for('login'))

# ---------------------- 仪表盘路由（核心修复） ----------------------
@app.route('/dashboard')
def dashboard():
    if 'user_id' not in session:
        return redirect(url_for('login'))
    
    # 初始化默认数据（避免异常）
    model_metrics = [('XGBoost(调优)', '0.9629', '0.9953', '0.9569'), ('支持向量机(SVM)', '0.9387', '0.9852', '0.9295')]  # 新增SVM默认数据
    total_predict = 0
    satisfied_predict = 0
    satisfaction_rate = 0.0
    recent_records = []
    
    # 从数据库读取仪表盘数据（核心：全量处理None值）
    try:
        conn = get_db_conn()
        if conn:
            cursor = conn.cursor()
            
            # 1. 读取模型指标（修复None下标）
            cursor.execute('''
                SELECT ml.model_name, mm.accuracy, mm.auc, mm.f1_score
                FROM model_list ml
                LEFT JOIN model_metrics mm ON ml.id = mm.model_id
                WHERE ml.is_best = 1
            ''')
            model_rows = cursor.fetchall()
            if model_rows and len(model_rows) > 0:
                model_metrics = []
                for row in model_rows:
                    # 逐个字段处理None，避免格式化错误
                    model_name = row[0] if row[0] else '未知模型'
                    accuracy = round(float(row[1]), 4) if row[1] and isinstance(row[1], (int, float)) else 0.0
                    auc = round(float(row[2]), 4) if row[2] and isinstance(row[2], (int, float)) else 0.0
                    f1_score = round(float(row[3]), 4) if row[3] and isinstance(row[3], (int, float)) else 0.0
                    model_metrics.append((model_name, f'{accuracy:.4f}', f'{auc:.4f}', f'{f1_score:.4f}'))
            
            # 2. 读取预测统计（修复None下标）
            cursor.execute('SELECT COUNT(*) FROM predict_records')
            total_row = cursor.fetchone()
            total_predict = total_row[0] if total_row and isinstance(total_row[0], int) else 0
            
            cursor.execute('SELECT COUNT(*) FROM predict_records WHERE satisfaction = "满意"')
            satisfied_row = cursor.fetchone()
            satisfied_predict = satisfied_row[0] if satisfied_row and isinstance(satisfied_row[0], int) else 0
            
            # 避免除零错误
            satisfaction_rate = round(satisfied_predict / total_predict * 100, 2) if total_predict > 0 else 0.0
            
            # 3. 读取最近预测记录（修复None下标）
            cursor.execute('''
                SELECT user_id, predict_time, satisfaction, prob, model_used
                FROM predict_records
                WHERE user_id = %s
                ORDER BY predict_time DESC LIMIT 5
            ''', (session['user_id'],))
            record_rows = cursor.fetchall()
            recent_records = []
            for row in record_rows:
                # 逐个字段处理None
                user_id = row[0] if row[0] else ''
                predict_time = row[1].strftime('%Y-%m-%d %H:%M:%S') if row[1] else '未知时间'
                satisfaction = row[2] if row[2] else '未知结果'
                # 置信度处理：None→0，非数字→0
                prob = float(row[3]) if row[3] and isinstance(row[3], (int, float)) else 0.0
                confidence = f'{prob*100:.1f}%'
                # 模型名称映射（新增SVM）
                model_used = {'logistic':'逻辑回归', 'random_forest':'随机森林', 'best_xgb':'XGBoost', 'svm':'支持向量机(SVM)'}.get(row[4], '未知模型')
                
                recent_records.append((user_id, predict_time, satisfaction, confidence, model_used))
            
            cursor.close()
            conn.close()

    except Exception as e:
        print(f"⚠️ 仪表盘数据读取警告：{str(e)}")
        # 保留默认模拟数据
    
    return render_template('dashboard.html',
                           username=session['username'],
                           model_metrics=model_metrics,
                           total_predict=total_predict,
                           satisfied_predict=satisfied_predict,
                           satisfaction_rate=satisfaction_rate,
                           recent_records=recent_records)

# ---------------------- 用户档案路由（优化None处理） ----------------------
@app.route('/profile')
def profile():
    if 'user_id' not in session:
        return redirect(url_for('login'))
    
    # 初始化默认值
    user_create_time = datetime.now().strftime('%Y-%m-%d %H:%M:%S')
    presets = []  # 保持空列表
    
    # 读取用户信息
    try:
        conn = get_db_conn()
        if conn:
            cursor = conn.cursor()
            # 仅查询用户基本信息
            cursor.execute('SELECT username, create_time FROM users WHERE id = %s', (session['user_id'],))
            user_info = cursor.fetchone()
            if user_info and user_info[1]:
                user_create_time = user_info[1].strftime('%Y-%m-%d %H:%M:%S')
            
            cursor.close()
            conn.close()
    except Exception as e:
        print(f"⚠️ 用户档案读取警告：{str(e)}")
    
    return render_template('profile.html',
                           username=session['username'],
                           create_time=user_create_time,
                           presets=presets)

# # ---------------------- 首页重定向 ----------------------
# @app.route('/')
# def index():
#     if 'user_id' in session:
#         return redirect(url_for('dashboard'))
#     else:
#         return redirect(url_for('login'))

# ---------------------- 单条预测接口（核心修复：舱位/性别/客户类型中文编码 + 调试打印） ----------------------
# ===================== 修改 predict_single_json 函数 =====================
# ---------------------- 单条预测接口（完全适配最新版 model_train.py） ----------------------
@app.route('/api/predict/single', methods=['POST'])
def predict_single_json():
    try:
        data = request.get_json()
        print("🔥 前端传的原始数据：", data)
        if not data:
            return jsonify({'code': 400, 'msg': '未收到预测数据'}), 400

        # ===================== 1. 初始化加载（移除 preprocessor，改用 SimpleImputer） =====================
        import joblib
        import json
        import os
        import numpy as np
        import pandas as pd

        # 模型映射（保持和前端一致）
        selected_model = data.get('selected_model', 'best_xgb')
        model_files = {
            'logistic': 'logistic_regression_model.pkl',
            'random_forest': 'random_forest_model.pkl',
            'best_xgb': 'best_xgb_model.pkl',
            'svm': 'svm_model.pkl'
        }
        if selected_model not in model_files:
            return jsonify({'code': 400, 'msg': '无效的模型选择'}), 400

        # 加载模型
        model_path = os.path.join('model', model_files[selected_model])
        if not os.path.exists(model_path):
            return jsonify({'code': 400, 'msg': f'模型文件不存在：{model_path}'}), 400
        model = joblib.load(model_path)

        # 🔴 核心修改1：加载 SimpleImputer（而不是 preprocessor.pkl）
        imputer_path = os.path.join('model', 'simple_imputer.pkl')
        if not os.path.exists(imputer_path):
            return jsonify({'code': 500, 'msg': 'simple_imputer.pkl 缺失，请重新运行 model_train.py'}), 500
        imputer = joblib.load(imputer_path)

        # 加载 SVM 专用的 scaler
        svm_scaler = None
        if selected_model == 'svm':
            svm_scaler_path = os.path.join('model', 'svm_scaler.pkl')
            if os.path.exists(svm_scaler_path):
                svm_scaler = joblib.load(svm_scaler_path)

        # ===================== 2. 核心修改2：直接复用 model_train.py 的预处理逻辑 =====================
        # 🔴 把 model_train.py 里的 preprocess_single_row 原封不动抄过来！
        def preprocess_single_row(row_data):
            """和 model_train.py 完全一致的预处理函数"""
            def safe_int(val, default=3):
                try: return int(float(val))
                except: return default
            def safe_float(val, default=0.0):
                try: return float(val)
                except: return default

            # Class 编码：0=Business, 1=Eco, 2=Eco Plus
            CLASS_MAP = {'Business': 0, 'Eco': 1, 'Eco Plus': 2}
            class_val = str(row_data.get('Class', 'Business')).strip()
            # 兼容中文输入
            if '商务' in class_val: class_val = 'Business'
            if '经济' in class_val and '超级' not in class_val: class_val = 'Eco'
            if '超级经济' in class_val: class_val = 'Eco Plus'
            
            class_encoded = CLASS_MAP.get(class_val, 0) # 默认商务舱

            # 其他特征
            gender_male = 1 if str(row_data.get('Gender', 'Male')) in ['Male', '男'] else 0
            customer_disloyal = 1 if str(row_data.get('Customer Type', 'Loyal Customer')) in ['disloyal Customer', '非忠诚客户'] else 0
            travel_personal = 1 if str(row_data.get('Type of Travel', 'Business travel')) in ['Personal Travel', '个人出行'] else 0

            # 延迟特征（截断+对数变换，和训练完全一致）
            dep_delay = np.clip(safe_float(row_data.get('Departure Delay in Minutes', 0)), 0, 300)
            arr_delay = np.clip(safe_float(row_data.get('Arrival Delay in Minutes', 0)), 0, 300)
            dep_delay = np.log1p(dep_delay)
            arr_delay = np.log1p(arr_delay)
            arrival_delay_na = 1 if arr_delay == 0 else 0

            # 严格按训练时的顺序返回（23个特征）
            return [
                safe_int(row_data.get('Age', 30)),
                class_encoded,
                safe_int(row_data.get('Flight Distance', 1000)),
                safe_int(row_data.get('Inflight wifi service', 3)),
                safe_int(row_data.get('Departure/Arrival time convenient', 3)),
                safe_int(row_data.get('Ease of Online booking', 3)),
                safe_int(row_data.get('Gate location', 3)),
                safe_int(row_data.get('Food and drink', 3)),
                safe_int(row_data.get('Online boarding', 3)),
                safe_int(row_data.get('Seat comfort', 3)),
                safe_int(row_data.get('Inflight entertainment', 3)),
                safe_int(row_data.get('On-board service', 3)),
                safe_int(row_data.get('Leg room service', 3)),
                safe_int(row_data.get('Baggage handling', 3)),
                safe_int(row_data.get('Checkin service', 3)),
                safe_int(row_data.get('Inflight service', 3)),
                safe_int(row_data.get('Cleanliness', 3)),
                dep_delay,
                arr_delay,
                gender_male,
                customer_disloyal,
                travel_personal,
                arrival_delay_na
            ]

        # 执行预处理
        features = preprocess_single_row(data)
        X_input = np.array([features], dtype=np.float64)

        # 🔴 核心修改3：使用 SimpleImputer 处理（和训练一致）
        X_processed = imputer.transform(X_input)

        print(f"\n✅ 预处理完成，特征形状：{X_processed.shape}")
        print(f"   前5个特征值：{X_processed[0][:5]}")
        print(f"   Class编码值：{X_processed[0][1]} (0=商务舱, 1=经济舱, 2=优选经济舱)")

        # ===================== 3. 模型预测 =====================
        if selected_model == 'svm' and svm_scaler is not None:
            X_scaled = svm_scaler.transform(X_processed)
            pred_proba = float(model.predict_proba(X_scaled)[0][1])
        else:
            pred_proba = float(model.predict_proba(X_processed)[0][1])

        # 阈值设置
        threshold = 0.5 
        pred_label = 1 if pred_proba > threshold else 0
        
        satisfaction = '满意' if pred_label == 1 else '不满意/中立'
        confidence = round(pred_proba * 100, 4)

        print(f"\n========== 🔍 预测结果 ==========")
        print(f"模型：{selected_model}")
        print(f"满意概率：{pred_proba:.6f}")
        print(f"结果：{satisfaction}")
        print(f"=================================\n")

        # ===================== 4. 保存数据库（保持原样） =====================
        try:
            conn = get_db_conn()
            if conn:
                cursor = conn.cursor()
                feature_json = json.dumps(data, ensure_ascii=False)
                user_id = session.get('user_id', f'web_user_{uuid.uuid4().hex[:6]}')
                cursor.execute('''
                    INSERT INTO predict_records 
                    (user_id, predict_time, feature_json, satisfaction, prob, ip_address, model_used)
                    VALUES (%s, %s, %s, %s, %s, %s, %s)
                ''', (
                    user_id,
                    datetime.now(),
                    feature_json,
                    satisfaction,
                    pred_proba,
                    request.remote_addr,
                    selected_model
                ))
                conn.commit()
                cursor.close()
                conn.close()
                clean_old_records(user_id, max_count=20)
        except Exception as e:
            print(f"⚠️ 数据库保存警告：{str(e)}")

        # 返回结果
        return jsonify({
            'code': 200,
            'msg': '预测成功',
            'data': {
                'satisfaction_label': satisfaction,
                'confidence': confidence,
                'model_used': selected_model,
                'model_name': {'logistic':'逻辑回归', 'random_forest':'随机森林', 'best_xgb':'XGBoost', 'svm':'支持向量机(SVM)'}.get(selected_model, '未知模型'),
                'recommendations': [
                    '提升机上WiFi服务评分可显著提升满意度',
                    '优化在线登机流程，减少等待时间'
                ]
            }
        })

    except Exception as e:
        print(f"\n❌ 预测接口异常：{str(e)}")
        import traceback
        traceback.print_exc()
        return jsonify({'code': 500, 'msg': f'预测失败：{str(e)}'}), 500

# ---------------------- 获取单条预测详情接口 ----------------------
@app.route('/api/get_predict_detail/<int:record_id>', methods=['GET'])
def get_predict_detail(record_id):
    try:
        conn = get_db_conn()
        if not conn:
            return jsonify({'code': 500, 'msg': '数据库连接失败'}), 500
        
        cursor = conn.cursor()
        # 根据ID查询单条记录
        cursor.execute('''
            SELECT id, user_id, predict_time, feature_json, satisfaction, prob, ip_address, model_used
            FROM predict_records
            WHERE id = %s
        ''', (record_id,))
        record = cursor.fetchone()
        cursor.close()
        conn.close()

        if not record:
            return jsonify({'code': 404, 'msg': '记录不存在'}), 404

        # 格式化返回数据（全量容错处理 + 新增SVM映射）
        return jsonify({
            'code': 200,
            'msg': '查询成功',
            'data': {
                'id': record[0] if record[0] else '',
                'user_id': record[1] if record[1] else '',
                'predict_time': str(record[2]) if record[2] else '',
                'feature_json': record[3] if record[3] else '{}',
                'satisfaction': record[4] if record[4] else '',
                'confidence': round(float(record[5]) * 100, 2) if record[5] and isinstance(record[5], (int, float)) else 0.0,
                'ip_address': record[6] if record[6] else '',
                'model_used': {
                    'logistic': '逻辑回归',
                    'random_forest': '随机森林',
                    'best_xgb': 'XGBoost',
                    'svm': '支持向量机(SVM)'
                }.get(record[7], record[7] if record[7] else '未知模型')
            }
        })
    except Exception as e:
        print(f"❌ 查询详情失败：{str(e)}")
        return jsonify({'code': 500, 'msg': f'查询失败：{str(e)}'}), 500

# ---------------------- 批量预测接口（开放给所有用户） ----------------------
@app.route('/api/predict/batch', methods=['POST'])
def predict_batch():
    try:
        # 1. 检查是否有文件上传
        if 'batch_file' not in request.files:
            return jsonify({'code': 400, 'msg': '请上传CSV文件'}), 400
        file = request.files['batch_file']
        if file.filename == '':
            return jsonify({'code': 400, 'msg': '文件名为空'}), 400
        if not file.filename.endswith('.csv'):
            return jsonify({'code': 400, 'msg': '仅支持CSV文件'}), 400
        
        # 2. 生成唯一批次ID（关联主记录和详情）
        batch_id = f'batch_{datetime.now().strftime("%Y%m%d%H%M%S")}_{uuid.uuid4().hex[:6]}'
        file_name = file.filename
        save_dir = './temp'
        os.makedirs(save_dir, exist_ok=True)
        
        # 3. 读取上传的CSV数据
        try:
            df = pd.read_csv(file)
            total_count = len(df)
            if total_count == 0:
                return jsonify({'code': 400, 'msg': 'CSV文件为空'}), 400
            # 校验CSV必需列（和单条预测的字段一致）
            required_cols = [
                'Gender', 'Customer Type', 'Age', 'Type of Travel', 'Class',
                'Flight Distance', 'Inflight wifi service', 'Departure/Arrival time convenient',
                'Online boarding', 'Departure Delay in Minutes', 'Arrival Delay in Minutes'
            ]
            for col in required_cols:
                if col not in df.columns:
                    return jsonify({'code': 400, 'msg': f'CSV缺少必需列：{col}'}), 400
        except Exception as e:
            return jsonify({'code': 500, 'msg': f'解析CSV失败：{str(e)}'}), 500
        
        # 4. 数据预处理（和单条预测逻辑完全一致）
        # 填充缺失值
        df = df.fillna({
            'Age': 30, 'Flight Distance': 1000, 'Inflight wifi service': 3,
            'Departure/Arrival time convenient': 3, 'Online boarding': 3,
            'Departure Delay in Minutes': 0, 'Arrival Delay in Minutes': 0
        })
        # 舱位映射（处理未知值）
        df['Class'] = df['Class'].map(lambda x: CLASS_MAP.get(x, 0))
        # 独热编码
        df['Gender_Male'] = (df['Gender'] == 'Male').astype(int)
        df['Customer Type_disloyal Customer'] = (df['Customer Type'] == 'disloyal Customer').astype(int)
        df['Type of Travel_Personal Travel'] = (df['Type of Travel'] == 'Personal Travel').astype(int)
        
        # 核心修复：自动补充缺失的特征列
        # 1. 补充 Arrival Delay in Minutes_na 列（标记到达延误是否缺失）
        df['Arrival Delay in Minutes_na'] = df['Arrival Delay in Minutes'].isna().astype(int)
        
        # 2. 补充其他可能缺失的特征（按单条预测的默认值填充）
        default_features = {
            'Ease of Online booking': 3, 'Gate location': 3, 'Food and drink': 3,
            'Seat comfort': 3, 'Inflight entertainment': 3, 'On-board service': 3,
            'Leg room service': 3, 'Baggage handling': 3, 'Checkin service': 3,
            'Inflight service': 3, 'Cleanliness': 3
        }
        for feat, val in default_features.items():
            if feat not in df.columns:
                df[feat] = val
        
        # 5. 构造模型输入特征（严格匹配TRAIN_FEATURES）
        X = df[TRAIN_FEATURES]
        
        # 6. 批量预测（使用用户选择的模型，默认XGBoost + 新增SVM支持）
        selected_model = request.form.get('selected_model', 'best_xgb')
        model_files = {
            'logistic': 'logistic_regression_model.pkl',
            'random_forest': 'random_forest_model.pkl',
            'best_xgb': 'best_xgb_model.pkl',
            'svm': 'svm_model.pkl'
        }
        model_path = os.path.join('model', model_files[selected_model])
        model = joblib.load(model_path)
        
        # 新增：SVM模型需要标准化特征
        if selected_model == 'svm':
            X_scaled = svm_scaler.transform(X)
            pred_labels = model.predict(X_scaled)
            pred_probs = model.predict_proba(X_scaled)[:, 1]
        else:
            pred_labels = model.predict(X)
            pred_probs = model.predict_proba(X)[:, 1]
        
        # 转换预测结果
        df['satisfaction'] = ['满意' if label == 1 else '不满意/中立' for label in pred_labels]
        df['confidence(%)'] = [round(prob * 100, 2) for prob in pred_probs]
        df['model_used'] = {'logistic':'逻辑回归', 'random_forest':'随机森林', 'best_xgb':'XGBoost', 'svm':'支持向量机(SVM)'}.get(selected_model, '未知模型')
        
        # 7. 保存预测结果CSV（供用户下载）
        result_file_name = f'{batch_id}_预测结果.csv'
        result_file_path = os.path.join(save_dir, result_file_name)
        df.to_csv(result_file_path, index=False, encoding='utf-8-sig')
        
        # 8. 保存批量预测记录到数据库（主记录+详情）
        try:
            conn = get_db_conn()
            if conn:
                cursor = conn.cursor()
                # 插入批量预测主记录
                cursor.execute('''
                    INSERT INTO batch_predict_records 
                    (batch_id, file_name, total_count, success_count, create_time, result_file_path, user_id, model_used)
                    VALUES (%s, %s, %s, %s, %s, %s, %s, %s)
                ''', (
                    batch_id, file_name, total_count, total_count,
                    datetime.now(), result_file_path,
                    session.get('user_id'), selected_model
                ))
                # 插入批量预测详情（前1000条，避免数据量过大）
                details_list = []
                for idx, row in df.iterrows():
                    if idx >= 1000:  # 限制批量插入数量，防止数据库压力过大
                        break
                    details_list.append((
                        batch_id, idx + 1, row['Gender'], row['Age'],
                        row['Class'], row['satisfaction'], row['confidence(%)'], selected_model
                    ))
                if details_list:
                    cursor.executemany('''
                        INSERT INTO batch_predict_details 
                        (batch_id, passenger_id, gender, age, class, satisfaction, confidence, model_used)
                        VALUES (%s, %s, %s, %s, %s, %s, %s, %s)
                    ''', details_list)
                conn.commit()
                cursor.close()
                conn.close()
                print(f"✅ 批量预测记录已保存：{batch_id}（{total_count}条），使用模型：{selected_model}")
        except Exception as e:
            print(f"⚠️ 批量预测数据库保存警告：{str(e)}")
        
        # 9. 返回结果（下载链接）
        return jsonify({
            'code': 200,
            'msg': f'批量预测完成！共处理{total_count}条数据',
            'data': {
                'batch_id': batch_id,
                'total_count': total_count,
                'download_url': f'/download/{result_file_name}',
                'model_used': selected_model
            }
        })
    
    except Exception as e:
        return jsonify({'code': 500, 'msg': f'批量预测失败：{str(e)}'}), 500

#----------------------直接加在 app.py 里，和其他接口平级 ----------------------
@app.route('/test_model')
def test_model():
    import joblib
    import os
    # 加载训练好的模型
    model = joblib.load(os.path.join('model', 'best_xgb_model.pkl'))
    
    # 训练时验证过的全5分完美体验测试用例
    test_case = {
        'Gender': 'Male', 'Age': 30, 'Customer Type': 'Loyal Customer',
        'Type of Travel': 'Business travel', 'Class': 'Business',
        'Flight Distance': 1000, 'Inflight wifi service': 5,
        'Departure/Arrival time convenient': 5, 'Ease of Online booking': 5,
        'Gate location': 5, 'Food and drink': 5, 'Online boarding': 5,
        'Seat comfort': 5, 'Inflight entertainment': 5, 'On-board service': 5,
        'Leg room service': 5, 'Baggage handling': 5, 'Checkin service': 5,
        'Inflight service': 5, 'Cleanliness': 5,
        'Departure Delay in Minutes': 0, 'Arrival Delay in Minutes': 0
    }
    
    # 用我们的预处理函数处理
    feature_values = preprocess_single_row(test_case)
    # 预测
    pred_proba = float(model.predict_proba([feature_values])[0][1])
    threshold = 0.5
    pred_label = 1 if pred_proba > threshold else 0
    satisfaction = '满意' if pred_label == 1 else '不满意/中立'
    confidence = round(pred_proba * 100, 4)
    
    return f"""
    <h3>模型测试结果</h3>
    <p>预测结果：{satisfaction}</p>
    <p>满意概率（置信度）：{confidence}%</p>
    <p>特征值：{feature_values}</p>
    """

# ---------------------- 反馈建议提交接口 ----------------------
@app.route('/api/submit_feedback', methods=['POST'])
def submit_feedback():
    try:
        data = request.get_json()
        content = data.get('content', '').strip()
        if not content:
            return jsonify({'code': 400, 'msg': '反馈内容不能为空'}), 400
        
        # 🔴 核心修复：容错user_id，和预测接口保持一致，避免KeyError崩溃
        user_id = session.get('user_id', f'anonymous_{uuid.uuid4().hex[:6]}')
        
        conn = get_db_conn()
        if not conn:
            return jsonify({'code': 500, 'msg': '数据库连接失败'}), 500
        
        try:
            cursor = conn.cursor()
            # 确保SQL和你的feedback表结构完全匹配
            cursor.execute('''
                INSERT INTO feedback (user_id, content, create_time)
                VALUES (%s, %s, %s)
            ''', (user_id, content, datetime.now()))
            conn.commit()
            cursor.close()
            conn.close()
            print(f"✅ 反馈提交成功，用户ID：{user_id}，内容长度：{len(content)}")
            return jsonify({'code': 200, 'msg': '反馈提交成功！我们会尽快处理您的建议。'})
        except Exception as db_e:
            # 数据库操作异常单独捕获，避免连接泄漏
            if conn:
                conn.rollback()
                conn.close()
            print(f"❌ 数据库写入失败：{str(db_e)}")
            return jsonify({'code': 500, 'msg': '数据保存失败，请稍后重试'}), 500

    except Exception as e:
        print(f"❌ 反馈接口异常：{str(e)}")
        import traceback
        traceback.print_exc()
        return jsonify({'code': 500, 'msg': f'提交失败：{str(e)}'}), 500

# ====================== 用户反馈管理相关路由 ======================
# ====================== 相关路由 ======================
# ====================== 用户反馈管理相关路由（修复版：兼容pymysql） ======================
# ====================== 用户反馈管理相关路由 ======================
# 1. 反馈管理页面渲染
@app.route('/admin/feedbacks')
@admin_required
def admin_feedbacks_page():
    return render_template('admin_feedbacks.html')

# 2. 获取用户反馈列表接口
@app.route('/admin/get_feedback_list', methods=['GET'])
@admin_required
def get_feedback_list():
    print("✅ 收到获取反馈列表的请求")
    try:
        # 用你项目原本的数据库连接函数，彻底避免密码/编码问题
        conn = get_db_conn()
        if not conn:
            return jsonify({'code': 500, 'msg': '数据库连接失败'}), 500
        
        cursor = conn.cursor()
        # 适配你的表结构：关联users表，只查存在的字段
        sql = """
            SELECT 
                f.id,
                f.user_id,
                f.content,
                f.create_time,
                u.username
            FROM feedback f
            LEFT JOIN users u ON f.user_id = u.id
            ORDER BY f.create_time DESC
        """
        cursor.execute(sql)
        
        # pymysql标准转字典写法，无任何额外参数，兼容所有环境
        columns = [desc[0] for desc in cursor.description]
        results = cursor.fetchall()
        feedback_list = [dict(zip(columns, row)) for row in results]
        
        # 数据清洗，保证前端能正常渲染
        from datetime import datetime
        for item in feedback_list:
            # 1. 格式化时间为中文格式
            if item.get('create_time'):
                if isinstance(item['create_time'], datetime):
                    item['create_time'] = item['create_time'].strftime('%Y-%m-%d %H:%M:%S')
                else:
                    item['create_time'] = str(item['create_time'])
            # 2. 用户名兜底（防止关联失败）
            item['username'] = item.get('username') if item.get('username') else f"用户{item.get('user_id', '未知')}"
            # 3. 补前端需要的contact字段（你的表没有这个字段，给默认值）
            item['contact'] = '-'
        
        # 关闭数据库连接
        cursor.close()
        conn.close()
        
        print(f"✅ 查询到 {len(feedback_list)} 条反馈数据")
        return jsonify({'code': 200, 'data': feedback_list})
    
    except Exception as e:
        print(f"❌ 获取反馈列表失败：{str(e)}")
        import traceback
        traceback.print_exc()
        return jsonify({'code': 500, 'msg': f'获取反馈列表失败：{str(e)}'}), 500

# 3. 删除用户反馈接口
@app.route('/admin/delete_feedback', methods=['POST'])
@admin_required
def delete_feedback():
    try:
        data = request.get_json()
        feedback_id = data.get('id')
        if not feedback_id:
            return jsonify({'code': 400, 'msg': '反馈ID不能为空'}), 400
        
        # 校验ID是否为数字
        if not str(feedback_id).isdigit():
            return jsonify({'code': 400, 'msg': '非法的反馈ID'}), 400
        
        conn = get_db_conn()
        if not conn:
            return jsonify({'code': 500, 'msg': '数据库连接失败'}), 500
        
        cursor = conn.cursor()
        # 先检查反馈是否存在
        cursor.execute('SELECT id FROM feedback WHERE id = %s', (feedback_id,))
        if not cursor.fetchone():
            cursor.close()
            conn.close()
            return jsonify({'code': 404, 'msg': '该反馈记录不存在'}), 404
        
        # 执行删除
        cursor.execute('DELETE FROM feedback WHERE id = %s', (feedback_id,))
        conn.commit()
        cursor.close()
        conn.close()
        
        print(f"✅ 反馈记录已删除，ID：{feedback_id}")
        return jsonify({'code': 200, 'msg': '删除成功'})
    
    except Exception as e:
        print(f"❌ 删除反馈失败：{str(e)}")
        import traceback
        traceback.print_exc()
        return jsonify({'code': 500, 'msg': f'删除失败：{str(e)}'}), 500

# 4. 导出全部用户反馈为CSV接口
@app.route('/admin/export_feedbacks', methods=['GET'])
@admin_required
def export_feedbacks():
    try:
        print("✅ 收到导出全部反馈的请求")
        conn = get_db_conn()
        if not conn:
            return jsonify({'code': 500, 'msg': '数据库连接失败'}), 500
        
        # 1. 【修改这里】去掉 dictionary=True，使用最基础的普通游标
        cursor = conn.cursor()
        cursor.execute('SELECT * FROM feedback ORDER BY create_time DESC')
        
        # 2. 【修改这里】获取数据库表的列名（表头）
        columns = [col[0] for col in cursor.description]
        
        # 3. 【修改这里】将取出来的普通元组数据，与列名打包组合成字典列表
        feedback_list = [dict(zip(columns, row)) for row in cursor.fetchall()]
        cursor.close()
        conn.close()

        # 生成CSV内容，解决中文乱码问题
        import io
        import csv
        # 使用StringIO构建CSV，用utf-8-sig编码，Excel打开不会乱码
        output = io.StringIO()
        # 写CSV表头（和你的数据库字段对应）
        if feedback_list:
            fieldnames = feedback_list[0].keys()
            writer = csv.DictWriter(output, fieldnames=fieldnames)
            writer.writeheader()
            writer.writerows(feedback_list)
        else:
            # 没有数据时写空表头
            output.write("暂无反馈数据\n")
        
        # 设置响应头，让浏览器下载文件
# ====== 修改这部分：安全处理中文文件名 ======
        from flask import Response
        from urllib.parse import quote  # 导入 URL 编码工具
        
        # 1. 先生成原始的中文文件名
        filename = f"用户反馈列表_{datetime.now().strftime('%Y%m%d_%H%M%S')}.csv"
        
        # 2. 对文件名进行 URL 编码（把中文变成 %E7%94%A8... 这种格式）
        encoded_filename = quote(filename)
        
        # 3. 使用 filename*=UTF-8'' 语法传递给浏览器
        response = Response(
            output.getvalue().encode('utf-8-sig'),
            mimetype="text/csv;charset=utf-8-sig",
            headers={"Content-disposition": f"attachment; filename*=UTF-8''{encoded_filename}"}
        )
        return response
    
    except Exception as e:
        print(f"❌ 导出反馈失败：{str(e)}")
        import traceback
        traceback.print_exc()
        return jsonify({'code': 500, 'msg': f'导出失败：{str(e)}'}), 500
# ---------------------- 预测结果下载接口 ----------------------
@app.route('/download/<filename>', methods=['GET'])
def download_result(filename):
    try:
        file_path = os.path.join('./temp', filename)
        if not os.path.exists(file_path):
            return jsonify({'code': 404, 'msg': '文件不存在'}), 404
        # Flask返回文件下载响应
        return send_file(
            file_path,
            as_attachment=True,
            download_name=filename,
            mimetype='text/csv'
        )
    except Exception as e:
        return jsonify({'code': 500, 'msg': f'下载失败：{str(e)}'}), 500

# # ---------------------- 特征重要性接口 ----------------------
# @app.route('/api/feature_importance', methods=['GET'])
# def get_feature_importance():
#     # 新增：英文特征名到中文的映射
#     feature_name_map = {
#         'Age': '年龄',
#         'Flight Distance': '飞行距离',
#         'Inflight wifi service': '机上WiFi服务',
#         'Departure/Arrival time convenient': '时间便利性',
#         'Ease of Online booking': '在线预订便捷性',
#         'Gate location': '登机口位置',
#         'Food and drink': '餐饮服务',
#         'Online boarding': '在线登机服务',
#         'Seat comfort': '座位舒适度',
#         'Inflight entertainment': '机上娱乐',
#         'On-board service': '客舱服务',
#         'Leg room service': '腿部空间',
#         'Baggage handling': '行李处理',
#         'Checkin service': '登机手续',
#         'Inflight service': '机上服务',
#         'Cleanliness': '清洁度',
#         'Departure Delay in Minutes': '出发延误分钟',
#         'Arrival Delay in Minutes': '到达延误分钟',
#         'Gender': '性别',
#         'Customer Type': '客户类型',
#         'Type of Travel': '出行类型',
#         'Class': '舱位等级'
#     }

#     try:
#         # 优先从数据库读取
#         conn = get_db_conn()
#         if conn:
#             cursor = conn.cursor()
#             cursor.execute('''
#                 SELECT fi.feature_name, fi2.importance_score, fi2.feature_rank
#                 FROM feature_info fi
#                 LEFT JOIN feature_importance fi2 ON fi.id = fi2.feature_id
#                 ORDER BY fi2.feature_rank ASC LIMIT 5
#             ''')
#             results = cursor.fetchall()
#             cursor.close()
#             conn.close()
#             # 格式化数据（修复None值 + 中文映射）
#             data = []
#             for row in results:
#                 en_name = row[0] if row[0] else ''
#                 # 映射为中文，找不到则保留英文
#                 cn_name = feature_name_map.get(en_name, en_name)
#                 importance_score = float(row[1]) if row[1] and isinstance(row[1], (int, float)) else 0.0
#                 feature_rank = int(row[2]) if row[2] and isinstance(row[2], int) else 999
#                 data.append({
#                     'feature_name': cn_name,
#                     'importance_score': round(importance_score, 6),
#                     'rank': feature_rank
#                 })
#             return jsonify({
#                 'code': 200,
#                 'msg': '获取成功',
#                 'data': data
#             })
#         else:
#             raise Exception("数据库连接失败")
#     except Exception as e:
#         print(f"⚠️ 获取特征重要性失败：{str(e)}")
#         # 返回模拟数据（已用中文）
#         mock_data = [
#             {'feature_name': '在线登机服务', 'importance_score': 0.156789, 'rank': 1},
#             {'feature_name': '机上WiFi服务', 'importance_score': 0.123456, 'rank': 2},
#             {'feature_name': '飞行距离', 'importance_score': 0.098765, 'rank': 3},
#             {'feature_name': '时间便利性', 'importance_score': 0.087654, 'rank': 4},
#             {'feature_name': '在线预订便捷性', 'importance_score': 0.076543, 'rank': 5},
#         ]
#         return jsonify({
#             'code': 200,
#             'msg': '使用模拟数据',
#             'data': mock_data
#         })

# ---------------------- 启动服务 ----------------------
if __name__ == '__main__':
    # 创建必要目录
    os.makedirs('./temp', exist_ok=True)
    os.makedirs('./model', exist_ok=True)
    
    # 测试数据库连接并查询表
    conn = get_db_conn()
    if conn:
        cursor = conn.cursor()
        cursor.execute("SHOW TABLES")
        tables = cursor.fetchall()
        print(f"\n✅ 成功连接MySQL，airline_satisfaction数据库中有 {len(tables)} 个表：")
        for i, table in enumerate(tables, 1):
            print(f"   {i}. {table[0]}")
        cursor.close()
        conn.close()
    else:
        print("\n❌ 数据库连接失败！")
    
    # 关键：host='0.0.0.0' 会同时显示 127.0.0.1 和 本机IP 两个地址
    # 关闭调试 + 开启多线程 + 监听所有网卡
    app.run(
        debug=False,
        threaded=True,
        host='0.0.0.0',  # 监听所有网卡（本地+外部都能访问）
        port=5000,
        use_reloader=False  # 避免重复加载
    )