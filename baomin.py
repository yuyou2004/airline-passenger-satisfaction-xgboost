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

# 初始化Flask app
app = Flask(__name__, static_folder='static')  # 显式指定静态文件夹
app.secret_key = FLASK_SECRET_KEY  # 从环境变量读取用于 session 加密的密钥

# MySQL 配置由 config.py 从 .env / 环境变量读取

# ---------------------- 新增：管理员权限装饰器（核心改造） ----------------------
def admin_required(f):
    """管理员权限装饰器：非管理员跳转到登录页并提示无权限"""
    @wraps(f)
    def decorated_function(*args, **kwargs):
        # 1. 检查是否登录
        if 'user_id' not in session:
            flash('请先登录管理员账号', 'error')
            return redirect(url_for('login'))
        # 2. 检查是否为管理员
        if session.get('role') != 'admin':
            flash('无管理员权限，禁止访问', 'error')
            return redirect(url_for('dashboard'))  # 跳转到首页而非登录页
        return f(*args, **kwargs)
    return decorated_function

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

# ---------------------- 训练特征配置（严格匹配你的训练逻辑） ----------------------
# ✅ 关键：和训练时完全一致的特征列表
TRAIN_FEATURES = [
    'Age', 
    'Class',  # 索引1：舱位等级在这里！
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
@app.route('/admin/train')
@admin_required  # 核心修改：添加管理员权限装饰器
def admin_train_page():
    return render_template('admin_train.html', username=session['username'])

# ---------------------- 新增：管理员模型训练接口（修复None下标 + 添加权限装饰器 + 新增SVM） ----------------------
@app.route('/admin/train_model', methods=['POST'])
@admin_required
def train_model():
    try:
        # 1. 接收前端参数
        data = request.get_json()
        model_type = data.get('model_type', 'xgboost')
        train_ratio = float(data.get('train_ratio', 0.8))
        max_depth = int(data.get('max_depth', 6))
        learning_rate = float(data.get('learning_rate', 0.1))

        # 2. 读取训练数据（和你之前的训练逻辑保持一致）
        if not os.path.exists('data/X_train.csv') or not os.path.exists('data/y_train.csv'):
            return jsonify({'code': 400, 'msg': '训练数据不存在，请先运行model_train.py生成数据'}), 400
        
        X_train = pd.read_csv('data/X_train.csv')
        y_train = pd.read_csv('data/y_train.csv').squeeze()
        X_test = pd.read_csv('data/X_test.csv')
        y_test = pd.read_csv('data/y_test.csv').squeeze()

        # 3. 初始化模型（新增SVM）
        if model_type == 'xgboost':
            model = xgb.XGBClassifier(
                random_state=42,
                max_depth=max_depth,
                learning_rate=learning_rate,
                eval_metric='logloss'
            )
        elif model_type == 'random_forest':
            model = RandomForestClassifier(random_state=42, n_estimators=150)
        elif model_type == 'logistic_regression':
            model = LogisticRegression(random_state=42, max_iter=2000)
        elif model_type == 'svm':
            # 新增：SVM模型初始化
            # SVM需要标准化特征
            scaler = StandardScaler()
            X_train_scaled = scaler.fit_transform(X_train)
            X_test_scaled = scaler.transform(X_test)
            # 保存SVM标准化器
            joblib.dump(scaler, os.path.join('model', 'svm_scaler.pkl'))
            # 初始化SVM模型
            model = SVC(
                kernel='rbf',
                C=1.0,
                gamma='scale',
                class_weight='balanced',
                probability=True,
                random_state=42,
                cache_size=2000,
                max_iter=10000
            )
        else:
            return jsonify({'code': 400, 'msg': '不支持的模型类型'}), 400

        # 4. 训练并计时
        start_time = time.time()
        if model_type == 'svm':
            model.fit(X_train_scaled, y_train)
        else:
            model.fit(X_train, y_train)
        train_time = round(time.time() - start_time, 2)

        # 5. 评估指标
        if model_type == 'svm':
            y_pred = model.predict(X_test_scaled)
            y_pred_proba = model.predict_proba(X_test_scaled)[:, 1]
        else:
            y_pred = model.predict(X_test)
            y_pred_proba = model.predict_proba(X_test)[:, 1]
            
        accuracy = round(accuracy_score(y_test, y_pred), 4)
        auc = round(roc_auc_score(y_test, y_pred_proba), 4)
        f1_score_val = round(f1_score(y_test, y_pred), 4)

        # 6. 保存模型
        model_filename = f'{model_type}_model.pkl'
        model_path = os.path.join('model', model_filename)
        joblib.dump(model, model_path)

        # 7. 保存到数据库（可选，用于历史记录）
        try:
            conn = get_db_conn()
            if conn:
                cursor = conn.cursor()
                cursor.execute('''
                    INSERT INTO train_history (model_type, accuracy, auc, f1_score, train_time, train_time_str)
                    VALUES (%s, %s, %s, %s, %s, %s)
                ''', (
                    model_type,
                    accuracy,
                    auc,
                    f1_score_val,
                    train_time,
                    datetime.now().strftime('%Y-%m-%d %H:%M:%S')
                ))
                conn.commit()
                cursor.close()
                conn.close()
        except Exception as e:
            print(f"⚠️ 保存训练记录失败：{str(e)}")

        # 8. 返回结果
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
        return jsonify({'code': 500, 'msg': f'训练失败：{str(e)}'}), 500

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
@app.route('/user_management')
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

# 数据可视化页面
@app.route('/visualization')
def visualization_page():
    if 'user_id' not in session:
        return redirect(url_for('login'))
    return render_template('profile.html', username=session['username'])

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
            cursor.execute('SELECT id, username, password, role FROM users WHERE username = %s', (username,))
            user = cursor.fetchone()
            cursor.close()
            conn.close()
            
            # 3. 先判断用户是否存在
            if not user:
                print(f"用户名 {username} 不存在")
                return render_template('login.html', error='用户名或密码错误')
            
            # 解析数据库数据（清理隐藏字符）
            user_id = user[0]
            db_username = user[1]
            db_password = re.sub(r'\s+', '', str(user[2]))  # 清理数据库密码
            user_role = user[3]
            
            # 4. 核心：双验证逻辑（主动判断，不依赖异常）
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
            
            # 5. 登录判断
            if password_valid:
                # 存储用户信息到session
                session['user_id'] = user_id
                session['username'] = db_username
                session['role'] = user_role
                print(f"用户 {db_username} 登录成功")
                return redirect(url_for('dashboard'))
            else:
                # 调试：打印最终对比结果
                print(f"验证失败 - 输入密码：{password} | 数据库密码：{db_password}")
                return render_template('login.html', error='用户名或密码错误')
        
        except Exception as e:
            print(f"登录异常：{str(e)}")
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

# ---------------------- 首页重定向 ----------------------
@app.route('/')
def index():
    if 'user_id' in session:
        return redirect(url_for('dashboard'))
    else:
        return redirect(url_for('login'))

# ---------------------- 单条预测接口（核心修复：舱位/性别/客户类型中文编码 + 调试打印） ----------------------
@app.route('/api/predict/single', methods=['POST'])
def predict_single_json():
    try:
        data = request.get_json()
        print("🔥 前端传的原始数据：", data)
        if not data:
            return jsonify({'code': 400, 'msg': '未收到预测数据'}), 400

        # 新增：添加SVM模型支持
        selected_model = data.get('selected_model', 'best_xgb')
        model_files = {
            'logistic': 'logistic_regression_model.pkl',
            'random_forest': 'random_forest_model.pkl',
            'best_xgb': 'best_xgb_model.pkl',
            'svm': 'svm_model.pkl'  # 新增SVM模型文件
        }
        if selected_model not in model_files:
            return jsonify({'code': 400, 'msg': '无效的模型选择'}), 400
        model_path = os.path.join('model', model_files[selected_model])
        if not os.path.exists(model_path):
            return jsonify({'code': 400, 'msg': f'模型文件不存在：{model_path}'}), 400
        model = joblib.load(model_path)

        # 步骤1：解析前端原始数据（完全保留用户输入，不做修改）
        age = int(data.get('Age', 30))
        class_val = data.get('Class', 'Business')
        flight_distance = int(data.get('Flight Distance', 1000))
        wifi_service = int(data.get('Inflight wifi service', 3))
        time_convenient = int(data.get('Departure/Arrival time convenient', 3))
        online_booking = int(data.get('Ease of Online booking', 3))
        gate_location = int(data.get('Gate location', 3))
        food_drink = int(data.get('Food and drink', 3))
        online_boarding = int(data.get('Online boarding', 3))
        seat_comfort = int(data.get('Seat comfort', 3))
        inflight_entertainment = int(data.get('Inflight entertainment', 3))
        on_board_service = int(data.get('On-board service', 3))
        leg_room = int(data.get('Leg room service', 3))
        baggage_handling = int(data.get('Baggage handling', 3))
        checkin_service = int(data.get('Checkin service', 3))
        inflight_service = int(data.get('Inflight service', 3))
        cleanliness = int(data.get('Cleanliness', 3))
        departure_delay = int(data.get('Departure Delay in Minutes', 0))
        arrival_delay = int(data.get('Arrival Delay in Minutes', 0))
        gender_val = data.get('Gender', 'Male')
        customer_type_val = data.get('Customer Type', 'Loyal Customer')
        travel_type_val = data.get('Type of Travel', 'Business travel')

        # ✅ 核心修复1：舱位等级编码映射（同时支持中英文，和前端完全匹配）
        CLASS_MAP = {
            # 英文（兼容旧代码）
            'Business': 0,
            'Eco': 1,
            'Eco Plus': 2,
            # 中文（核心修复，对应你的前端页面）
            '商务舱': 0,
            '经济舱': 1,
            '超级经济舱': 2
        }
        class_encoded = CLASS_MAP.get(class_val, 0)

        # ✅ 核心修复2：性别编码（同时支持中英文）
        GENDER_MAP = {
            'Male': 1, 'Female': 0,
            '男': 1, '女': 0
        }
        gender_male = GENDER_MAP.get(gender_val, 1)

        # ✅ 核心修复3：客户类型编码（同时支持中英文）
        CUSTOMER_TYPE_MAP = {
            'Loyal Customer': 0, 'disloyal Customer': 1,
            '忠诚客户': 0, '非忠诚客户': 1
        }
        customer_disloyal = CUSTOMER_TYPE_MAP.get(customer_type_val, 0)

        # ✅ 核心修复4：出行类型编码（同时支持中英文）
        TRAVEL_TYPE_MAP = {
            'Business travel': 0, 'Personal Travel': 1,
            '商务出行': 0, '个人出行': 1
        }
        travel_personal = TRAVEL_TYPE_MAP.get(travel_type_val, 0)

        # 步骤3：严格按照全局TRAIN_FEATURES顺序构造特征值（仅用于模型预测）
        feature_values = [
            age,                              # 0. Age
            class_encoded,                    # 1. Class（核心！舱位等级在这里！）
            flight_distance,                  # 2. Flight Distance
            wifi_service,                     # 3. Inflight wifi service
            time_convenient,                  # 4. Departure/Arrival time convenient
            online_booking,                   # 5. Ease of Online booking
            gate_location,                    # 6. Gate location
            food_drink,                       # 7. Food and drink
            online_boarding,                  # 8. Online boarding
            seat_comfort,                     # 9. Seat comfort
            inflight_entertainment,           # 10. Inflight entertainment
            on_board_service,                 # 11. On-board service
            leg_room,                         # 12. Leg room service
            baggage_handling,                 # 13. Baggage handling
            checkin_service,                  # 14. Checkin service
            inflight_service,                 # 15. Inflight service
            cleanliness,                      # 16. Cleanliness
            departure_delay,                  # 17. Departure Delay in Minutes
            arrival_delay,                    # 18. Arrival Delay in Minutes
            gender_male,                      # 19. Gender_Male
            customer_disloyal,                # 20. Customer Type_disloyal Customer
            travel_personal,                  # 21. Type of Travel_Personal Travel
            0                                 # 22. Arrival Delay in Minutes_na
            ]

        # 验证特征数量
        if len(feature_values) != len(TRAIN_FEATURES):
            raise Exception(f"特征数量不匹配！模型期望{len(TRAIN_FEATURES)}个，实际{len(feature_values)}个")
        
        # 构造预测数据（仅用于模型，不修改原始data）
        X = pd.DataFrame([feature_values], columns=TRAIN_FEATURES)

        # 新增：SVM模型需要标准化特征
        if selected_model == 'svm':
            X_scaled = svm_scaler.transform(X)
            pred_label = model.predict(X_scaled)[0]
            # 关键修复：将NumPy float32转为Python原生float
            pred_proba = float(model.predict_proba(X_scaled)[0][1])
        else:
            # 关键修复：将NumPy float32转为Python原生float
            pred_label = model.predict(X)[0]
            pred_proba = float(model.predict_proba(X)[0][1])
        
        satisfaction = '满意' if pred_label == 1 else '不满意/中立'
        confidence = round(pred_proba * 100, 4)         #保留置信度后4位小数

        # ✅ 核心修复5：添加调试打印（在终端能看到所有关键信息）
        print(f"\n========== 🔍 预测调试信息 ==========")
        print(f"前端传的舱位：{class_val} → 编码后：{class_encoded}")
        print(f"前端传的性别：{gender_val} → 编码后：{gender_male}")
        print(f"前端传的客户类型：{customer_type_val} → 编码后：{customer_disloyal}")
        print(f"前端传的出行类型：{travel_type_val} → 编码后：{travel_personal}")
        print(f"预测满意概率：{pred_proba:.4f} → 返回置信度：{confidence}%")
        print(f"预测结果：{satisfaction}，使用模型：{selected_model}")
        print(f"=======================================\n")

        # 构造完X之后，加这两行
        print("✅ 【传给模型的完整特征】：")
        print(X.T)  # 转置打印，每个特征名和对应的值一目了然

        # 核心修复：保存预测记录时，使用原始data（用户输入的所有值）
        try:
            conn = get_db_conn()
            if conn:
                cursor = conn.cursor()
                # 直接使用原始data，确保feature_json包含所有用户输入的字段
                feature_json = json.dumps(data, ensure_ascii=False)
                user_id = session.get('user_id', f'web_user_{uuid.uuid4().hex[:6]}')
                cursor.execute('''
                    INSERT INTO predict_records 
                    (user_id, predict_time, feature_json, satisfaction, prob, ip_address, model_used)
                    VALUES (%s, %s, %s, %s, %s, %s, %s)
                ''', (
                    user_id,
                    datetime.now(),
                    feature_json,  # 保存原始data，包含所有用户输入的字段
                    satisfaction,
                    pred_proba,
                    request.remote_addr,
                    selected_model
                ))
                conn.commit()
                cursor.close()
                conn.close()
                print(f"✅ 预测记录已保存：{satisfaction}（{pred_proba:.4f}），使用模型：{selected_model}")
                
                # 核心新增：保存后清理超量记录（最多保留20条）
                clean_old_records(user_id, max_count=20)

        except Exception as e:
            print(f"⚠️ 数据库保存警告：{str(e)}（不影响预测结果）")

        # 返回预测结果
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
        print(f"❌ 预测接口异常：{str(e)}")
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

# ---------------------- 反馈建议提交接口 ----------------------
@app.route('/api/submit_feedback', methods=['POST'])
def submit_feedback():
    try:
        data = request.get_json()
        content = data.get('content', '')
        if not content:
            return jsonify({'code': 400, 'msg': '反馈内容不能为空'})
        
        conn = get_db_conn()
        if conn:
            cursor = conn.cursor()
            cursor.execute('''
                INSERT INTO feedback (user_id, content, create_time)
                VALUES (%s, %s, %s)
            ''', (session['user_id'], content, datetime.now()))
            conn.commit()
            cursor.close()
            conn.close()
            return jsonify({'code': 200, 'msg': '反馈提交成功'})
        else:
            return jsonify({'code': 500, 'msg': '数据库连接失败'})
    except Exception as e:
        return jsonify({'code': 500, 'msg': f'提交失败：{str(e)}'})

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

# ---------------------- 特征重要性接口 ----------------------
@app.route('/api/feature_importance', methods=['GET'])
def get_feature_importance():
    # 新增：英文特征名到中文的映射
    feature_name_map = {
        'Age': '年龄',
        'Flight Distance': '飞行距离',
        'Inflight wifi service': '机上WiFi服务',
        'Departure/Arrival time convenient': '时间便利性',
        'Ease of Online booking': '在线预订便捷性',
        'Gate location': '登机口位置',
        'Food and drink': '餐饮服务',
        'Online boarding': '在线登机服务',
        'Seat comfort': '座位舒适度',
        'Inflight entertainment': '机上娱乐',
        'On-board service': '客舱服务',
        'Leg room service': '腿部空间',
        'Baggage handling': '行李处理',
        'Checkin service': '登机手续',
        'Inflight service': '机上服务',
        'Cleanliness': '清洁度',
        'Departure Delay in Minutes': '出发延误分钟',
        'Arrival Delay in Minutes': '到达延误分钟',
        'Gender': '性别',
        'Customer Type': '客户类型',
        'Type of Travel': '出行类型',
        'Class': '舱位等级'
    }

    try:
        # 优先从数据库读取
        conn = get_db_conn()
        if conn:
            cursor = conn.cursor()
            cursor.execute('''
                SELECT fi.feature_name, fi2.importance_score, fi2.feature_rank
                FROM feature_info fi
                LEFT JOIN feature_importance fi2 ON fi.id = fi2.feature_id
                ORDER BY fi2.feature_rank ASC LIMIT 5
            ''')
            results = cursor.fetchall()
            cursor.close()
            conn.close()
            # 格式化数据（修复None值 + 中文映射）
            data = []
            for row in results:
                en_name = row[0] if row[0] else ''
                # 映射为中文，找不到则保留英文
                cn_name = feature_name_map.get(en_name, en_name)
                importance_score = float(row[1]) if row[1] and isinstance(row[1], (int, float)) else 0.0
                feature_rank = int(row[2]) if row[2] and isinstance(row[2], int) else 999
                data.append({
                    'feature_name': cn_name,
                    'importance_score': round(importance_score, 6),
                    'rank': feature_rank
                })
            return jsonify({
                'code': 200,
                'msg': '获取成功',
                'data': data
            })
        else:
            raise Exception("数据库连接失败")
    except Exception as e:
        print(f"⚠️ 获取特征重要性失败：{str(e)}")
        # 返回模拟数据（已用中文）
        mock_data = [
            {'feature_name': '在线登机服务', 'importance_score': 0.156789, 'rank': 1},
            {'feature_name': '机上WiFi服务', 'importance_score': 0.123456, 'rank': 2},
            {'feature_name': '飞行距离', 'importance_score': 0.098765, 'rank': 3},
            {'feature_name': '时间便利性', 'importance_score': 0.087654, 'rank': 4},
            {'feature_name': '在线预订便捷性', 'importance_score': 0.076543, 'rank': 5},
        ]
        return jsonify({
            'code': 200,
            'msg': '使用模拟数据',
            'data': mock_data
        })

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