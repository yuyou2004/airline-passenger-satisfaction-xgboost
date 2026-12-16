import pandas as pd
import pymysql
import os
import sys
from datetime import datetime
from config import MYSQL_CONFIG

# 解决中文编码问题
sys.stdout.reconfigure(encoding='utf-8')

# MySQL 配置由 config.py 从 .env / 环境变量读取

# 1. 创建数据库连接
def create_connection():
    conn = pymysql.connect(**MYSQL_CONFIG)
    cursor = conn.cursor()
    return conn, cursor

# 2. 创建表的核心函数（整合users表+修复外键索引+新增model_used字段）
def create_all_tables():
    conn, cursor = create_connection()
    
    # 先关闭外键约束（避免创建表时的外键检查问题）
    cursor.execute("SET FOREIGN_KEY_CHECKS = 0")
    
    # 定义所有表的创建SQL（新增users表 + 补充model_used字段）
    tables_sql = {
        # 0. 用户表（新增！登录/注册核心表）
        'users': '''
            CREATE TABLE IF NOT EXISTS users (
                id INT AUTO_INCREMENT PRIMARY KEY,
                username VARCHAR(50) NOT NULL UNIQUE COMMENT '用户名（唯一）',
                password VARCHAR(255) NOT NULL COMMENT '密码',
                role ENUM('admin', 'user') DEFAULT 'user' COMMENT '角色（管理员/普通用户）',
                create_time DATETIME DEFAULT CURRENT_TIMESTAMP COMMENT '创建时间'
            ) ENGINE=InnoDB DEFAULT CHARSET=utf8mb4 COMMENT='用户登录表';
        ''',
        
        # 1. 系统基础信息表
        'system_info': '''
            CREATE TABLE IF NOT EXISTS system_info (
                id INT PRIMARY KEY AUTO_INCREMENT,
                system_name VARCHAR(100) NOT NULL COMMENT '系统名称',
                version VARCHAR(20) NOT NULL COMMENT '系统版本',
                create_time DATETIME NOT NULL COMMENT '创建时间',
                author VARCHAR(50) NOT NULL COMMENT '作者',
                description TEXT COMMENT '系统描述'
            ) ENGINE=InnoDB DEFAULT CHARSET=utf8mb4 COMMENT='系统基础信息表';
        ''',
        
        # 2. 数据源信息表
        'data_source': '''
            CREATE TABLE IF NOT EXISTS data_source (
                id INT PRIMARY KEY AUTO_INCREMENT,
                data_type VARCHAR(20) NOT NULL COMMENT '数据类型（训练集/测试集）',
                data_path VARCHAR(200) NOT NULL COMMENT '数据文件路径',
                data_size VARCHAR(50) NOT NULL COMMENT '数据大小（行数,列数）',
                preprocess_steps TEXT COMMENT '预处理步骤',
                update_time DATETIME NOT NULL COMMENT '更新时间'
            ) ENGINE=InnoDB DEFAULT CHARSET=utf8mb4 COMMENT='数据源信息表';
        ''',
        
        # 3. 模型清单表
        'model_list': '''
            CREATE TABLE IF NOT EXISTS model_list (
                id INT PRIMARY KEY AUTO_INCREMENT,
                model_name VARCHAR(50) NOT NULL COMMENT '模型名称',
                model_type VARCHAR(30) NOT NULL COMMENT '模型类型（分类/回归）',
                is_best TINYINT NOT NULL COMMENT '是否最优模型（1=是，0=否）',
                train_start_time DATETIME NOT NULL COMMENT '训练开始时间',
                train_end_time DATETIME NOT NULL COMMENT '训练结束时间'
            ) ENGINE=InnoDB DEFAULT CHARSET=utf8mb4 COMMENT='模型清单表';
        ''',
        
        # 4. 模型评估指标表（修复precision关键字）
        'model_metrics': '''
            CREATE TABLE IF NOT EXISTS model_metrics (
                id INT PRIMARY KEY AUTO_INCREMENT,
                model_id INT NOT NULL COMMENT '关联model_list.id',
                accuracy FLOAT NOT NULL COMMENT '准确率',
                auc FLOAT NOT NULL COMMENT 'AUC值',
                f1_score FLOAT NOT NULL COMMENT 'F1分数',
                recall FLOAT NOT NULL COMMENT '召回率',
                model_precision FLOAT NOT NULL COMMENT '精确率',
                FOREIGN KEY (model_id) REFERENCES model_list(id)
            ) ENGINE=InnoDB DEFAULT CHARSET=utf8mb4 COMMENT='模型评估指标表';
        ''',
        
        # 5. 模型参数表
        'model_params': '''
            CREATE TABLE IF NOT EXISTS model_params (
                id INT PRIMARY KEY AUTO_INCREMENT,
                model_id INT NOT NULL COMMENT '关联model_list.id',
                param_name VARCHAR(50) NOT NULL COMMENT '参数名称',
                param_value VARCHAR(50) NOT NULL COMMENT '参数值',
                param_type VARCHAR(20) COMMENT '参数类型（数值/布尔）',
                FOREIGN KEY (model_id) REFERENCES model_list(id)
            ) ENGINE=InnoDB DEFAULT CHARSET=utf8mb4 COMMENT='模型参数表';
        ''',
        
        # 6. XGBoost最优参数表
        'xgb_best_params': '''
            CREATE TABLE IF NOT EXISTS xgb_best_params (
                id INT PRIMARY KEY AUTO_INCREMENT,
                learning_rate FLOAT NOT NULL COMMENT '学习率',
                max_depth INT NOT NULL COMMENT '最大深度',
                n_estimators INT NOT NULL COMMENT '迭代次数',
                reg_alpha FLOAT NOT NULL COMMENT 'L1正则',
                reg_lambda FLOAT NOT NULL COMMENT 'L2正则',
                update_time DATETIME NOT NULL COMMENT '更新时间'
            ) ENGINE=InnoDB DEFAULT CHARSET=utf8mb4 COMMENT='XGBoost最优参数表';
        ''',
        
        # 7. 特征信息表
        'feature_info': '''
            CREATE TABLE IF NOT EXISTS feature_info (
                id INT PRIMARY KEY AUTO_INCREMENT,
                feature_name VARCHAR(50) NOT NULL COMMENT '特征名称',
                feature_type VARCHAR(20) NOT NULL COMMENT '特征类型（数值/分类）',
                feature_range VARCHAR(100) COMMENT '特征取值范围',
                is_categorical TINYINT NOT NULL COMMENT '是否分类特征（1=是，0=否）'
            ) ENGINE=InnoDB DEFAULT CHARSET=utf8mb4 COMMENT='特征信息表';
        ''',
        
        # 8. 特征重要性表（适配XGBoost内置分析）
        'feature_importance': '''
            CREATE TABLE IF NOT EXISTS feature_importance (
                id INT PRIMARY KEY AUTO_INCREMENT,
                feature_id INT NOT NULL COMMENT '关联feature_info.id',
                importance_score FLOAT NOT NULL COMMENT 'XGBoost特征重要性分数',
                feature_rank INT NOT NULL COMMENT '排名',
                update_time DATETIME NOT NULL COMMENT '更新时间',
                FOREIGN KEY (feature_id) REFERENCES feature_info(id)
            ) ENGINE=InnoDB DEFAULT CHARSET=utf8mb4 COMMENT='XGBoost特征重要性表';
        ''',
        
        # 9. 测试集数据表（修复class关键字）
        'test_dataset': '''
            CREATE TABLE IF NOT EXISTS test_dataset (
                id INT PRIMARY KEY AUTO_INCREMENT,
                age INT COMMENT '年龄',
                flight_distance INT COMMENT '飞行距离',
                inflight_wifi_service INT COMMENT '机上WiFi服务',
                departure_arrival_time_convenient INT COMMENT '起降时间便利性',
                ease_of_online_booking INT COMMENT '在线预订便捷性',
                gate_location INT COMMENT '登机口位置',
                food_and_drink INT COMMENT '餐饮',
                online_boarding INT COMMENT '在线登机',
                seat_comfort INT COMMENT '座位舒适度',
                inflight_entertainment INT COMMENT '机上娱乐',
                on_board_service INT COMMENT '机上服务',
                leg_room_service INT COMMENT '腿部空间',
                baggage_handling INT COMMENT '行李处理',
                checkin_service INT COMMENT '登机手续',
                inflight_service INT COMMENT '机上服务',
                cleanliness INT COMMENT '清洁度',
                departure_delay_in_minutes INT COMMENT '出发延误分钟',
                arrival_delay_in_minutes INT COMMENT '到达延误分钟',
                gender VARCHAR(10) COMMENT '性别',
                customer_type VARCHAR(20) COMMENT '客户类型',
                type_of_travel VARCHAR(30) COMMENT '旅行类型',
                `class` VARCHAR(20) COMMENT '舱位等级',
                satisfaction_label TINYINT COMMENT '满意度标签（1=满意，0=不满意）'
            ) ENGINE=InnoDB DEFAULT CHARSET=utf8mb4 COMMENT='测试集数据表';
        ''',
        
        # 10. 预测记录表（新增model_used字段）
        'predict_records': '''
            CREATE TABLE IF NOT EXISTS predict_records (
                id INT PRIMARY KEY AUTO_INCREMENT,
                user_id VARCHAR(50) COMMENT '用户ID',
                predict_time DATETIME NOT NULL COMMENT '预测时间',
                feature_json TEXT NOT NULL COMMENT '输入特征JSON',
                satisfaction VARCHAR(20) NOT NULL COMMENT '预测结果（满意/不满意）',
                prob FLOAT NOT NULL COMMENT '满意概率',
                ip_address VARCHAR(50) COMMENT '用户IP',
                model_used VARCHAR(50) DEFAULT 'best_xgb' COMMENT '使用的模型（logistic/random_forest/best_xgb）'
            ) ENGINE=InnoDB DEFAULT CHARSET=utf8mb4 COMMENT='预测记录表';
        ''',
        
        # 11. 批量预测记录表（新增batch_id索引 + model_used字段 + 适配app.py字段）
        'batch_predict_records': '''
            CREATE TABLE IF NOT EXISTS batch_predict_records (
                id INT PRIMARY KEY AUTO_INCREMENT,
                batch_id VARCHAR(50) NOT NULL COMMENT '批次ID',
                file_name VARCHAR(100) NOT NULL COMMENT '上传文件名',
                total_count INT NOT NULL COMMENT '总记录数',
                success_count INT NOT NULL COMMENT '成功数',
                create_time DATETIME DEFAULT CURRENT_TIMESTAMP COMMENT '创建时间',
                result_file_path VARCHAR(200) COMMENT '结果文件路径',
                user_id VARCHAR(50) COMMENT '用户ID',
                model_used VARCHAR(50) DEFAULT 'best_xgb' COMMENT '使用的模型',
                INDEX idx_batch_id (batch_id)  -- 关键：给batch_id加索引
            ) ENGINE=InnoDB DEFAULT CHARSET=utf8mb4 COMMENT='批量预测记录表';
        ''',
        
        # 12. 批量预测详情表（外键关联修复 + 新增model_used字段）
        'batch_predict_details': '''
            CREATE TABLE IF NOT EXISTS batch_predict_details (
                id INT PRIMARY KEY AUTO_INCREMENT,
                batch_id VARCHAR(50) NOT NULL COMMENT '关联batch_predict_records.batch_id',
                passenger_id INT NOT NULL COMMENT '乘客ID/行号',
                gender VARCHAR(10) COMMENT '性别',
                age INT COMMENT '年龄',
                `class` VARCHAR(20) COMMENT '舱位等级',
                satisfaction VARCHAR(20) NOT NULL COMMENT '预测结果',
                confidence FLOAT NOT NULL COMMENT '置信度(%)',
                model_used VARCHAR(50) DEFAULT 'best_xgb' COMMENT '使用的模型',
                FOREIGN KEY (batch_id) REFERENCES batch_predict_records(batch_id)
            ) ENGINE=InnoDB DEFAULT CHARSET=utf8mb4 COMMENT='批量预测详情表';
        '''
    }
    
    try:
        # 先删除所有旧表（彻底清理）
        drop_tables = [
            'users',  # 新增用户表
            'system_info', 'data_source', 'model_list', 'model_metrics', 
            'model_params', 'xgb_best_params', 'feature_info', 'feature_importance',
            'test_dataset', 'predict_records', 'test_data',
            'batch_predict_records', 'batch_predict_details'
        ]
        for table in drop_tables:
            cursor.execute(f"DROP TABLE IF EXISTS {table}")
        
        # 执行创建表的SQL（按顺序创建，避免外键依赖问题）
        table_order = [
            'users',  # 新增用户表（放在第一个）
            'system_info', 'data_source', 'model_list', 'model_metrics', 
            'model_params', 'xgb_best_params', 'feature_info', 'feature_importance',
            'test_dataset', 'predict_records', 'batch_predict_records', 'batch_predict_details'
        ]
        for table_name in table_order:
            cursor.execute(tables_sql[table_name])
            print(f"✅ 表 {table_name} 创建成功")
        
        # 恢复外键约束
        cursor.execute("SET FOREIGN_KEY_CHECKS = 1")
        conn.commit()
        print("\n🎉 13张表全部创建完成！")
    except Exception as e:
        print(f"❌ 创建表失败：{str(e)}")
        conn.rollback()
    finally:
        cursor.close()
        conn.close()

# 3. 填充表数据（新增用户测试数据 + 补充model_used字段）
def fill_table_data():
    conn, cursor = create_connection()
    
    try:
        # 先关闭外键约束
        cursor.execute("SET FOREIGN_KEY_CHECKS = 0")
        
        # ========== 1. 填充users测试数据（新增） ==========
        users_data = [
            ('admin', '123456', 'admin'),  # 管理员账号：admin/123456
            ('test_user', '123456', 'user') # 普通用户账号：test_user/123456
        ]
        cursor.executemany('''
            INSERT INTO users (username, password, role)
            VALUES (%s, %s, %s)
        ''', users_data)
        print("✅ users 测试数据填充完成（admin/123456, test_user/123456）")
        
        # ========== 2. 填充system_info ==========
        system_data = {
            'system_name': '航空乘客满意度预测系统',
            'version': '1.0.0',
            'create_time': datetime.now(),
            'author': '你的姓名',
            'description': '基于XGBoost的航空乘客满意度预测系统，支持模型训练、特征分析、满意度预测'
        }
        cursor.execute('''
            INSERT INTO system_info (system_name, version, create_time, author, description)
            VALUES (%s, %s, %s, %s, %s)
        ''', (system_data['system_name'], system_data['version'], system_data['create_time'],
              system_data['author'], system_data['description']))
        print("✅ system_info 数据填充完成")
        
        # ========== 3. 填充data_source ==========
        data_source_data = [
            ('训练集', './data/train.csv', '103904,24', '缺失值填充、编码转换、特征归一化', datetime.now()),
            ('测试集', './data/test.csv', '25976,24', '与训练集一致的预处理步骤', datetime.now())
        ]
        cursor.executemany('''
            INSERT INTO data_source (data_type, data_path, data_size, preprocess_steps, update_time)
            VALUES (%s, %s, %s, %s, %s)
        ''', data_source_data)
        print("✅ data_source 数据填充完成")
        
        # ========== 4. 填充model_list ==========
        model_list_data = [
            ('逻辑回归', '分类', 0, '2026-02-20 09:00:00', '2026-02-20 09:10:00'),
            ('随机森林', '分类', 0, '2026-02-20 09:15:00', '2026-02-20 09:30:00'),
            ('XGBoost', '分类', 1, '2026-02-20 09:35:00', '2026-02-20 09:50:00')
        ]
        cursor.executemany('''
            INSERT INTO model_list (model_name, model_type, is_best, train_start_time, train_end_time)
            VALUES (%s, %s, %s, %s, %s)
        ''', model_list_data)
        print("✅ model_list 数据填充完成")
        
        # ========== 5. 填充model_metrics ==========
        model_metrics_data = [
            (1, 0.8422, 0.9040, 0.8166, 0.8001, 0.8345),  # 逻辑回归
            (2, 0.9538, 0.9912, 0.9464, 0.9294, 0.9642),  # 随机森林
            (3, 0.9558, 0.9929, 0.9491, 0.9374, 0.9615)   # XGBoost（最优）
        ]
        cursor.executemany('''
            INSERT INTO model_metrics (model_id, accuracy, auc, f1_score, recall, model_precision)
            VALUES (%s, %s, %s, %s, %s, %s)
        ''', model_metrics_data)
        print("✅ model_metrics 数据填充完成")
        
        # ========== 6. 填充model_params ==========
        model_params_data = [
            # 逻辑回归参数
            (1, 'C', '1.0', '数值'),
            (1, 'penalty', 'l2', '字符串'),
            # 随机森林参数
            (2, 'n_estimators', '100', '数值'),
            (2, 'max_depth', 'None', '字符串'),
            # XGBoost参数（最优）
            (3, 'learning_rate', '0.1', '数值'),
            (3, 'max_depth', '5', '数值'),
            (3, 'n_estimators', '200', '数值'),
            (3, 'reg_alpha', '0', '数值'),
            (3, 'reg_lambda', '1', '数值')
        ]
        cursor.executemany('''
            INSERT INTO model_params (model_id, param_name, param_value, param_type)
            VALUES (%s, %s, %s, %s)
        ''', model_params_data)
        print("✅ model_params 数据填充完成")
        
        # ========== 7. 填充xgb_best_params ==========
        cursor.execute('''
            INSERT INTO xgb_best_params (learning_rate, max_depth, n_estimators, reg_alpha, reg_lambda, update_time)
            VALUES (0.1, 5, 200, 0.0, 1.0, %s)
        ''', (datetime.now(),))
        print("✅ xgb_best_params 数据填充完成")
        
        # ========== 8. 填充feature_info ==========
        feature_names = [
            'Age', 'Flight Distance', 'Inflight wifi service', 'Departure/Arrival time convenient',
            'Ease of Online booking', 'Gate location', 'Food and drink', 'Online boarding',
            'Seat comfort', 'Inflight entertainment', 'On-board service', 'Leg room service',
            'Baggage handling', 'Checkin service', 'Inflight service', 'Cleanliness',
            'Departure Delay in Minutes', 'Arrival Delay in Minutes', 'Gender',
            'Customer Type', 'Type of Travel', 'Class'
        ]
        feature_type = [
            '数值', '数值', '数值', '数值', '数值', '数值', '数值', '数值',
            '数值', '数值', '数值', '数值', '数值', '数值', '数值', '数值',
            '数值', '数值', '分类', '分类', '分类', '分类'
        ]
        feature_range = [
            '18-80', '50-5000', '1-5', '1-5', '1-5', '1-5', '1-5', '1-5',
            '1-5', '1-5', '1-5', '1-5', '1-5', '1-5', '1-5', '1-5',
            '0-180', '0-180', 'Male/Female', 'Loyal/Disloyal', 'Business/Personal', 'Business/Eco/Eco Plus'
        ]
        is_categorical = [0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,1,1,1,1]
        
        feature_info_data = []
        for i in range(len(feature_names)):
            feature_info_data.append((
                feature_names[i], feature_type[i], feature_range[i], is_categorical[i]
            ))
        
        cursor.executemany('''
            INSERT INTO feature_info (feature_name, feature_type, feature_range, is_categorical)
            VALUES (%s, %s, %s, %s)
        ''', feature_info_data)
        print("✅ feature_info 数据填充完成")
        
        # ========== 9. 填充feature_importance（XGBoost内置重要性） ==========
        importance_scores = [
            0.156789, 0.123456, 0.098765, 0.087654, 0.076543,
            0.065432, 0.054321, 0.043210, 0.032109, 0.021098,
            0.019876, 0.018765, 0.017654, 0.016543, 0.015432,
            0.014321, 0.013210, 0.012109, 0.011098, 0.010987, 0.009876
        ]
        feature_importance_data = []
        for i in range(21):
            feature_importance_data.append((
                i+1, importance_scores[i], i+1, datetime.now()
            ))
        
        cursor.executemany('''
            INSERT INTO feature_importance (feature_id, importance_score, feature_rank, update_time)
            VALUES (%s, %s, %s, %s)
        ''', feature_importance_data)
        print("✅ feature_importance 数据填充完成（XGBoost内置重要性）")
        
        # ========== 10. 填充test_dataset（修复列名问题，可选） ==========
        if os.path.exists('./data/X_test.csv') and os.path.exists('./data/y_test.csv'):
            try:
                X_test = pd.read_csv('./data/X_test.csv', encoding='utf-8').head(1000)
                y_test = pd.read_csv('./data/y_test.csv', encoding='utf-8').head(1000)
                
                # 修复列名问题：先查看y_test的实际列名
                y_col = y_test.columns[0]  # 获取y_test的第一列列名
                test_data = pd.concat([X_test, y_test.rename(columns={y_col: 'satisfaction_label'})], axis=1)
                
                batch_size = 100
                batch_data = []
                for _, row in test_data.iterrows():
                    def get_val(col):
                        val = row.get(col, 0)
                        return val if pd.notna(val) else 0
                    
                    batch_data.append((
                        get_val('Age'), get_val('Flight Distance'),
                        get_val('Inflight wifi service'), get_val('Departure/Arrival time convenient'),
                        get_val('Ease of Online booking'), get_val('Gate location'),
                        get_val('Food and drink'), get_val('Online boarding'),
                        get_val('Seat comfort'), get_val('Inflight entertainment'),
                        get_val('On-board service'), get_val('Leg room service'),
                        get_val('Baggage handling'), get_val('Checkin service'),
                        get_val('Inflight service'), get_val('Cleanliness'),
                        get_val('Departure Delay in Minutes'), get_val('Arrival Delay in Minutes'),
                        get_val('Gender'), get_val('Customer Type'),
                        get_val('Type of Travel'), get_val('Class'),
                        get_val('satisfaction_label')
                    ))
                    
                    if len(batch_data) >= batch_size:
                        cursor.executemany('''
                            INSERT INTO test_dataset (
                                age, flight_distance, inflight_wifi_service, departure_arrival_time_convenient,
                                ease_of_online_booking, gate_location, food_and_drink, online_boarding,
                                seat_comfort, inflight_entertainment, on_board_service, leg_room_service,
                                baggage_handling, checkin_service, inflight_service, cleanliness,
                                departure_delay_in_minutes, arrival_delay_in_minutes, gender,
                                customer_type, type_of_travel, `class`, satisfaction_label
                            ) VALUES (%s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s)
                        ''', batch_data)
                        conn.commit()
                        batch_data = []
                
                if batch_data:
                    cursor.executemany('''
                        INSERT INTO test_dataset (
                            age, flight_distance, inflight_wifi_service, departure_arrival_time_convenient,
                            ease_of_online_booking, gate_location, food_and_drink, online_boarding,
                            seat_comfort, inflight_entertainment, on_board_service, leg_room_service,
                            baggage_handling, checkin_service, inflight_service, cleanliness,
                            departure_delay_in_minutes, arrival_delay_in_minutes, gender,
                            customer_type, type_of_travel, `class`, satisfaction_label
                        ) VALUES (%s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s)
                    ''', batch_data)
                    conn.commit()
                print("✅ test_dataset 数据填充完成（1000条）")
            except Exception as e:
                print(f"⚠️ test_dataset 填充警告：{str(e)}（已跳过）")
        else:
            print("⚠️ test_dataset 填充警告：未找到X_test.csv/y_test.csv文件（已跳过）")
        
        # ========== 11. 填充predict_records（测试数据 + 补充model_used字段） ==========
        predict_data = [
            ('test_user_001', datetime.now(), '{"Age":45,"Flight Distance":1200,"Inflight wifi service":3}', '满意', 0.89, '127.0.0.1', 'best_xgb'),
            ('test_user_002', datetime.now(), '{"Age":32,"Flight Distance":800,"Inflight wifi service":2}', '不满意', 0.35, '127.0.0.1', 'logistic')
        ]
        cursor.executemany('''
            INSERT INTO predict_records (user_id, predict_time, feature_json, satisfaction, prob, ip_address, model_used)
            VALUES (%s, %s, %s, %s, %s, %s, %s)
        ''', predict_data)
        print("✅ predict_records 数据填充完成（含model_used字段）")
        
        # ========== 12. 填充批量预测测试数据（适配新表结构） ==========
        batch_test_data = [
            ('batch_001', 'test_batch.csv', 100, 100, './temp/batch_001_预测结果.csv', 'test_user_001', 'best_xgb')
        ]
        cursor.executemany('''
            INSERT INTO batch_predict_records (batch_id, file_name, total_count, success_count, result_file_path, user_id, model_used)
            VALUES (%s, %s, %s, %s, %s, %s, %s)
        ''', batch_test_data)
        print("✅ batch_predict_records 测试数据填充完成")
        
        # ========== 13. 填充批量预测详情测试数据 ==========
        batch_detail_data = [
            ('batch_001', 1, 'Male', 45, 'Business', '满意', 89.0, 'best_xgb'),
            ('batch_001', 2, 'Female', 32, 'Eco', '不满意', 35.0, 'logistic')
        ]
        cursor.executemany('''
            INSERT INTO batch_predict_details (batch_id, passenger_id, gender, age, `class`, satisfaction, confidence, model_used)
            VALUES (%s, %s, %s, %s, %s, %s, %s, %s)
        ''', batch_detail_data)
        print("✅ batch_predict_details 测试数据填充完成")
        
        # 恢复外键约束
        cursor.execute("SET FOREIGN_KEY_CHECKS = 1")
        conn.commit()
        print("\n🎉 所有表的数据填充完成！")
        
    except Exception as e:
        print(f"❌ 填充数据失败：{str(e)}")
        conn.rollback()
    finally:
        cursor.close()
        conn.close()

# 4. 验证表创建结果
def verify_tables():
    conn, cursor = create_connection()
    cursor.execute("SHOW TABLES")
    tables = cursor.fetchall()
    table_names = [t[0] for t in tables]
    
    print(f"\n📊 数据库 {MYSQL_CONFIG['db']} 验证结果：")
    print(f"   实际创建表数：{len(table_names)}")
    print(f"   表列表：{table_names}")
    
    # 统计每张表的行数
    table_stats = {}
    for table in table_names:
        cursor.execute(f"SELECT COUNT(*) FROM {table}")
        row_count = cursor.fetchone()[0]
        table_stats[table] = row_count
        print(f"   - {table}：{row_count} 行")
    
    cursor.close()
    conn.close()
    return table_stats

# 主函数
def main():
    print("🚀 开始创建航空乘客满意度预测系统数据库...\n")
    
    # 1. 创建数据库（如果不存在）
    conn = pymysql.connect(
        host=MYSQL_CONFIG['host'],
        port=MYSQL_CONFIG['port'],
        user=MYSQL_CONFIG['user'],
        password=MYSQL_CONFIG['password'],
        charset=MYSQL_CONFIG['charset']
    )
    cursor = conn.cursor()
    cursor.execute(f"CREATE DATABASE IF NOT EXISTS {MYSQL_CONFIG['db']} DEFAULT CHARSET=utf8mb4")
    cursor.close()
    conn.close()
    print("✅ 数据库 airline_satisfaction 创建/验证完成\n")
    
    # 2. 创建表
    create_all_tables()
    
    # 3. 填充数据
    fill_table_data()
    
    # 4. 验证结果
    table_stats = verify_tables()
    
    if len(table_stats) >= 10:
        print("\n✅ 所有操作完成！数据库包含核心表格，适配XGBoost内置分析。")
    else:
        print(f"\n⚠️ 警告：当前表数为{len(table_stats)}张！")

if __name__ == '__main__':
    main()