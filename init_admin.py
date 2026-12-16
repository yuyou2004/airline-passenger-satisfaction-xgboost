import pymysql
from datetime import datetime
from werkzeug.security import generate_password_hash

from config import ADMIN_PASSWORD, ADMIN_USERNAME, MYSQL_CONFIG

# 数据库凭据和管理员账号由 config.py 从 .env / 环境变量读取

def create_admin_account():
    """创建管理员账号（如果不存在）"""
    # 1. 连接数据库
    conn = None
    try:
        conn = pymysql.connect(**MYSQL_CONFIG)
        cursor = conn.cursor()
        
        # 2. 检查是否已存在同名管理员（避免重复创建）
        cursor.execute('SELECT id FROM users WHERE username = %s AND role = "admin"', (ADMIN_USERNAME,))
        existing_admin = cursor.fetchone()
        
        if existing_admin:
            print(f"✅ 管理员账号 {ADMIN_USERNAME} 已存在，无需重复创建")
            return
        
        # 3. 生成密码（重要：和app.py的密码存储方式保持一致）
        # 情况1：如果你的app.py中密码是明文存储（未加密），用这行
        # hashed_password = ADMIN_PASSWORD
        
        # 情况2：如果你的app.py中密码用了werkzeug加密（推荐），用这行
        hashed_password = generate_password_hash(ADMIN_PASSWORD, method='pbkdf2:sha256')
        
        # 4. 插入管理员账号（role固定为admin）
        cursor.execute('''
            INSERT INTO users (username, password, role, create_time)
            VALUES (%s, %s, %s, %s)
        ''', (
            ADMIN_USERNAME,
            hashed_password,
            'admin',  # 角色强制为管理员
            datetime.now()
        ))
        
        conn.commit()
        print(f"🎉 管理员账号创建成功！")
        print(f"   用户名：{ADMIN_USERNAME}")
        print("   初始密码来自环境变量 ADMIN_PASSWORD，出于安全考虑不再打印。")
        
    except Exception as e:
        print(f"❌ 创建管理员失败：{str(e)}")
        if conn:
            conn.rollback()  # 出错时回滚
    finally:
        if conn:
            cursor.close()
            conn.close()

if __name__ == '__main__':
    create_admin_account()