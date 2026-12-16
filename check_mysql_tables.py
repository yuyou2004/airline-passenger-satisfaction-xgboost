import pandas as pd
import pymysql
import matplotlib.pyplot as plt
import sys
import os
from config import MYSQL_CONFIG

# 解决中文显示和输出编码问题
plt.rcParams['font.sans-serif'] = ['SimHei']
plt.rcParams['axes.unicode_minus'] = False
sys.stdout.reconfigure(encoding='utf-8')

# MySQL 配置由 config.py 从 .env / 环境变量读取

# 1. 纯pymysql连接数据库，获取12张表的完整信息
def get_mysql_tables_info():
    # 建立连接
    conn = pymysql.connect(**MYSQL_CONFIG)
    cursor = conn.cursor()
    
    try:
        # 1. 获取所有表格名称（按创建顺序排序）
        cursor.execute("SHOW TABLES")
        tables = cursor.fetchall()
        table_names = [t[0] for t in tables]
        
        # 2. 定义12张核心表的中文名称映射（新增批量预测相关表）
        table_cn_mapping = {
            'system_info': '系统基础信息',
            'data_source': '数据源信息',
            'model_list': '模型清单',
            'model_metrics': '模型评估指标',
            'model_params': '模型参数',
            'xgb_best_params': 'XGBoost最优参数',
            'feature_info': '特征信息',
            'feature_importance': '特征重要性',
            'test_dataset': '测试集数据',
            'predict_records': '预测记录',
            'batch_predict_records': '批量预测主记录',  # 新增
            'batch_predict_details': '批量预测详情',      # 新增
            'test_data': '旧测试集数据'  # 兼容残留的旧表
        }
        
        # 3. 统计每张表的详细信息
        table_stats = []
        table_data_dict = {}
        
        for table in table_names:
            # 获取表的列名和结构
            cursor.execute(f"DESCRIBE {table}")
            columns = cursor.fetchall()
            col_names = [col[0] for col in columns]
            col_count = len(col_names)
            
            # 获取表的行数
            cursor.execute(f"SELECT COUNT(*) FROM {table}")
            row_count = cursor.fetchone()[0]
            
            # 获取表的前5行数据（处理大表时限制行数）
            cursor.execute(f"SELECT * FROM {table} LIMIT 5")
            rows = cursor.fetchall()
            df = pd.DataFrame(rows, columns=col_names)
            
            # 保存统计信息
            table_stats.append({
                '表名': table,
                '中文名称': table_cn_mapping.get(table, table),
                '行数': row_count,
                '列数': col_count,
                '列名': ', '.join(col_names)
            })
            table_data_dict[table] = df
        
        return table_names, table_stats, table_data_dict, table_cn_mapping
    
    finally:
        # 确保关闭连接
        cursor.close()
        conn.close()

# 2. 可视化12张表的统计信息（适配新增表）
def visualize_tables(table_stats, table_cn_mapping):
    # 准备可视化数据（更新为12张核心表）
    core_tables = [
        'system_info', 'data_source', 'model_list', 'model_metrics',
        'model_params', 'xgb_best_params', 'feature_info', 'feature_importance',
        'test_dataset', 'predict_records', 'batch_predict_records', 'batch_predict_details'
    ]
    core_stats = [s for s in table_stats if s['表名'] in core_tables]
    
    table_names = [s['表名'] for s in core_stats]
    row_counts = [s['行数'] for s in core_stats]
    col_counts = [s['列数'] for s in core_stats]
    table_labels = [s['中文名称'] for s in core_stats]
    
    # 创建2行2列的可视化图表（优化布局适配12个标签）
    fig, ((ax1, ax2), (ax3, ax4)) = plt.subplots(2, 2, figsize=(18, 14))
    
    # 子图1：行数对比（柱状图，优化标签旋转角度）
    colors = ['#1f77b4', '#ff7f0e', '#2ca02c', '#d62728', '#9467bd', 
              '#8c564b', '#e377c2', '#7f7f7f', '#bcbd22', '#17becf',
              '#aec7e8', '#ffbb78']  # 新增2个颜色适配12张表
    ax1.bar(table_labels, row_counts, color=colors)
    ax1.set_title('数据库12张核心表行数对比', fontsize=14, pad=10)
    ax1.set_ylabel('行数', fontsize=12)
    ax1.tick_params(axis='x', rotation=60)  # 增大旋转角度避免标签重叠
    ax1.grid(axis='y', alpha=0.3)
    # 标注数值（适配不同数量级的行数）
    for i, v in enumerate(row_counts):
        ax1.text(i, v + max(row_counts)*0.01, str(v), ha='center', va='bottom', fontsize=8)
    
    # 子图2：列数对比（柱状图）
    ax2.bar(table_labels, col_counts, color=colors)
    ax2.set_title('数据库12张核心表列数对比', fontsize=14, pad=10)
    ax2.set_ylabel('列数', fontsize=12)
    ax2.tick_params(axis='x', rotation=60)
    ax2.grid(axis='y', alpha=0.3)
    # 标注数值
    for i, v in enumerate(col_counts):
        ax2.text(i, v + max(col_counts)*0.05, str(v), ha='center', va='bottom', fontsize=8)
    
    # 子图3：行数分布（饼图，展示数据占比）
    # 合并小行数的表，提升可读性
    row_threshold = 100
    large_rows = [(s['中文名称'], s['行数']) for s in core_stats if s['行数'] >= row_threshold]
    small_rows_sum = sum([s['行数'] for s in core_stats if s['行数'] < row_threshold])
    if small_rows_sum > 0:
        large_rows.append(('其他表合计', small_rows_sum))
    
    pie_labels = [item[0] for item in large_rows]
    pie_sizes = [item[1] for item in large_rows]
    ax3.pie(pie_sizes, labels=pie_labels, autopct='%1.1f%%', startangle=90)
    ax3.set_title('核心表数据行数占比', fontsize=14, pad=10)
    
    # 子图4：列数分布（横向柱状图）
    ax4.barh(table_labels, col_counts, color=colors)
    ax4.set_title('数据库12张核心表列数分布', fontsize=14, pad=10)
    ax4.set_xlabel('列数', fontsize=12)
    ax4.grid(axis='x', alpha=0.3)
    # 标注数值
    for i, v in enumerate(col_counts):
        ax4.text(v + max(col_counts)*0.01, i, str(v), ha='left', va='center', fontsize=8)
    
    # 调整布局并保存
    plt.tight_layout()
    plt.savefig('mysql_12_tables_visualization.png', dpi=150, bbox_inches='tight')
    plt.close()
    
    # 保存详细统计CSV（含中文名称，更新文件名）
    stats_df = pd.DataFrame(table_stats)
    stats_df.to_csv('mysql_12_tables_stats.csv', index=False, encoding='utf-8-sig')

# 3. 打印12张表的详细信息（适配新增表）
def print_table_details(table_names, table_stats, table_data_dict):
    print(f"📊 数据库 {MYSQL_CONFIG['db']} 完整信息：")
    print(f"   总表格数：{len(table_names)}")
    print(f"   核心12表：{['system_info', 'data_source', 'model_list', 'model_metrics', 'model_params', 'xgb_best_params', 'feature_info', 'feature_importance', 'test_dataset', 'predict_records', 'batch_predict_records', 'batch_predict_details']}")
    print("-" * 120)  # 加宽分隔线适配更多列
    
    # 按核心表优先的顺序打印（新增批量预测表）
    print_order = [
        'system_info', 'data_source', 'model_list', 'model_metrics',
        'model_params', 'xgb_best_params', 'feature_info', 'feature_importance',
        'test_dataset', 'predict_records', 'batch_predict_records', 'batch_predict_details'
    ]
    # 补充其他表
    print_order += [t for t in table_names if t not in print_order]
    
    for table in print_order:
        # 找到对应统计信息
        stat = next(s for s in table_stats if s['表名'] == table)
        data = table_data_dict[table]
        
        print(f"\n📋 表 {table}（{stat['中文名称']}）：")
        print(f"   📏 行数：{stat['行数']} | 列数：{stat['列数']}")
        print(f"   📎 列名：{stat['列名']}")
        print(f"   📈 前5行数据：")
        # 格式化输出数据（避免换行混乱）
        pd.set_option('display.max_columns', None)
        pd.set_option('display.width', 1200)  # 加宽显示宽度
        pd.set_option('display.max_rows', 5)
        print(data)
        print("-" * 120)

# 主函数
def main():
    print("🚀 开始检查并可视化MySQL数据库12张核心表格...\n")
    
    try:
        # 1. 获取表格信息
        table_names, table_stats, table_data_dict, table_cn_mapping = get_mysql_tables_info()
        
        # 2. 打印详细信息
        print_table_details(table_names, table_stats, table_data_dict)
        
        # 3. 生成可视化和统计文件
        visualize_tables(table_stats, table_cn_mapping)
        
        print("\n🎉 所有操作完成！生成以下文件：")
        print(f"   📄 详细统计文件：{os.path.abspath('mysql_12_tables_stats.csv')}")
        print(f"   🖼️ 可视化图表：{os.path.abspath('mysql_12_tables_visualization.png')}")
        
    except Exception as e:
        print(f"\n❌ 执行出错：{str(e)}")
        # 常见错误提示
        if 'Access denied' in str(e):
            print("💡 提示：MySQL用户名/密码错误，或root权限不足")
        elif 'Can\'t connect to MySQL server' in str(e):
            print("💡 提示：MySQL服务未启动，或端口/主机错误")
        elif 'Unknown database' in str(e):
            print("💡 提示：先运行mysql_db.py创建airline_satisfaction数据库")
        else:
            print("💡 如需快速查看，可直接用MySQL Workbench/Navicat连接")

if __name__ == '__main__':
    main()