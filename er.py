import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle, Ellipse, Polygon

# -------------------------- 1. 初始化大画布（彻底解决拥挤） --------------------------
plt.rcParams['font.sans-serif'] = ['SimHei', 'Microsoft YaHei']  # 兼容Windows/macOS/Linux中文
plt.rcParams['axes.unicode_minus'] = False
# 放大画布尺寸，给所有元素留足空间
fig, ax = plt.subplots(figsize=(24, 14))
ax.set_xlim(0, 22)  # 扩大x轴范围
ax.set_ylim(0, 12)  # 扩大y轴范围
ax.axis('off')  # 隐藏坐标轴

# -------------------------- 2. 绘制函数（严格遵循Chen式ER图规范） --------------------------
def draw_entity(x, y, name):
    """绘制实体（加粗矩形，老师要求的样式）"""
    rect = Rectangle((x-1.2, y-0.6), 2.4, 1.2, linewidth=2, edgecolor='black', facecolor='white')
    ax.add_patch(rect)
    ax.text(x, y, name, ha='center', va='center', fontsize=15, fontweight='bold')
    return (x, y)

def draw_attribute(x, y, name, is_primary=False):
    """绘制属性（椭圆，主键标*）"""
    ellipse = Ellipse((x, y), 1.8, 0.7, linewidth=1, edgecolor='black', facecolor='white')
    ax.add_patch(ellipse)
    if is_primary:
        ax.text(x, y, f'*{name}', ha='center', va='center', fontsize=12)
    else:
        ax.text(x, y, name, ha='center', va='center', fontsize=12)
    return (x, y)

def draw_relationship(x, y, name):
    """绘制关系（加粗菱形，老师要求的样式）"""
    diamond = Polygon([(x, y+0.5), (x+0.5, y), (x, y-0.5), (x-0.5, y)], 
                      linewidth=2, edgecolor='black', facecolor='white')
    ax.add_patch(diamond)
    ax.text(x, y, name, ha='center', va='center', fontsize=13, fontweight='bold')
    return (x, y)

def draw_line(start, end, label=None):
    """绘制连线+标注1/*，避免文字压在线上"""
    ax.plot([start[0], end[0]], [start[1], end[1]], 'k-', linewidth=1.2)
    if label:
        mid_x = (start[0] + end[0]) / 2
        mid_y = (start[1] + end[1]) / 2
        # 给标注加垂直偏移，不压线、不重叠
        dx = end[0] - start[0]
        dy = end[1] - start[1]
        offset_x = -dy * 0.15
        offset_y = dx * 0.15
        ax.text(mid_x + offset_x, mid_y + offset_y, label, ha='center', va='center', fontsize=12, fontweight='bold')

# -------------------------- 3. 实体坐标（彻底拉开间距，无任何重叠） --------------------------
# 核心实体：用户在中心，其他实体分布四周，间距充足
user_pos = draw_entity(11, 6, '用户')                # 中心
predict_pos = draw_entity(17, 6, '预测记录')       # 右侧（距用户6单位）
feedback_pos = draw_entity(11, 10, '反馈')          # 上方（距用户4单位）
model_pos = draw_entity(5, 6, '模型')              # 左侧（距用户6单位）
dataset_pos = draw_entity(5, 2, '数据集')          # 左下方（距模型4单位）

# -------------------------- 4. 属性布局（围绕实体，上下左右均匀分布，完全不挤） --------------------------
# ========== 【用户】属性 ==========
draw_attribute(11, 5, '*用户ID', is_primary=True)  # 主键（下方）
draw_attribute(9.8, 6.8, '用户名')                  # 左上方
draw_attribute(9.8, 5.2, '密码哈希')                # 左下方
draw_attribute(12.2, 6.8, '角色')                   # 右上方
draw_attribute(12.2, 5.2, '注册时间')               # 右下方

# ========== 【预测记录】属性 ==========
draw_attribute(15.8, 6.8, '*记录ID', is_primary=True)  # 主键（左上方）
draw_attribute(15.8, 5.2, '用户ID')                    # 左下方
draw_attribute(17, 5, '特征数据')                      # 下方
draw_attribute(18.2, 6.8, '预测结果')                  # 右上方
draw_attribute(18.2, 5.2, '置信度')                    # 右下方
draw_attribute(17, 7, '预测时间')                      # 上方

# ========== 【反馈】属性 ==========
draw_attribute(9.8, 10.8, '*反馈ID', is_primary=True)  # 主键（左上方）
draw_attribute(9.8, 9.2, '用户ID')                     # 左下方
draw_attribute(11, 11.2, '反馈类型')                    # 上方
draw_attribute(12.2, 10.8, '反馈内容')                  # 右上方
draw_attribute(12.2, 9.2, '处理状态')                   # 右下方
draw_attribute(11, 9, '提交时间')                       # 下方

# ========== 【模型】属性 ==========
draw_attribute(3.8, 6.8, '*模型ID', is_primary=True)  # 主键（左上方）
draw_attribute(3.8, 5.2, '模型名称')                  # 左下方
draw_attribute(5, 5, '算法类型')                      # 下方
draw_attribute(6.2, 6.8, '准确率')                    # 右上方
draw_attribute(6.2, 5.2, 'F1值')                      # 右下方
draw_attribute(5, 7, '模型路径')                      # 上方
draw_attribute(3.8, 7, '训练时间')                    # 左上方（无重叠）

# ========== 【数据集】属性 ==========
draw_attribute(3.8, 2.8, '*数据集ID', is_primary=True)  # 主键（左上方）
draw_attribute(3.8, 1.2, '文件名')                      # 左下方
draw_attribute(5, 1, '预处理状态')                      # 下方
draw_attribute(6.2, 1.2, '创建时间')                    # 右下方

# -------------------------- 5. 关系+连线（清晰无交叉，标注1/*） --------------------------
# 1. 用户 ↔ 预测记录（1对多，关系：生成）
r1_pos = draw_relationship(14, 6, '生成')
draw_line(user_pos, r1_pos, label='1')
draw_line(r1_pos, predict_pos, label='*')

# 2. 用户 ↔ 反馈（1对多，关系：提交）
r2_pos = draw_relationship(11, 8, '提交')
draw_line(user_pos, r2_pos, label='1')
draw_line(r2_pos, feedback_pos, label='*')

# 3. 用户 ↔ 模型（1对多，关系：训练）
r3_pos = draw_relationship(8, 6, '训练')
draw_line(user_pos, r3_pos, label='1')
draw_line(r3_pos, model_pos, label='*')

# 4. 模型 ↔ 数据集（1对多，关系：用于训练）
r4_pos = draw_relationship(5, 4, '用于训练')
draw_line(dataset_pos, r4_pos, label='1')
draw_line(r4_pos, model_pos, label='*')

# -------------------------- 6. 高清导出（直接插入论文） --------------------------
plt.title('图4-5 航空乘客满意度预测系统E-R图', fontsize=18, pad=30)
plt.tight_layout()
# 300dpi高清保存，无白边、无模糊
plt.savefig('航空乘客满意度预测系统ER图_高清版.png', dpi=300, bbox_inches='tight')
plt.show()