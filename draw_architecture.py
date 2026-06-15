"""
程序框架示意图 — 独立生成
"""
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import matplotlib.patches as patches
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch, Arc
import numpy as np
import os

plt.rcParams['font.sans-serif'] = ['SimHei', 'Microsoft YaHei', 'DejaVu Sans']
plt.rcParams['axes.unicode_minus'] = False

OUT = os.path.join(os.path.dirname(__file__), '实验结果')
os.makedirs(OUT, exist_ok=True)

fig, ax = plt.subplots(1, 1, figsize=(20, 14))
ax.set_xlim(0, 20)
ax.set_ylim(0, 14)
ax.axis('off')

# 配色
C_HEADER  = '#1B2631'
C_APP     = '#2E86C1'
C_CORE    = '#E67E22'
C_DATA    = '#27AE60'
C_RESULT  = '#8E44AD'
C_BOX_BG  = '#F8F9FA'
C_ARROW   = '#555'
C_TEXT    = '#2D3436'

def draw_box(ax, x, y, w, h, text, color, fontsize=11, bold=True, box_color=None):
    """画圆角矩形框"""
    if box_color is None:
        box_color = color
    rect = FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.3",
                           facecolor=color, edgecolor='white', alpha=0.15, lw=2)
    ax.add_patch(rect)
    rect_border = FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.3",
                                  facecolor='none', edgecolor=box_color, alpha=0.6, lw=1.5)
    ax.add_patch(rect_border)
    fontweight = 'bold' if bold else 'normal'
    ax.text(x + w/2, y + h/2, text, ha='center', va='center',
            fontsize=fontsize, fontweight=fontweight, color=color, alpha=0.9)

def draw_arrow(ax, x1, y1, x2, y2, color='#888', lw=1.5, style='->'):
    ax.annotate('', xy=(x2, y2), xytext=(x1, y1),
                arrowprops=dict(arrowstyle=style, color=color, lw=lw))

# ──── 标题 ────
ax.text(10, 13.5, '混合 PSO 微电网优化调度 — 程序框架总览',
        ha='center', fontsize=20, fontweight='bold', color=C_HEADER)

# ════════════════════ 第一层：用户交互层 ════════════════════
ax.text(0.3, 11.8, '用户交互层', fontsize=13, fontweight='bold', color=C_APP)

app_boxes = [
    (0.3, 10.5, 5.5, 1.0, 'run_demo.py\n基准函数快速对比', 10),
    (7.2, 10.5, 5.5, 1.0, 'pso_visualization.py\n粒子轨迹动画展示', 10),
    (14.1, 10.5, 5.5, 1.0, 'plot_results.py\n论文级综合可视化', 10),
]
for x, y, w, h, txt, fs in app_boxes:
    draw_box(ax, x, y, w, h, txt, C_APP, fs)

# 连接线：上层 → 中层
draw_arrow(ax, 3.05, 10.5, 5.0, 8.5, C_ARROW)
draw_arrow(ax, 9.95, 10.5, 9.95, 8.5, C_ARROW)
draw_arrow(ax, 16.85, 10.5, 15.0, 8.5, C_ARROW)

# ════════════════════ 第二层：算法核心层 ════════════════════
ax.text(0.3, 8.6, '算法核心层', fontsize=13, fontweight='bold', color=C_CORE)

# --- Standard PSO ---
draw_box(ax, 0.3, 6.8, 4.0, 1.6,
         'StandardPSO\n标准粒子群\nw=0.7 c1=2.0 c2=2.0\n全部粒子同质',
         C_CORE, 9.5, box_color=C_CORE)

# --- Hybrid PSO ---
draw_box(ax, 5.0, 6.8, 5.5, 1.6,
         'HybridPSO\n混合改进粒子群',
         C_CORE, 9.5, box_color=C_CORE)

# 三个子粒子类型
for i, (dx, label, color) in enumerate([
    (0.3, '普通\n(22个)', '#2980B9'),
    (2.0, '斥力\n(5个)', '#E74C3C'),
    (3.7, '哨兵\n(3个)', '#F39C12'),
]):
    draw_box(ax, 5.3+dx, 6.1, 1.5, 0.6, label, color, 8, box_color=color)

# --- 适应度函数 ---
draw_box(ax, 11.2, 6.8, 4.8, 1.6,
         '适应度函数\n决策变量: P_dg P_ch P_dis\nP_grid 自动平衡\n约束: SOC + 电网容量',
         C_CORE, 9, box_color=C_CORE)

# 连接
draw_arrow(ax, 4.3, 7.6, 5.0, 7.6, C_ARROW)
draw_arrow(ax, 10.5, 7.6, 11.2, 7.6, C_ARROW)

# --- 微电网数学模型 ---
draw_box(ax, 16.5, 6.8, 3.2, 1.6,
         '微电网模型\n目标: min F\nF = C_DG+C_ESS+C_grid',
         C_CORE, 9, box_color=C_CORE)
draw_arrow(ax, 16.0, 7.6, 16.5, 7.6, C_ARROW)

# ════════════════════ 第三层：数据层 ════════════════════
ax.text(0.3, 4.9, '数据与约束层', fontsize=13, fontweight='bold', color=C_DATA)

data_boxes = [
    (0.3, 3.5, 5.5, 1.2, 'microgrid_data.py\n光伏钟形 | 风电多峰\n负荷双峰 | 分时电价', C_DATA),
    (7.2, 3.5, 5.5, 1.2, '约束处理\n功率平衡: P_grid自动修复\nSOC: 平方惩罚 | 电网: 容量惩罚', C_DATA),
    (14.1, 3.5, 5.5, 1.2, '数据集 (JSON)\nmicrogrid_typical_day.json\nmicrogrid_seasons.json', C_DATA),
]
for x, y, w, h, txt, color in data_boxes:
    draw_box(ax, x, y, w, h, txt, color, 10)

# 连接线：中层 → 下层
draw_arrow(ax, 3.05, 6.8, 3.05, 4.7, C_ARROW)
draw_arrow(ax, 9.95, 6.8, 9.95, 4.7, C_ARROW)
draw_arrow(ax, 16.85, 6.8, 16.85, 4.7, C_ARROW)

# ════════════════════ 第四层：结果 ════════════════════
ax.text(0.3, 1.8, '实验结果输出', fontsize=13, fontweight='bold', color=C_RESULT)

result_files = [
    '01_收敛曲线对比', '02_粒子轨迹', '03_3D曲面', '04_高维对比',
    '05_微电网收敛', '06_调度方案', '07_综合可视化', '08_PCA搜索行为'
]
for i, name in enumerate(result_files):
    x = 0.3 + i * 2.45
    y = 0.5
    draw_box(ax, x, y, 2.2, 1.0, f'{name}.png', C_RESULT, 8, box_color=C_RESULT)

# 连接
for i in range(8):
    x = 0.3 + i * 2.45 + 1.1
    draw_arrow(ax, x, 3.5, x, 1.5, C_ARROW, lw=1)

# ──── 右侧流程箭头 ────
ax.text(19.7, 11.8, '流程', fontsize=10, color='#888', ha='center')
for y_start, y_end in [(11.3, 4.7)]:
    center_x = 19.7
y_vals = np.linspace(11.3, 4.7, 5)
for i in range(4):
    draw_arrow(ax, 19.7, y_vals[i], 19.7, y_vals[i+1], '#888', 1.2)

# 流程文字
stages = ['① 选择\n测试函数', '② 运行\nPSO对比', '③ 学习\n最优解', '④ 输出\n可视化']
for i, txt in enumerate(stages):
    ax.text(19.7, y_vals[i]-0.15, txt, fontsize=8, color='#888', ha='center', va='bottom')

# ──── 底部 ────
ax.text(10, -0.2, '优化维度: 72D (24h × 3变量)  |  30 粒子: 22普通 + 5斥力 + 3哨兵  |  300 迭代',
        ha='center', fontsize=10, color='#AAA', style='italic')

fig.savefig(os.path.join(OUT, '09_程序框架图.png'), dpi=200, bbox_inches='tight',
            facecolor='white', edgecolor='none')
print(f'[OK] 程序框架图 -> {OUT}/09_程序框架图.png')
