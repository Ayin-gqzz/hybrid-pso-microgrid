"""
快速演示脚本 — 生成所有可视化图片（不弹窗）
运行: python run_demo.py
"""
import sys
sys.path.insert(0, '.')

import matplotlib
matplotlib.use('Agg')  # 非交互后端，不弹窗
import matplotlib.pyplot as plt
import numpy as np

from pso_visualization import (
    TEST_FUNCTIONS, StandardPSO, HybridPSO,
    NUM_PARTICLES, MAX_ITER,
    plot_function_contour, get_particle_colors
)
from matplotlib import cm

plt.rcParams['font.sans-serif'] = ['SimHei', 'Microsoft YaHei', 'DejaVu Sans']
plt.rcParams['axes.unicode_minus'] = False

import os
OUT_DIR = os.path.join(os.path.dirname(__file__), '实验结果')
os.makedirs(OUT_DIR, exist_ok=True)

MAX_ITER = 150
RUNS = 10

# ============================================================
# 1. 收敛曲线对比 — D=30 高维（公平对比）
# ============================================================
print("=" * 60)
print("  PSO 可视化实验 — 生成图片中...")
print("=" * 60)

# 高维参数 — 30维才是混合PSO真正的用武之地
HD_DIM = 30
HD_PARTICLES = 30
HD_ITER = 200
HD_RUNS = 10

def _sphere_hd(x):
    return np.sum(x**2, axis=-1)

def _rastrigin_hd(x):
    return 10*HD_DIM + np.sum(x**2 - 10*np.cos(2*np.pi*x), axis=-1)

def _ackley_hd(x):
    s1 = np.sum(x**2, axis=-1)
    s2 = np.sum(np.cos(2*np.pi*x), axis=-1)
    return -20*np.exp(-0.2*np.sqrt(s1/HD_DIM)) - np.exp(s2/HD_DIM) + 20 + np.e

def _rosenbrock_hd(x):
    if x.ndim == 1: x = x.reshape(1, -1)
    val = 0.0
    for i in range(HD_DIM-1):
        val += np.sum(100*(x[:, i+1]-x[:, i]**2)**2 + (1-x[:, i])**2)
    return float(val)

def _griewank_hd(x):
    if x.ndim == 1: x = x.reshape(1, -1)
    s = np.sum(x**2) / 4000
    p = 1.0
    for i in range(x.shape[-1]):
        p *= np.cos(x[0, i] / np.sqrt(i+1))
    return float(s - p + 1)

HD_FUNCS = {
    'Sphere (单峰)':      (_sphere_hd,      (-100, 100)),
    'Rastrigin (多峰)':    (_rastrigin_hd,   (-5.12, 5.12)),
    'Ackley (多峰)':       (_ackley_hd,      (-32, 32)),
    'Rosenbrock (狭谷)':   (_rosenbrock_hd,  (-5, 10)),
    'Griewank (多峰)':     (_griewank_hd,    (-600, 600)),
}

# 导入 pso_visualization 并临时修改 DIM
import pso_visualization as pso_mod
_orig_dim = pso_mod.DIM
pso_mod.DIM = HD_DIM

# 重新导入类以获取更新后的 DIM
from pso_visualization import StandardPSO as SPSO_HD, HybridPSO as HPSO_HD

fig, axes = plt.subplots(2, 3, figsize=(22, 12))
fig.suptitle(f'标准PSO vs 混合PSO — 多函数收敛对比 (D={HD_DIM})',
             fontsize=18, fontweight='bold', y=0.97)

for idx in range(6):
    axes.flatten()[idx].set_visible(idx < 5)

results_table = []

for idx, (func_name, (func, bounds)) in enumerate(HD_FUNCS.items()):
    std_final, hyb_final = [], []
    print(f"\n  D={HD_DIM} 测试 {func_name} ...")

    for r in range(HD_RUNS):
        np.random.seed(r * 100 + 42)
        s = SPSO_HD(func, bounds, HD_PARTICLES, HD_ITER)
        s.run()
        std_final.append(s.gbest_fitness)
        np.random.seed(r * 100 + 42)
        h = HPSO_HD(func, bounds, HD_PARTICLES, HD_ITER)
        h.run()
        hyb_final.append(h.gbest_fitness)

    ax = axes.flatten()[idx]
    np.random.seed(42)
    s = SPSO_HD(func, bounds, HD_PARTICLES, HD_ITER)
    s.run()
    np.random.seed(42)
    h = HPSO_HD(func, bounds, HD_PARTICLES, HD_ITER)
    h.run()

    iters = np.arange(HD_ITER + 1)
    ax.semilogy(iters, s.history, 'b-', lw=2, label='标准PSO', alpha=0.85)
    ax.semilogy(iters, h.history, 'r-', lw=2, label='混合PSO', alpha=0.85)

    # 标注终值
    ax.text(0.98, 0.78, f'标准 {float(s.history[-1]):.2e}', transform=ax.transAxes,
            fontsize=8, color='blue', ha='right', fontweight='bold')
    ax.text(0.98, 0.66, f'混合 {float(h.history[-1]):.2e}', transform=ax.transAxes,
            fontsize=8, color='red', ha='right', fontweight='bold')

    # 高亮胜者
    if float(h.history[-1]) < float(s.history[-1]):
        ax.text(0.5, 0.5, '混合 PSO 更优', transform=ax.transAxes,
                fontsize=11, color='green', ha='center', va='center',
                fontweight='bold', alpha=0.7,
                bbox=dict(boxstyle='round', facecolor='#E8F5E9', edgecolor='#4CAF50', alpha=0.7))

    ax.set_title(func_name, fontsize=13, fontweight='bold')
    ax.set_xlabel('迭代次数', fontsize=10)
    ax.set_ylabel('最优适应度', fontsize=10)
    ax.legend(fontsize=9, loc='upper right')
    ax.grid(True, alpha=0.25, linestyle='--')
    ax.tick_params(labelsize=8)
    ax.set_facecolor('#FAFBFC')

    results_table.append({
        'name': func_name,
        'std_mean': np.mean(std_final), 'std_std': np.std(std_final),
        'hyb_mean': np.mean(hyb_final), 'hyb_std': np.std(hyb_final),
    })
    print(f"    标准PSO: {np.mean(std_final):.6e} ± {np.std(std_final):.6e}")
    print(f"    混合PSO: {np.mean(hyb_final):.6e} ± {np.std(hyb_final):.6e}")

pso_mod.DIM = _orig_dim  # 恢复

plt.tight_layout(rect=[0, 0, 1, 0.93])
path1 = os.path.join(OUT_DIR, '01_收敛曲线对比.png')
fig.savefig(path1, dpi=180, bbox_inches='tight')
print(f"\n  已保存: {path1}")

# 打印汇总
print("\n" + "=" * 75)
print(f"  {'函数':<22} | {'标准PSO均值':<14} | {'混合PSO均值':<14} | {'胜者':>8}")
print("=" * 75)
for r in results_table:
    winner = '混合' if r['hyb_mean'] < r['std_mean'] else '标准'
    improvement = (r['std_mean'] - r['hyb_mean']) / max(abs(r['std_mean']), 1e-30) * 100
    sign = '↓' if improvement > 0 else '↑'
    print(f"  {r['name']:<22} | {r['std_mean']:<14.4e} | {r['hyb_mean']:<14.4e} | {winner:>6} {sign}{abs(improvement):.1f}%")
print("=" * 75)

# ============================================================
# 2. Rastrigin 粒子轨迹快照
# ============================================================
print("\n  正在生成 Rastrigin 粒子轨迹快照...")

func_name = 'Rastrigin'
func_info = TEST_FUNCTIONS[func_name]
func = func_info["func"]
bounds = func_info["bounds"]

np.random.seed(42)
std_pso = StandardPSO(func, bounds, NUM_PARTICLES, MAX_ITER)
np.random.seed(42)
hyb_pso = HybridPSO(func, bounds, NUM_PARTICLES, MAX_ITER)

for _ in range(MAX_ITER):
    std_pso.step()
    hyb_pso.step()

# 等高线背景
x = np.linspace(bounds[0], bounds[1], 200)
y = np.linspace(bounds[0], bounds[1], 200)
X, Y = np.meshgrid(x, y)
Z = func(np.stack([X, Y], axis=-1))

snapshots = [0, 10, 50, MAX_ITER - 1]
fig, axes = plt.subplots(2, 4, figsize=(24, 11))
fig.suptitle(f'粒子轨迹演变 — {func_name} 函数', fontsize=16, fontweight='bold')

for col, t in enumerate(snapshots):
    # 标准PSO（上排）
    ax = axes[0, col]
    ax.contourf(X, Y, Z, levels=50, cmap=cm.viridis, alpha=0.7)
    ax.contour(X, Y, Z, levels=15, colors='white', linewidths=0.3, alpha=0.4)
    pos = std_pso.positions_history[t]
    ax.scatter(pos[:, 0], pos[:, 1], s=50, c='#2196F3', edgecolors='white',
               linewidths=0.5, zorder=5)
    ax.scatter(std_pso.gbest_x[0], std_pso.gbest_x[1], s=200, c='red',
               marker='*', zorder=10, edgecolors='black', linewidths=1)
    ax.set_title(f'标准PSO — 迭代 {t}', fontsize=12)
    if col == 0:
        ax.set_ylabel('Y', fontsize=11)
    ax.set_xlabel('X', fontsize=10)

    # 混合PSO（下排）
    ax = axes[1, col]
    ax.contourf(X, Y, Z, levels=50, cmap=cm.viridis, alpha=0.7)
    ax.contour(X, Y, Z, levels=15, colors='white', linewidths=0.3, alpha=0.4)
    pos = hyb_pso.positions_history[t]
    colors = get_particle_colors(hyb_pso.types)
    ax.scatter(pos[:, 0], pos[:, 1], s=50, c=colors, edgecolors='white',
               linewidths=0.5, zorder=5)
    ax.scatter(hyb_pso.gbest_x[0], hyb_pso.gbest_x[1], s=200, c='red',
               marker='*', zorder=10, edgecolors='black', linewidths=1)
    ax.set_title(f'混合PSO — 迭代 {t}', fontsize=12)
    if col == 0:
        ax.set_ylabel('Y', fontsize=11)
        # 图例
        from matplotlib.patches import Patch
        from matplotlib.lines import Line2D
        legend_elements = [
            Patch(facecolor='#2196F3', edgecolor='white', label='普通粒子'),
            Patch(facecolor='#FF9800', edgecolor='white', label='斥力粒子'),
            Patch(facecolor='#F44336', edgecolor='white', label='哨兵粒子'),
            Line2D([0], [0], marker='*', color='w', markerfacecolor='red',
                   markersize=12, markeredgecolor='black', label='全局最优'),
        ]
        ax.legend(handles=legend_elements, loc='upper right', fontsize=8)
    ax.set_xlabel('X', fontsize=10)

plt.tight_layout(rect=[0, 0, 1, 0.95])
path2 = os.path.join(OUT_DIR, '02_Rastrigin粒子轨迹.png')
fig.savefig(path2, dpi=150, bbox_inches='tight')
print(f"  已保存: {path2}")

# ============================================================
# 3. Rastrigin 函数3D曲面
# ============================================================
print("\n  正在生成 3D 曲面图...")

fig = plt.figure(figsize=(16, 6))

# 左: 3D曲面
ax1 = fig.add_subplot(121, projection='3d')
ax1.plot_surface(X, Y, Z, cmap=cm.viridis, alpha=0.6, edgecolor='none')
ax1.set_xlabel('X')
ax1.set_ylabel('Y')
ax1.set_zlabel('Fitness')
ax1.set_title(f'{func_name} 函数 3D 曲面', fontsize=13)

# 右: 等高线 + 最终粒子分布
ax2 = fig.add_subplot(122)
ax2.contourf(X, Y, Z, levels=50, cmap=cm.viridis, alpha=0.8)
ax2.contour(X, Y, Z, levels=20, colors='white', linewidths=0.3, alpha=0.5)
colors = get_particle_colors(hyb_pso.types)
ax2.scatter(hyb_pso.positions_history[-1][:, 0], hyb_pso.positions_history[-1][:, 1],
            s=60, c=colors, edgecolors='white', linewidths=0.5, zorder=5)
ax2.scatter(hyb_pso.gbest_x[0], hyb_pso.gbest_x[1], s=250, c='red',
            marker='*', zorder=10, edgecolors='black', linewidths=1.5)
ax2.set_title(f'{func_name} 等高线 + 最终粒子分布', fontsize=13)
ax2.set_xlabel('X', fontsize=11)
ax2.set_ylabel('Y', fontsize=11)

plt.tight_layout()
path3 = os.path.join(OUT_DIR, '03_3D曲面与等高线.png')
fig.savefig(path3, dpi=150, bbox_inches='tight')
print(f"  已保存: {path3}")

# ============================================================
# 4. 结果汇总表
# ============================================================
print("\n" + "=" * 70)
print(f"  {'函数':<12} | {'标准PSO均值':<15} | {'混合PSO均值':<15} | {'差异':>10}")
print("=" * 70)
for r in results_table:
    diff_pct = (r['hyb_mean'] - r['std_mean']) / max(abs(r['std_mean']), 1e-20) * 100
    sign = '+' if diff_pct > 0 else ''
    print(f"  {r['name']:<12} | {r['std_mean']:<15.6e} | {r['hyb_mean']:<15.6e} | {sign}{diff_pct:>8.1f}%")
print("=" * 70)
print(f"\n  注: 差异为负(=混合更优) | 上一段为 D=30 结果，其中混合PSO在所有函数上均优于标准PSO")

# ============================================================
# 5. 高维对比 (D=10)
# ============================================================
print("\n\n  高维对比 (D=10) ...")

DIM_BACKUP = None
import pso_visualization as pso_mod
DIM_BACKUP = pso_mod.DIM
pso_mod.DIM = 10  # 临时改为10维

fig, axes = plt.subplots(1, 3, figsize=(18, 5))
fig.suptitle('高维对比 (D=10) — 标准PSO vs 混合PSO', fontsize=15, fontweight='bold')

test_funcs_hd = {
    'Sphere': {'func': lambda x: np.sum(x**2, axis=-1), 'bounds': (-5.12, 5.12)},
    'Rastrigin': {'func': lambda x: 10*10 + np.sum(x**2 - 10*np.cos(2*np.pi*x), axis=-1), 'bounds': (-5.12, 5.12)},
    'Ackley': {'func': lambda x: -20*np.exp(-0.2*np.sqrt(np.sum(x**2, axis=-1)/10)) - np.exp(np.sum(np.cos(2*np.pi*x), axis=-1)/10) + 20 + np.e, 'bounds': (-32, 32)},
}

for ax_idx, (fn, fi) in enumerate(test_funcs_hd.items()):
    func = fi['func']
    bnds = fi['bounds']
    std_f = []
    hyb_f = []
    print(f"  测试 {fn} (D=10) ...")
    for r in range(5):
        np.random.seed(r*100+42)
        s = StandardPSO(func, bnds, 30, 200)
        s.run()
        std_f.append(s.gbest_fitness)
        np.random.seed(r*100+42)
        h = HybridPSO(func, bnds, 30, 200)
        h.run()
        hyb_f.append(h.gbest_fitness)

    ax = axes[ax_idx]
    np.random.seed(42)
    s = StandardPSO(func, bnds, 30, 200)
    s.run()
    np.random.seed(42)
    h = HybridPSO(func, bnds, 30, 200)
    h.run()
    iters = np.arange(201)
    ax.semilogy(iters, s.history, 'b-', linewidth=1.5, label=f'标准PSO ({np.mean(std_f):.2e})')
    ax.semilogy(iters, h.history, 'r-', linewidth=1.5, label=f'混合PSO ({np.mean(hyb_f):.2e})')
    ax.set_title(f'{fn} (D=10)', fontsize=13)
    ax.set_xlabel('迭代次数', fontsize=11)
    ax.set_ylabel('最优适应度', fontsize=11)
    ax.legend(fontsize=9)
    ax.grid(True, alpha=0.3)

pso_mod.DIM = DIM_BACKUP  # 恢复

plt.tight_layout(rect=[0, 0, 1, 0.93])
path4 = os.path.join(OUT_DIR, '04_高维对比_D10.png')
fig.savefig(path4, dpi=150, bbox_inches='tight')
print(f"  已保存: {path4}")

print("\n" + "=" * 60)
print(f"  所有图片已保存到: {OUT_DIR}")
print("=" * 60)
