"""
PSO 可视化实验展示
========================================
- 标准PSO vs 混合PSO（哨兵+斥力）对比
- 2D函数曲面上的粒子轨迹动画
- 收敛曲线对比
- 多测试函数支持

使用方法:
    python pso_visualization.py              # 交互式动画展示
    python pso_visualization.py --save       # 保存动画为 gif
    python pso_visualization.py --compare    # 只看收敛对比（无动画）
"""

import numpy as np
import matplotlib.pyplot as plt
import matplotlib.animation as animation
from matplotlib import cm
from mpl_toolkits.mplot3d import Axes3D
import argparse
import sys
import os

# ============================================================
# 中文字体设置
# ============================================================
plt.rcParams['font.sans-serif'] = ['SimHei', 'Microsoft YaHei', 'DejaVu Sans']
plt.rcParams['axes.unicode_minus'] = False

# ============================================================
# 全局参数
# ============================================================
DIM = 2                 # 可视化用2维
NUM_PARTICLES = 30      # 粒子总数
NUM_SCOUTS = 3          # 哨兵粒子数量
NUM_REPULSIVE = 5       # 斥力粒子数量
NUM_ORDINARY = NUM_PARTICLES - NUM_SCOUTS - NUM_REPULSIVE
MAX_ITER = 200          # 最大迭代次数
STAGNATION_LIMIT = 30   # 连续多少代没改进就判定收敛
REPULSION_RADIUS = 1.5  # 斥力作用半径
REPULSION_STRENGTH = 0.3  # 斥力强度

# 粒子类型标识
TYPE_ORDINARY = 0
TYPE_REPULSIVE = 1
TYPE_SCOUT = 2


# ============================================================
# 测试函数集
# ============================================================
def sphere(x):
    """Sphere函数 F1 — 简单单峰函数, 最优值在原点"""
    return np.sum(x ** 2, axis=-1)


def rastrigin(x):
    """Rastrigin函数 F9 — 多峰函数, 大量局部最优"""
    A = 10.0
    return A * DIM + np.sum(x ** 2 - A * np.cos(2 * np.pi * x), axis=-1)


def ackley(x):
    """Ackley函数 F10 — 多峰函数, 大量局部最优"""
    sum1 = np.sum(x ** 2, axis=-1)
    sum2 = np.sum(np.cos(2 * np.pi * x), axis=-1)
    return -20 * np.exp(-0.2 * np.sqrt(sum1 / DIM)) - np.exp(sum2 / DIM) + 20 + np.e


def rosenbrock(x):
    """Rosenbrock函数 F5 — 狭长山谷, 难优化"""
    if x.ndim == 1:
        x = x.reshape(1, -1)
    val = 0
    for i in range(DIM - 1):
        val += 100 * (x[:, i + 1] - x[:, i] ** 2) ** 2 + (1 - x[:, i]) ** 2
    return val


def griewank(x):
    """Griewank函数 F11 — 多峰函数"""
    sum1 = np.sum(x ** 2, axis=-1) / 4000
    prod1 = np.ones(x.shape[:-1]) if x.ndim > 1 else 1.0
    for i in range(x.shape[-1] if x.ndim > 1 else len(x)):
        if x.ndim > 1:
            prod1 *= np.cos(x[:, i] / np.sqrt(i + 1))
        else:
            prod1 *= np.cos(x[i] / np.sqrt(i + 1))
    return sum1 - prod1 + 1


# 函数信息字典
TEST_FUNCTIONS = {
    "Sphere": {"func": sphere, "bounds": (-5.12, 5.12), "optimal": 0.0},
    "Rastrigin": {"func": rastrigin, "bounds": (-5.12, 5.12), "optimal": 0.0},
    "Ackley": {"func": ackley, "bounds": (-32, 32), "optimal": 0.0},
    "Rosenbrock": {"func": rosenbrock, "bounds": (-5, 10), "optimal": 0.0},
    "Griewank": {"func": griewank, "bounds": (-600, 600), "optimal": 0.0},
}


# ============================================================
# PSO 算法实现
# ============================================================
class Particle:
    """粒子类"""
    def __init__(self, bounds, particle_type=TYPE_ORDINARY):
        self.bounds = bounds
        self.particle_type = particle_type
        lo, hi = bounds
        self.x = np.random.uniform(lo, hi, DIM)
        self.v = np.random.uniform(-(hi - lo) * 0.2, (hi - lo) * 0.2, DIM)
        self.pbest_x = self.x.copy()
        self.pbest_fitness = float('inf')


class StandardPSO:
    """标准PSO算法"""
    def __init__(self, func, bounds, num_particles=NUM_PARTICLES, max_iter=MAX_ITER):
        self.func = func
        self.bounds = bounds
        self.num_particles = num_particles
        self.max_iter = max_iter
        self.w = 0.7
        self.c1 = 2.0
        self.c2 = 2.0
        self.v_max = (bounds[1] - bounds[0]) * 0.2

        # 初始化粒子群
        self.swarm = [Particle(bounds, TYPE_ORDINARY) for _ in range(num_particles)]
        self.gbest_x = np.zeros(DIM)
        self.gbest_fitness = float('inf')

        # 评估初始适应度
        for p in self.swarm:
            p.pbest_fitness = func(p.x)
            if p.pbest_fitness < self.gbest_fitness:
                self.gbest_fitness = p.pbest_fitness
                self.gbest_x = p.x.copy()

        # 记录历史
        self.history = []         # 每代的全局最优适应度
        self.positions_history = []  # 每代的粒子位置
        self._record_state()

    def _record_state(self):
        self.history.append(self.gbest_fitness)
        self.positions_history.append(np.array([p.x.copy() for p in self.swarm]))

    def step(self):
        """执行一步迭代"""
        for p in self.swarm:
            r1 = np.random.uniform(0, 1, DIM)
            r2 = np.random.uniform(0, 1, DIM)
            p.v = (self.w * p.v +
                   self.c1 * r1 * (p.pbest_x - p.x) +
                   self.c2 * r2 * (self.gbest_x - p.x))
            p.x += p.v
            p.x = np.clip(p.x, self.bounds[0], self.bounds[1])

            fit = self.func(p.x)
            if fit < p.pbest_fitness:
                p.pbest_fitness = fit
                p.pbest_x = p.x.copy()
            if fit < self.gbest_fitness:
                self.gbest_fitness = fit
                self.gbest_x = p.x.copy()

        self._record_state()

    def run(self):
        """运行完整优化"""
        for _ in range(self.max_iter):
            self.step()
        return self.gbest_x, self.gbest_fitness


class HybridPSO:
    """混合PSO：普通粒子 + 斥力粒子 + 哨兵粒子"""
    def __init__(self, func, bounds, num_particles=NUM_PARTICLES, max_iter=MAX_ITER):
        self.func = func
        self.bounds = bounds
        self.num_particles = num_particles
        self.max_iter = max_iter
        self.w = 0.7
        self.c1 = 2.0
        self.c2 = 2.0
        self.scout_w = 0.5
        self.v_max = (bounds[1] - bounds[0]) * 0.2

        # 初始化粒子群（按类型分组）
        self.swarm = []
        for i in range(num_particles):
            if i < NUM_ORDINARY:
                ptype = TYPE_ORDINARY
            elif i < NUM_ORDINARY + NUM_REPULSIVE:
                ptype = TYPE_REPULSIVE
            else:
                ptype = TYPE_SCOUT
            self.swarm.append(Particle(bounds, ptype))

        self.gbest_x = np.zeros(DIM)
        self.gbest_fitness = float('inf')

        # 评估初始适应度
        for p in self.swarm:
            p.pbest_fitness = func(p.x)
            if p.pbest_fitness < self.gbest_fitness:
                self.gbest_fitness = p.pbest_fitness
                self.gbest_x = p.x.copy()

        # 记录历史
        self.history = []
        self.positions_history = []
        self.types = [p.particle_type for p in self.swarm]
        self._record_state()

    def _record_state(self):
        self.history.append(self.gbest_fitness)
        self.positions_history.append(np.array([p.x.copy() for p in self.swarm]))

    def _compute_repulsion(self, particle_idx):
        """计算斥力"""
        p = self.swarm[particle_idx]
        repulsion = np.zeros(DIM)
        for i, other in enumerate(self.swarm):
            if i == particle_idx:
                continue
            dist = np.linalg.norm(p.x - other.x)
            if dist < REPULSION_RADIUS and dist > 1e-10:
                direction = p.x - other.x
                force = REPULSION_STRENGTH / (dist ** 2)
                repulsion += force * direction
        # 限制斥力大小
        rep_norm = np.linalg.norm(repulsion)
        if rep_norm > 1.0:
            repulsion /= rep_norm
        return repulsion

    def step(self):
        """执行一步迭代"""
        for i, p in enumerate(self.swarm):
            if p.particle_type == TYPE_ORDINARY:
                # 普通粒子：标准PSO更新
                r1 = np.random.uniform(0, 1, DIM)
                r2 = np.random.uniform(0, 1, DIM)
                p.v = (self.w * p.v +
                       self.c1 * r1 * (p.pbest_x - p.x) +
                       self.c2 * r2 * (self.gbest_x - p.x))
                p.x += p.v

            elif p.particle_type == TYPE_REPULSIVE:
                # 斥力粒子：斥力机制 + 弱向心力
                repulsion = self._compute_repulsion(i)
                r = np.random.uniform(0, 1, DIM)
                random_walk = np.random.uniform(-self.v_max, self.v_max, DIM) * r
                weak_attraction = 0.1 * (self.gbest_x - p.x)
                p.v = 0.3 * p.v + weak_attraction + repulsion + random_walk
                p.x += p.v

            else:
                # 哨兵粒子：随机探索
                r = np.random.uniform(0, 1, DIM)
                p.v = (self.scout_w * p.v +
                       (1.0 - self.scout_w) * np.random.uniform(-self.v_max, self.v_max, DIM) * r)
                p.x += p.v

            p.x = np.clip(p.x, self.bounds[0], self.bounds[1])

            fit = self.func(p.x)
            if fit < p.pbest_fitness:
                p.pbest_fitness = fit
                p.pbest_x = p.x.copy()
            if fit < self.gbest_fitness:
                self.gbest_fitness = fit
                self.gbest_x = p.x.copy()

        self._record_state()

    def run(self):
        """运行完整优化"""
        for _ in range(self.max_iter):
            self.step()
        return self.gbest_x, self.gbest_fitness


# ============================================================
# 可视化工具
# ============================================================
def plot_function_surface(func_name, func_info, ax=None):
    """绘制函数的3D曲面"""
    bounds = func_info["bounds"]
    x = np.linspace(bounds[0], bounds[1], 100)
    y = np.linspace(bounds[0], bounds[1], 100)
    X, Y = np.meshgrid(x, y)
    Z = func_info["func"](np.stack([X, Y], axis=-1))

    if ax is None:
        fig = plt.figure(figsize=(10, 8))
        ax = fig.add_subplot(111, projection='3d')

    ax.plot_surface(X, Y, Z, cmap=cm.viridis, alpha=0.6, edgecolor='none')
    ax.set_xlabel('X')
    ax.set_ylabel('Y')
    ax.set_zlabel('Fitness')
    ax.set_title(f'{func_name} 函数曲面')
    return ax


def plot_function_contour(func_name, func_info, ax=None):
    """绘制函数的等高线图"""
    bounds = func_info["bounds"]
    x = np.linspace(bounds[0], bounds[1], 200)
    y = np.linspace(bounds[0], bounds[1], 200)
    X, Y = np.meshgrid(x, y)
    Z = func_info["func"](np.stack([X, Y], axis=-1))

    if ax is None:
        fig, ax = plt.subplots(figsize=(8, 7))

    ax.contourf(X, Y, Z, levels=50, cmap=cm.viridis, alpha=0.8)
    ax.contour(X, Y, Z, levels=20, colors='white', linewidths=0.3, alpha=0.5)
    ax.set_xlabel('X', fontsize=12)
    ax.set_ylabel('Y', fontsize=12)
    ax.set_title(f'{func_name} 函数等高线', fontsize=14)
    return ax


def get_particle_colors(types):
    """根据粒子类型返回颜色"""
    colors = []
    for t in types:
        if t == TYPE_ORDINARY:
            colors.append('#2196F3')  # 蓝色 — 普通粒子
        elif t == TYPE_REPULSIVE:
            colors.append('#FF9800')  # 橙色 — 斥力粒子
        else:
            colors.append('#F44336')  # 红色 — 哨兵粒子
    return colors


# ============================================================
# 动画展示：粒子在等高线上的运动
# ============================================================
def animate_pso(func_name, func_info, max_iter=150, save_path=None):
    """在等高线图上动画展示粒子运动"""
    func = func_info["func"]
    bounds = func_info["bounds"]

    # 同时运行两种算法
    np.random.seed(42)
    std_pso = StandardPSO(func, bounds, NUM_PARTICLES, max_iter)
    np.random.seed(42)
    hyb_pso = HybridPSO(func, bounds, NUM_PARTICLES, max_iter)

    # 逐步执行
    for _ in range(max_iter):
        std_pso.step()
        hyb_pso.step()

    # 绘制动画
    fig, axes = plt.subplots(1, 2, figsize=(18, 8))
    fig.suptitle(f'PSO 粒子轨迹动画 — {func_name} 函数', fontsize=16, fontweight='bold')

    # 绘制等高线背景
    x = np.linspace(bounds[0], bounds[1], 200)
    y = np.linspace(bounds[0], bounds[1], 200)
    X, Y = np.meshgrid(x, y)
    Z = func(np.stack([X, Y], axis=-1))

    for ax, title in zip(axes, ['标准PSO', '混合PSO（普通+斥力+哨兵）']):
        ax.contourf(X, Y, Z, levels=50, cmap=cm.viridis, alpha=0.8)
        ax.contour(X, Y, Z, levels=20, colors='white', linewidths=0.3, alpha=0.5)
        ax.set_xlabel('X', fontsize=11)
        ax.set_ylabel('Y', fontsize=11)
        ax.set_title(title, fontsize=13)

    # 初始化散点
    std_scatter = axes[0].scatter([], [], s=40, c='#2196F3', edgecolors='white',
                                   linewidths=0.5, zorder=5, label='普通粒子')
    hyb_scatter = axes[1].scatter([], [], s=40, c=[], edgecolors='white',
                                   linewidths=0.5, zorder=5)
    std_gbest = axes[0].scatter([], [], s=200, c='red', marker='*', zorder=10,
                                 edgecolors='black', linewidths=1, label='全局最优')
    hyb_gbest = axes[1].scatter([], [], s=200, c='red', marker='*', zorder=10,
                                 edgecolors='black', linewidths=1)

    # 添加图例
    from matplotlib.patches import Patch
    legend_elements = [
        Patch(facecolor='#2196F3', edgecolor='white', label='普通粒子'),
        Patch(facecolor='#FF9800', edgecolor='white', label='斥力粒子'),
        Patch(facecolor='#F44336', edgecolor='white', label='哨兵粒子'),
        plt.Line2D([0], [0], marker='*', color='w', markerfacecolor='red',
                   markersize=15, markeredgecolor='black', label='全局最优'),
    ]
    axes[1].legend(handles=legend_elements, loc='upper right', fontsize=9)

    iter_text = fig.text(0.5, 0.02, '', ha='center', fontsize=13,
                         bbox=dict(boxstyle='round', facecolor='wheat', alpha=0.5))

    def init():
        std_scatter.set_offsets(np.empty((0, 2)))
        hyb_scatter.set_offsets(np.empty((0, 2)))
        std_gbest.set_offsets(np.empty((0, 2)))
        hyb_gbest.set_offsets(np.empty((0, 2)))
        iter_text.set_text('')
        return std_scatter, hyb_scatter, std_gbest, hyb_gbest, iter_text

    def update(frame):
        # 标准PSO
        std_pos = std_pso.positions_history[frame]
        std_scatter.set_offsets(std_pos)

        # 混合PSO
        hyb_pos = hyb_pso.positions_history[frame]
        hyb_scatter.set_offsets(hyb_pos)
        hyb_colors = get_particle_colors(hyb_pso.types)
        hyb_scatter.set_facecolor(hyb_colors)

        # 全局最优
        std_gbest.set_offsets(std_pso.gbest_x.reshape(1, -1))
        hyb_gbest.set_offsets(hyb_pso.gbest_x.reshape(1, -1))

        # 迭代信息
        iter_text.set_text(
            f'迭代: {frame}/{max_iter}  |  '
            f'标准PSO 最优: {std_pso.history[frame]:.6e}  |  '
            f'混合PSO 最优: {hyb_pso.history[frame]:.6e}'
        )
        return std_scatter, hyb_scatter, std_gbest, hyb_gbest, iter_text

    # 选择关键帧（每隔几帧取一帧，让动画更流畅）
    frames = list(range(0, max_iter, 2))
    # 确保最后一帧包含
    if frames[-1] != max_iter - 1:
        frames.append(max_iter - 1)

    anim = animation.FuncAnimation(fig, update, init_func=init,
                                    frames=frames, interval=80, blit=False, repeat=True)

    plt.tight_layout(rect=[0, 0.05, 1, 0.95])

    if save_path:
        print(f"正在保存动画到 {save_path} ...")
        anim.save(save_path, writer='pillow', fps=15)
        print("保存完成！")
    else:
        plt.show()

    return anim


# ============================================================
# 收敛曲线对比
# ============================================================
def plot_convergence(func_name, func_info, max_iter=200, runs=10):
    """多次运行取平均，画收敛曲线"""
    func = func_info["func"]
    bounds = func_info["bounds"]

    std_histories = []
    hyb_histories = []

    print(f"\n正在测试 {func_name} 函数 (运行 {runs} 次取平均)...")

    for r in range(runs):
        np.random.seed(r * 100 + 42)
        std_pso = StandardPSO(func, bounds, NUM_PARTICLES, max_iter)
        std_pso.run()
        std_histories.append(std_pso.history)

        np.random.seed(r * 100 + 42)
        hyb_pso = HybridPSO(func, bounds, NUM_PARTICLES, max_iter)
        hyb_pso.run()
        hyb_histories.append(hyb_pso.history)

    std_histories = np.array(std_histories)
    hyb_histories = np.array(hyb_histories)

    std_mean = np.mean(std_histories, axis=0)
    std_std = np.std(std_histories, axis=0)
    hyb_mean = np.mean(hyb_histories, axis=0)
    hyb_std = np.std(hyb_histories, axis=0)

    fig, ax = plt.subplots(figsize=(10, 6))
    iters = np.arange(max_iter + 1)

    ax.semilogy(iters, std_mean, 'b-', linewidth=2, label='标准PSO (均值)')
    ax.fill_between(iters, std_mean - std_std, std_mean + std_std, alpha=0.2, color='blue')

    ax.semilogy(iters, hyb_mean, 'r-', linewidth=2, label='混合PSO (均值)')
    ax.fill_between(iters, hyb_mean - hyb_std, hyb_mean + hyb_std, alpha=0.2, color='red')

    ax.set_xlabel('迭代次数', fontsize=13)
    ax.set_ylabel('最优适应度 (log)', fontsize=13)
    ax.set_title(f'收敛曲线对比 — {func_name} 函数 ({runs}次平均)', fontsize=15)
    ax.legend(fontsize=12)
    ax.grid(True, alpha=0.3)

    # 打印最终结果
    print(f"  标准PSO — 最终均值: {std_mean[-1]:.6e}, 标准差: {std_std[-1]:.6e}")
    print(f"  混合PSO — 最终均值: {hyb_mean[-1]:.6e}, 标准差: {hyb_std[-1]:.6e}")

    plt.tight_layout()
    return fig


# ============================================================
# 多函数对比总览
# ============================================================
def plot_comparison_summary(max_iter=200, runs=10):
    """所有测试函数的对比总览"""
    fig, axes = plt.subplots(2, 3, figsize=(20, 12))
    fig.suptitle('标准PSO vs 混合PSO — 多函数收敛对比', fontsize=18, fontweight='bold')
    axes = axes.flatten()

    results = []

    for idx, (func_name, func_info) in enumerate(TEST_FUNCTIONS.items()):
        func = func_info["func"]
        bounds = func_info["bounds"]

        std_final = []
        hyb_final = []

        print(f"\n正在测试 {func_name} ...")

        for r in range(runs):
            np.random.seed(r * 100 + 42)
            std_pso = StandardPSO(func, bounds, NUM_PARTICLES, max_iter)
            std_pso.run()
            std_final.append(std_pso.gbest_fitness)

            np.random.seed(r * 100 + 42)
            hyb_pso = HybridPSO(func, bounds, NUM_PARTICLES, max_iter)
            hyb_pso.run()
            hyb_final.append(hyb_pso.gbest_fitness)

        # 画收敛曲线
        ax = axes[idx]
        np.random.seed(42)
        std_pso = StandardPSO(func, bounds, NUM_PARTICLES, max_iter)
        std_pso.run()
        np.random.seed(42)
        hyb_pso = HybridPSO(func, bounds, NUM_PARTICLES, max_iter)
        hyb_pso.run()

        iters = np.arange(max_iter + 1)
        ax.semilogy(iters, std_pso.history, 'b-', linewidth=1.5, label='标准PSO', alpha=0.8)
        ax.semilogy(iters, hyb_pso.history, 'r-', linewidth=1.5, label='混合PSO', alpha=0.8)
        ax.set_title(f'{func_name}', fontsize=13)
        ax.set_xlabel('迭代次数', fontsize=10)
        ax.set_ylabel('最优适应度', fontsize=10)
        ax.legend(fontsize=9)
        ax.grid(True, alpha=0.3)

        results.append({
            "函数": func_name,
            "标准PSO均值": np.mean(std_final),
            "标准PSO标准差": np.std(std_final),
            "混合PSO均值": np.mean(hyb_final),
            "混合PSO标准差": np.std(hyb_final),
        })

    # 隐藏多余的子图
    if len(TEST_FUNCTIONS) < 6:
        axes[-1].set_visible(False)

    plt.tight_layout(rect=[0, 0, 1, 0.95])

    # 打印结果表格
    print("\n" + "=" * 70)
    print(f"{'函数':<12} | {'标准PSO均值':<15} | {'混合PSO均值':<15} | {'提升':>8}")
    print("=" * 70)
    for r in results:
        improvement = (r["标准PSO均值"] - r["混合PSO均值"]) / r["标准PSO均值"] * 100
        print(f"{r['函数']:<12} | {r['标准PSO均值']:<15.6e} | {r['混合PSO均值']:<15.6e} | {improvement:>7.1f}%")
    print("=" * 70)

    return fig


# ============================================================
# 粒子类型分布可视化
# ============================================================
def plot_particle_types(func_name, func_info, max_iter=100):
    """展示不同类型粒子的分布差异"""
    func = func_info["func"]
    bounds = func_info["bounds"]

    np.random.seed(42)
    hyb_pso = HybridPSO(func, bounds, NUM_PARTICLES, max_iter)
    hyb_pso.run()

    # 选择几个关键时刻
    snapshots = [0, max_iter // 4, max_iter // 2, max_iter - 1]

    fig, axes = plt.subplots(1, 4, figsize=(22, 5))
    fig.suptitle(f'混合PSO粒子分布演变 — {func_name}', fontsize=15, fontweight='bold')

    # 等高线背景
    x = np.linspace(bounds[0], bounds[1], 200)
    y = np.linspace(bounds[0], bounds[1], 200)
    X, Y = np.meshgrid(x, y)
    Z = func(np.stack([X, Y], axis=-1))

    from matplotlib.patches import Patch
    legend_elements = [
        Patch(facecolor='#2196F3', edgecolor='white', label='普通粒子'),
        Patch(facecolor='#FF9800', edgecolor='white', label='斥力粒子'),
        Patch(facecolor='#F44336', edgecolor='white', label='哨兵粒子'),
        plt.Line2D([0], [0], marker='*', color='w', markerfacecolor='red',
                   markersize=12, markeredgecolor='black', label='全局最优'),
    ]

    for ax, t in zip(axes, snapshots):
        ax.contourf(X, Y, Z, levels=50, cmap=cm.viridis, alpha=0.7)
        ax.contour(X, Y, Z, levels=15, colors='white', linewidths=0.3, alpha=0.4)

        pos = hyb_pso.positions_history[t]
        colors = get_particle_colors(hyb_pso.types)
        ax.scatter(pos[:, 0], pos[:, 1], s=50, c=colors, edgecolors='white',
                   linewidths=0.5, zorder=5)
        ax.scatter(hyb_pso.gbest_x[0], hyb_pso.gbest_x[1], s=200, c='red',
                   marker='*', zorder=10, edgecolors='black', linewidths=1)
        ax.set_title(f'迭代 {t}', fontsize=12)
        ax.set_xlabel('X')
        ax.set_ylabel('Y')

    axes[0].legend(handles=legend_elements, loc='upper right', fontsize=8)
    plt.tight_layout(rect=[0, 0, 1, 0.92])
    return fig


# ============================================================
# 3D曲面 + 粒子动画
# ============================================================
def animate_3d(func_name, func_info, max_iter=100, save_path=None):
    """在3D曲面上展示粒子运动"""
    func = func_info["func"]
    bounds = func_info["bounds"]

    np.random.seed(42)
    hyb_pso = HybridPSO(func, bounds, NUM_PARTICLES, max_iter)
    hyb_pso.run()

    fig = plt.figure(figsize=(14, 10))
    ax = fig.add_subplot(111, projection='3d')

    # 绘制曲面
    x = np.linspace(bounds[0], bounds[1], 80)
    y = np.linspace(bounds[0], bounds[1], 80)
    X, Y = np.meshgrid(x, y)
    Z = func(np.stack([X, Y], axis=-1))
    ax.plot_surface(X, Y, Z, cmap=cm.viridis, alpha=0.4, edgecolor='none')

    ax.set_xlabel('X', fontsize=11)
    ax.set_ylabel('Y', fontsize=11)
    ax.set_zlabel('Fitness', fontsize=11)
    ax.set_title(f'混合PSO 3D轨迹 — {func_name}', fontsize=14)

    # 初始化粒子散点
    pos = hyb_pso.positions_history[0]
    z_vals = func(pos)
    colors = get_particle_colors(hyb_pso.types)
    scatter = ax.scatter(pos[:, 0], pos[:, 1], z_vals, s=50, c=colors,
                          edgecolors='black', linewidths=0.5, zorder=5)
    gbest_z = func(hyb_pso.gbest_x)
    gbest_scatter = ax.scatter([hyb_pso.gbest_x[0]], [hyb_pso.gbest_x[1]], [gbest_z],
                                s=200, c='red', marker='*', zorder=10,
                                edgecolors='black', linewidths=1)

    title_text = ax.set_title(f'混合PSO 3D轨迹 — {func_name} (迭代 0)', fontsize=14)

    def update(frame):
        nonlocal scatter, gbest_scatter
        scatter.remove()
        gbest_scatter.remove()

        pos = hyb_pso.positions_history[frame]
        z_vals = func(pos)
        scatter = ax.scatter(pos[:, 0], pos[:, 1], z_vals, s=50, c=colors,
                              edgecolors='black', linewidths=0.5, zorder=5)
        gbest_z = func(hyb_pso.gbest_x)
        gbest_scatter = ax.scatter([hyb_pso.gbest_x[0]], [hyb_pso.gbest_x[1]], [gbest_z],
                                    s=200, c='red', marker='*', zorder=10,
                                    edgecolors='black', linewidths=1)
        title_text.set_text(f'混合PSO 3D轨迹 — {func_name} (迭代 {frame})')
        return scatter, gbest_scatter

    frames = list(range(0, max_iter, 2))
    if frames[-1] != max_iter - 1:
        frames.append(max_iter - 1)

    anim = animation.FuncAnimation(fig, update, frames=frames, interval=100,
                                    blit=False, repeat=True)

    if save_path:
        print(f"正在保存3D动画到 {save_path} ...")
        anim.save(save_path, writer='pillow', fps=15)
        print("保存完成！")
    else:
        plt.show()

    return anim


# ============================================================
# 主程序
# ============================================================
def main():
    parser = argparse.ArgumentParser(description='PSO 可视化实验展示')
    parser.add_argument('--save', action='store_true', help='保存动画为gif文件')
    parser.add_argument('--compare', action='store_true', help='只画收敛对比图')
    parser.add_argument('--func', type=str, default='Rastrigin',
                        choices=list(TEST_FUNCTIONS.keys()),
                        help='选择测试函数 (默认: Rastrigin)')
    parser.add_argument('--iter', type=int, default=150, help='迭代次数 (默认: 150)')
    parser.add_argument('--runs', type=int, default=10, help='统计运行次数 (默认: 10)')
    args = parser.parse_args()

    print("=" * 60)
    print("  PSO 可视化实验展示")
    print("  标准PSO vs 混合PSO（普通粒子 + 斥力粒子 + 哨兵粒子）")
    print("=" * 60)

    func_info = TEST_FUNCTIONS[args.func]

    if args.compare:
        # 只画收敛对比
        print("\n模式: 收敛曲线对比")
        plot_comparison_summary(max_iter=args.iter, runs=args.runs)
        plt.show()
    else:
        # 完整展示
        print(f"\n测试函数: {args.func}")
        print(f"函数范围: {func_info['bounds']}")
        print(f"理论最优: {func_info['optimal']}")

        # 1. 粒子轨迹动画
        print("\n[1/3] 粒子轨迹动画...")
        save_path = f"pso_animation_{args.func.lower()}.gif" if args.save else None
        animate_pso(args.func, func_info, max_iter=args.iter, save_path=save_path)

        # 2. 粒子分布演变
        print("\n[2/3] 粒子分布演变...")
        plot_particle_types(args.func, func_info, max_iter=args.iter)

        # 3. 收敛曲线
        print("\n[3/3] 收敛曲线对比...")
        plot_convergence(args.func, func_info, max_iter=args.iter, runs=args.runs)

        plt.show()

    print("\n实验完成！")


if __name__ == "__main__":
    main()
