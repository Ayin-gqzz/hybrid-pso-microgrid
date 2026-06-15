"""
微电网优化调度 — 混合PSO实验
========================================
基于24小时多时段优化 (D=96维)，混合PSO vs 标准PSO 对比
适配 "新建 文本文档.md" 中的数学模型
"""

import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib import cm
import json
import os
import time
from microgrid_data import generate_typical_day_data, print_data_summary

plt.rcParams['font.sans-serif'] = ['SimHei', 'Microsoft YaHei', 'DejaVu Sans']
plt.rcParams['axes.unicode_minus'] = False

OUT_DIR = os.path.join(os.path.dirname(__file__), '实验结果')
os.makedirs(OUT_DIR, exist_ok=True)

# ============================================================
# 微电网模型参数
# ============================================================
NUM_PERIODS = 24          # 24小时
VARS_PER_PERIOD = 3       # P_dg, P_ch, P_dis (P_grid由功率平衡自动计算)
TOTAL_DIM = NUM_PERIODS * VARS_PER_PERIOD  # 72维

# 设备参数 (单位: kW)
P_PV = None   # 将从数据集加载
P_WT = None
P_LOAD = None
ELEC_PRICE = None

# 柴油机组 (1台)
P_DG_MIN, P_DG_MAX = 200, 1000    # kW
A_DG, B_DG, C_DG = 0.002, 0.3, 10 # 成本系数 aP² + bP + c

# 储能系统
SOC_MIN, SOC_MAX = 0.2, 0.9       # SOC上下限
SOC_INIT = 0.5                      # 初始SOC
BATTERY_CAPACITY = 600             # kWh
P_CH_MAX, P_DIS_MAX = 300, 300    # 充放电功率上限 (kW)
BATTERY_EFF = 0.95                 # 充放电效率
COST_ESS = 0.01                    # 储能运维成本系数 (元/kWh)

# 电网交互
P_GRID_MAX = 800                   # 最大交互功率 (kW)

# 搜索边界 (变量: P_dg, P_ch, P_dis, P_grid由功率平衡自动计算)
LB = np.array([P_DG_MIN, 0, 0] * NUM_PERIODS)
UB = np.array([P_DG_MAX, P_CH_MAX, P_DIS_MAX] * NUM_PERIODS)


def load_dataset_data(suffix=''):
    """从JSON加载数据，或重新生成"""
    global P_PV, P_WT, P_LOAD, ELEC_PRICE
    json_path = os.path.join(os.path.dirname(__file__), f'microgrid_typical_day{suffix}.json')
    if os.path.exists(json_path):
        with open(json_path, 'r', encoding='utf-8') as f:
            data = json.load(f)
    else:
        data = generate_typical_day_data(NUM_PERIODS)

    P_PV = np.array(data['pv'])
    P_WT = np.array(data['wind'])
    P_LOAD = np.array(data['load'])
    ELEC_PRICE = np.array(data['price'])
    return data


# ============================================================
# 适应度函数（核心——微电网总成本 + 约束惩罚）
# ============================================================

def project_soc_feasible(x):
    """逐小时裁剪P_ch/P_dis, 确保SOC不越界 (仅用于初始化)"""
    n = len(x) // 3
    x = x.reshape(n, 3).copy()
    soc = SOC_INIT * BATTERY_CAPACITY
    for t in range(n):
        P_ch, P_dis = x[t, 1], x[t, 2]
        # 充电上限: 充完后SOC不超过90%
        max_ch = max(0.0, (SOC_MAX * BATTERY_CAPACITY - soc) / BATTERY_EFF)
        P_ch = min(P_ch, max_ch)
        # 放电上限: 放完后SOC不低于20%
        max_dis = max(0.0, (soc - SOC_MIN * BATTERY_CAPACITY) * BATTERY_EFF)
        P_dis = min(P_dis, max_dis)
        soc += (P_ch * BATTERY_EFF - P_dis / BATTERY_EFF)
        x[t, 1] = P_ch
        x[t, 2] = P_dis
    return x.ravel()


def microgrid_fitness(x):
    """
    微电网调度适应度函数

    x: 粒子位置 [TOTAL_DIM] — 每周期仅3个决策变量: P_dg, P_ch, P_dis
       P_grid由功率平衡方程自动计算: P_grid = P_load + P_ch - P_pv - P_wt - P_dg - P_dis

    约束处理策略:
      - SOC越限 → 重惩罚 (平方惩罚 × 1e9)
      - P_grid越限 → 惩罚 (电网容量有限)
      - 功率平衡 → 自动满足 (不惩罚)

    返回: 总运行成本 + 约束惩罚
    """
    x = x.reshape(NUM_PERIODS, VARS_PER_PERIOD)
    soc = SOC_INIT * BATTERY_CAPACITY  # kWh
    soc_kWh_min = SOC_MIN * BATTERY_CAPACITY
    soc_kWh_max = SOC_MAX * BATTERY_CAPACITY

    total_cost = 0.0
    soc_violation = 0.0
    grid_violation = 0.0

    for t in range(NUM_PERIODS):
        P_dg = x[t, 0]
        P_ch = x[t, 1]
        P_dis = x[t, 2]

        # ---- SOC更新 ----
        soc += (P_ch * BATTERY_EFF - P_dis / BATTERY_EFF)

        # ---- SOC约束 (1e-6容差防止浮点误判) ----
        eps_kWh = 1e-6 * BATTERY_CAPACITY
        if soc < soc_kWh_min - eps_kWh:
            soc_violation += ((soc_kWh_min - soc) / BATTERY_CAPACITY) ** 2
        elif soc > soc_kWh_max + eps_kWh:
            soc_violation += ((soc - soc_kWh_max) / BATTERY_CAPACITY) ** 2

        # ---- P_grid由功率平衡自动确定 ----
        P_grid = P_LOAD[t] + P_ch - P_PV[t] - P_WT[t] - P_dg - P_dis

        # ---- 电网容量约束 ----
        if P_grid > P_GRID_MAX:
            grid_violation += (P_grid - P_GRID_MAX) ** 2
        elif P_grid < -P_GRID_MAX:
            grid_violation += (P_grid + P_GRID_MAX) ** 2

        # ---- 成本计算 ----
        cost_dg = A_DG * P_dg**2 + B_DG * P_dg + C_DG
        cost_ess = COST_ESS * (P_ch + P_dis)
        cost_grid = ELEC_PRICE[t] * P_grid

        total_cost += cost_dg + cost_ess + cost_grid

    # 终端SOC: 只要求在合规范围内, 不强制回到初始值
    final_soc_frac = soc / BATTERY_CAPACITY
    end_soc_v = 0.0
    if final_soc_frac < SOC_MIN:
        end_soc_v = (SOC_MIN - final_soc_frac) ** 2
    elif final_soc_frac > SOC_MAX:
        end_soc_v = (final_soc_frac - SOC_MAX) ** 2

    # 惩罚系数 — SOC惩罚权重极大, 确保不可行解绝不会被选为最优
    penalty = 5e9 * soc_violation + 1e6 * grid_violation + 1e5 * end_soc_v
    return total_cost + penalty


# ============================================================
# PSO 算法实现（从 pso_visualization.py 适配到高维）
# ============================================================
DIM = TOTAL_DIM  # 72维

class StandardPSO:
    def __init__(self, fitness_func, lb, ub, num_particles=30, max_iter=200):
        self.func = fitness_func
        self.lb, self.ub = np.array(lb), np.array(ub)
        self.dim = len(self.lb)
        self.N = num_particles
        self.max_iter = max_iter
        self.w = 0.7
        self.c1 = 2.0
        self.c2 = 2.0

        self.swarm_x = np.random.uniform(self.lb, self.ub, (num_particles, self.dim))
        v_range = (self.ub - self.lb) * 0.15
        self.swarm_v = np.random.uniform(-v_range, v_range, (num_particles, self.dim))

        # === 将随机初始解投影到SOC可行域 ===
        for i in range(num_particles):
            self.swarm_x[i] = project_soc_feasible(self.swarm_x[i])

        self.pbest_x = self.swarm_x.copy()
        self.pbest_fit = np.full(num_particles, float('inf'))
        self.gbest_fit = float('inf')
        self.gbest_x = np.zeros(DIM)

        for i in range(num_particles):
            self.pbest_fit[i] = self.func(self.swarm_x[i])
            if self.pbest_fit[i] < self.gbest_fit:
                self.gbest_fit = self.pbest_fit[i]
                self.gbest_x = self.swarm_x[i].copy()

        self.history = [self.gbest_fit]

    def step(self):
        for i in range(self.N):
            r1 = np.random.uniform(0, 1, self.dim)
            r2 = np.random.uniform(0, 1, self.dim)
            self.swarm_v[i] = (self.w * self.swarm_v[i]
                               + self.c1 * r1 * (self.pbest_x[i] - self.swarm_x[i])
                               + self.c2 * r2 * (self.gbest_x - self.swarm_x[i]))
            self.swarm_x[i] += self.swarm_v[i]
            self.swarm_x[i] = np.clip(self.swarm_x[i], self.lb, self.ub)

            fit = self.func(self.swarm_x[i])
            if fit < self.pbest_fit[i]:
                self.pbest_fit[i] = fit
                self.pbest_x[i] = self.swarm_x[i].copy()
            if fit < self.gbest_fit:
                self.gbest_fit = fit
                self.gbest_x = self.swarm_x[i].copy()

        self.history.append(self.gbest_fit)

    def run(self):
        for _ in range(self.max_iter):
            self.step()
        return self.gbest_x, self.gbest_fit


class HybridPSO:
    """混合PSO：普通+斥力+哨兵 (适配72维)"""
    NUM_ORD = 22
    NUM_REP = 5
    NUM_SCT = 3

    def __init__(self, fitness_func, lb, ub, num_particles=30, max_iter=200):
        self.func = fitness_func
        self.lb, self.ub = lb, ub
        self.N = num_particles
        self.max_iter = max_iter
        self.w = 0.7
        self.c1 = 2.0
        self.c2 = 2.0
        self.scout_w = 0.5
        self.dim = len(np.array(lb))

        self.swarm_x = np.random.uniform(lb, ub, (num_particles, self.dim))
        v_range = (ub - lb) * 0.15
        self.swarm_v = np.random.uniform(-v_range, v_range, (num_particles, self.dim))

        # === 将随机初始解投影到SOC可行域 ===
        for i in range(num_particles):
            self.swarm_x[i] = project_soc_feasible(self.swarm_x[i])

        self.pbest_x = self.swarm_x.copy()
        self.pbest_fit = np.full(num_particles, float('inf'))
        self.gbest_fit = float('inf')
        self.gbest_x = np.zeros(self.dim)

        # 粒子类型分配
        self.types = np.array(
            [0] * self.NUM_ORD + [1] * self.NUM_REP + [2] * self.NUM_SCT
        )

        for i in range(num_particles):
            self.pbest_fit[i] = self.func(self.swarm_x[i])
            if self.pbest_fit[i] < self.gbest_fit:
                self.gbest_fit = self.pbest_fit[i]
                self.gbest_x = self.swarm_x[i].copy()

        self.history = [self.gbest_fit]

    def step(self):
        for i in range(self.N):
            if self.types[i] == 0:  # 普通粒子
                r1 = np.random.uniform(0, 1, self.dim)
                r2 = np.random.uniform(0, 1, self.dim)
                self.swarm_v[i] = (self.w * self.swarm_v[i]
                                   + self.c1 * r1 * (self.pbest_x[i] - self.swarm_x[i])
                                   + self.c2 * r2 * (self.gbest_x - self.swarm_x[i]))
            elif self.types[i] == 1:  # 斥力粒子
                repulsion = self._compute_repulsion(i)
                random_walk = np.random.uniform(-0.5, 0.5, self.dim)
                weak_attr = 0.1 * (self.gbest_x - self.swarm_x[i])
                self.swarm_v[i] = 0.3 * self.swarm_v[i] + weak_attr + repulsion + random_walk
            else:  # 哨兵粒子
                self.swarm_v[i] = (self.scout_w * self.swarm_v[i]
                                   + (1 - self.scout_w) * np.random.uniform(-1, 1, self.dim))

            self.swarm_x[i] += self.swarm_v[i]
            self.swarm_x[i] = np.clip(self.swarm_x[i], self.lb, self.ub)

            fit = self.func(self.swarm_x[i])
            if fit < self.pbest_fit[i]:
                self.pbest_fit[i] = fit
                self.pbest_x[i] = self.swarm_x[i].copy()
            if fit < self.gbest_fit:
                self.gbest_fit = fit
                self.gbest_x = self.swarm_x[i].copy()

        self.history.append(self.gbest_fit)

    def _compute_repulsion(self, idx):
        repulsion = np.zeros(self.swarm_x.shape[1])
        p = self.swarm_x[idx]
        for j in range(self.N):
            if j == idx:
                continue
            dist = np.linalg.norm(p - self.swarm_x[j])
            if dist < 20 and dist > 1e-10:  # 96维空间中的斥力半径
                direction = p - self.swarm_x[j]
                force = 0.1 / (dist**2)
                repulsion += force * direction
        rep_norm = np.linalg.norm(repulsion)
        if rep_norm > 5.0:
            repulsion = repulsion / rep_norm * 5.0
        return repulsion

    def run(self):
        for _ in range(self.max_iter):
            self.step()
        return self.gbest_x, self.gbest_fit


# ============================================================
# 滚动优化 (Receding Horizon)
# ============================================================

def _rolling_fitness(start_soc_kwh, P_pv_r, P_wt_r, P_load_r, price_r, remaining):
    """滚动优化专用适应度函数: 从当前SOC出发, 优化remaining个小时"""
    soc_min_kWh = SOC_MIN * BATTERY_CAPACITY
    soc_max_kWh = SOC_MAX * BATTERY_CAPACITY
    eps_kWh = 1e-6 * BATTERY_CAPACITY

    def fitness(x):
        x = x.reshape(remaining, 3)
        soc = start_soc_kwh
        total_cost = 0.0
        soc_viol = 0.0
        grid_viol = 0.0

        for t in range(remaining):
            P_dg, P_ch, P_dis = x[t]
            soc += (P_ch * BATTERY_EFF - P_dis / BATTERY_EFF)
            if soc < soc_min_kWh - eps_kWh:
                soc_viol += ((soc_min_kWh - soc) / BATTERY_CAPACITY) ** 2
            elif soc > soc_max_kWh + eps_kWh:
                soc_viol += ((soc - soc_max_kWh) / BATTERY_CAPACITY) ** 2

            P_grid = P_load_r[t] + P_ch - P_pv_r[t] - P_wt_r[t] - P_dg - P_dis
            if P_grid > P_GRID_MAX:
                grid_viol += (P_grid - P_GRID_MAX) ** 2
            elif P_grid < -P_GRID_MAX:
                grid_viol += (P_grid + P_GRID_MAX) ** 2

            total_cost += (A_DG * P_dg**2 + B_DG * P_dg + C_DG
                           + COST_ESS * (P_ch + P_dis)
                           + price_r[t] * P_grid)

        final_soc_frac = soc / BATTERY_CAPACITY
        end_soc_v = 0.0
        if final_soc_frac < SOC_MIN:
            end_soc_v = (SOC_MIN - final_soc_frac) ** 2
        elif final_soc_frac > SOC_MAX:
            end_soc_v = (final_soc_frac - SOC_MAX) ** 2

        penalty = 5e9 * soc_viol + 1e6 * grid_viol + 1e5 * end_soc_v
        return total_cost + penalty

    return fitness


def run_rolling(algo='hybrid', n_particles=30, n_iter=300):
    """
    滚动优化: 每小时用真实SOC重算, 只执行第1步

    流程:
      0:00 用预测值算 0~23h → 执行第0小时
      1:00 用真实SOC算 1~23h → 执行第1小时
      2:00 用真实SOC算 2~23h → 执行第2小时
      ...
    """
    soc_kwh = SOC_INIT * BATTERY_CAPACITY
    schedule = []
    soc_history = [SOC_INIT]
    hourly_dg, hourly_grid, hourly_ess = [], [], []

    for t in range(24):
        remaining = 24 - t
        dim = remaining * 3

        # 截取预测数据
        P_pv_r = P_PV[t:]
        P_wt_r = P_WT[t:]
        P_load_r = P_LOAD[t:]
        price_r = ELEC_PRICE[t:]

        # 创建适应度函数 (用真实SOC)
        fitness = _rolling_fitness(soc_kwh, P_pv_r, P_wt_r, P_load_r, price_r, remaining)

        # 搜索边界
        lb = np.array([P_DG_MIN, 0, 0] * remaining)
        ub = np.array([P_DG_MAX, P_CH_MAX, P_DIS_MAX] * remaining)

        # 优化
        np.random.seed(42 + t)
        if algo == 'standard':
            pso = StandardPSO(fitness, lb, ub, n_particles, n_iter)
        else:
            pso = HybridPSO(fitness, lb, ub, n_particles, n_iter)
        x_best, _ = pso.run()

        # 只执行第1步
        step = x_best.reshape(remaining, 3)[0]
        P_dg, P_ch, P_dis = step

        # 真实成本
        P_grid = P_LOAD[t] + P_ch - P_PV[t] - P_WT[t] - P_dg - P_dis
        cost_dg = A_DG * P_dg**2 + B_DG * P_dg + C_DG
        cost_ess = COST_ESS * (P_ch + P_dis)
        cost_grid = ELEC_PRICE[t] * P_grid

        hourly_dg.append(cost_dg)
        hourly_grid.append(cost_grid)
        hourly_ess.append(cost_ess)

        # 更新真实SOC
        soc_kwh += (P_ch * BATTERY_EFF - P_dis / BATTERY_EFF)
        soc_pct = soc_kwh / BATTERY_CAPACITY
        soc_history.append(soc_pct)

        schedule.append({
            'hour': t, 'P_dg': P_dg, 'P_ch': P_ch, 'P_dis': P_dis,
            'P_grid': P_grid, 'SOC': soc_pct,
            'cost_dg': cost_dg, 'cost_ess': cost_ess, 'cost_grid': cost_grid,
        })

    total_dg = sum(hourly_dg)
    total_ess = sum(hourly_ess)
    total_grid = sum(hourly_grid)
    return {
        'total_cost': total_dg + total_ess + total_grid,
        'total_dg': total_dg, 'total_ess': total_ess, 'total_grid': total_grid,
        'soc_history': soc_history, 'schedule': schedule,
        'hourly_dg': hourly_dg, 'hourly_grid': hourly_grid, 'hourly_ess': hourly_ess,
    }


# ============================================================
# 主程序
# ============================================================
if __name__ == '__main__':
    load_dataset_data()

    print("=" * 65)
    print("  静态优化 vs 滚动优化 对比实验")
    print("=" * 65)

    # ---- 静态优化 ----
    print("\n[1/2] 静态优化 (一次性算好24h) ...")
    np.random.seed(42)
    s_std = StandardPSO(microgrid_fitness, LB, UB, 30, 300)
    xs, cs = s_std.run()
    np.random.seed(42)
    s_hyb = HybridPSO(microgrid_fitness, LB, UB, 30, 300)
    xh, ch = s_hyb.run()

    # ---- 滚动优化 ----
    print("[2/2] 滚动优化 (每小时重算) ...")
    roll_std = run_rolling('standard', 30, 300)
    roll_hyb = run_rolling('hybrid', 30, 300)

    # ---- 结果对比 ----
    print("\n" + "=" * 65)
    print(f"  {'方案':<20} {'总成本':>10} {'柴油':>10} {'电网':>10} {'储能':>10}")
    print("-" * 65)
    print(f"  {'静态-标准PSO':<20} {cs:>10,.0f}")
    print(f"  {'静态-混合PSO':<20} {ch:>10,.0f}")
    print(f"  {'滚动-标准PSO':<20} {roll_std['total_cost']:>10,.0f} "
          f"{roll_std['total_dg']:>10,.0f} {roll_std['total_grid']:>10,.0f} {roll_std['total_ess']:>10,.0f}")
    print(f"  {'滚动-混合PSO':<20} {roll_hyb['total_cost']:>10,.0f} "
          f"{roll_hyb['total_dg']:>10,.0f} {roll_hyb['total_grid']:>10,.0f} {roll_hyb['total_ess']:>10,.0f}")
    print("-" * 65)

    imp_std = (cs - roll_std['total_cost']) / cs * 100
    imp_hyb = (ch - roll_hyb['total_cost']) / ch * 100
    print(f"\n  滚动 vs 静态:  标准PSO {imp_std:+.1f}%  混合PSO {imp_hyb:+.1f}%")

    for name, res in [('标准PSO', roll_std), ('混合PSO', roll_hyb)]:
        soc_min = min(res['soc_history'])
        soc_max = max(res['soc_history'])
        viol = sum(1 for s in res['soc_history'] if s < SOC_MIN - 1e-6 or s > SOC_MAX + 1e-6)
        print(f"  {name} SOC: [{soc_min:.1%}, {soc_max:.1%}]  违规: {viol}/25")

    # 逐时调度
    print(f"\n{'='*80}")
    print("  滚动优化-混合PSO 逐时调度")
    print(f"{'='*80}")
    print(f"  {'时刻':<6} {'柴油':>8} {'充电':>8} {'放电':>8} {'电网':>8} {'SOC':>8} {'柴油费':>8} {'电网费':>8}")
    print("-" * 80)
    for row in roll_hyb['schedule']:
        print(f"  {row['hour']:02d}:00  {row['P_dg']:>8.0f} {row['P_ch']:>8.0f} {row['P_dis']:>8.0f} "
              f"{row['P_grid']:>8.0f} {row['SOC']:>7.1%} {row['cost_dg']:>8.0f} {row['cost_grid']:>8.0f}")
    print("-" * 80)
    print(f"  合计: 柴油 {roll_hyb['total_dg']:,.0f}  电网 {roll_hyb['total_grid']:,.0f}  "
          f"储能 {roll_hyb['total_ess']:,.0f}  总计 {roll_hyb['total_cost']:,.0f} 元")
# 结果分析与可视化
# ============================================================

def analyze_solution(x_best, data):
    """解析最优调度方案并打印调度计划"""
    x = x_best.reshape(NUM_PERIODS, VARS_PER_PERIOD)
    soc = SOC_INIT * BATTERY_CAPACITY

    print("\n" + "=" * 100)
    print("  最优调度方案")
    print("=" * 100)
    header = (f"{'时刻':<6} {'光伏':<8} {'风电':<8} {'负荷':<8} {'DG':<8} "
              f"{'充电':<8} {'放电':<8} {'电网':<10} {'SOC':<8} {'电价':<6} {'平衡':<8}")
    print(header)
    print("-" * 100)

    for t in range(NUM_PERIODS):
        P_dg, P_ch, P_dis = x[t]
        P_grid = P_LOAD[t] + P_ch - P_PV[t] - P_WT[t] - P_dg - P_dis
        soc += (P_ch * BATTERY_EFF - P_dis / BATTERY_EFF)
        soc_frac = soc / BATTERY_CAPACITY
        balance = P_PV[t] + P_WT[t] + P_dg + P_dis + P_grid - (P_LOAD[t] + P_ch)

        print(f"  {t:02d}:00  "
              f"{P_PV[t]:>6.0f}  {P_WT[t]:>6.0f}  {P_LOAD[t]:>6.0f}  "
              f"{P_dg:>6.0f}  {P_ch:>6.0f}  {P_dis:>6.0f}  "
              f"{P_grid:>8.1f}  {soc_frac:>5.1%}  {ELEC_PRICE[t]:>.2f}  {balance:>+.1f}")

    print("-" * 100)
    print(f"  最终SOC: {soc / BATTERY_CAPACITY:.1%}")
    print("=" * 100)

    # 成本统计
    total_dg, total_ess, total_grid, total_cost = 0, 0, 0, 0
    for t in range(NUM_PERIODS):
        P_dg, P_ch, P_dis = x[t]
        P_grid = P_LOAD[t] + P_ch - P_PV[t] - P_WT[t] - P_dg - P_dis
        cost_dg = A_DG * P_dg**2 + B_DG * P_dg + C_DG
        cost_ess = COST_ESS * (P_ch + P_dis)
        cost_grid = ELEC_PRICE[t] * P_grid
        total_dg += cost_dg
        total_ess += cost_ess
        total_grid += cost_grid

    total_cost = total_dg + total_ess + total_grid
    print(f"  ╔═══════════════════════════════════╗")
    print(f"  ║  总运行成本:  {total_cost:>10.2f} 元      ║")
    print(f"  ╠═══════════════════════════════════╣")
    print(f"  ║  柴油机组:    {total_dg:>10.2f} 元      ║")
    print(f"  ║  储能运维:    {total_ess:>10.2f} 元      ║")
    print(f"  ║  电网交互:    {total_grid:>10.2f} 元      ║")
    print(f"  ╚═══════════════════════════════════╝")
    print(f"  可再生能源日发电: PV={sum(P_PV):.0f}kWh, WT={sum(P_WT):.0f}kWh")


def plot_convergence(std_hist, hyb_hist, max_iter):
    """收敛曲线对比"""
    fig, ax = plt.subplots(figsize=(10, 6))
    iters = np.arange(max_iter + 1)
    ax.semilogy(iters, std_hist, 'b-', linewidth=2, label=f'标准PSO (终值: {std_hist[-1]:.2f})', alpha=0.9)
    ax.semilogy(iters, hyb_hist, 'r-', linewidth=2, label=f'混合PSO (终值: {hyb_hist[-1]:.2f})', alpha=0.9)
    ax.set_xlabel('迭代次数', fontsize=13)
    ax.set_ylabel('最优成本 (元, log)', fontsize=13)
    ax.set_title(f'收敛曲线对比 — 微电网优化调度 (D={TOTAL_DIM})', fontsize=15)
    ax.legend(fontsize=12)
    ax.grid(True, alpha=0.3)
    plt.tight_layout()
    return fig


def plot_dispatch_schedule(x_best, data):
    """绘制24小时调度计划图"""
    x = x_best.reshape(NUM_PERIODS, VARS_PER_PERIOD)
    t = np.arange(NUM_PERIODS)

    # 计算 P_grid
    P_grid_arr = np.array([
        P_LOAD[ti] + x[ti, 1] - P_PV[ti] - P_WT[ti] - x[ti, 0] - x[ti, 2]
        for ti in range(NUM_PERIODS)
    ])

    fig, axes = plt.subplots(2, 2, figsize=(16, 10))
    fig.suptitle('微电网24小时优化调度方案', fontsize=15, fontweight='bold')

    # 1) 功率供需平衡
    ax = axes[0, 0]
    supply = P_PV + P_WT + x[:, 0] + x[:, 2] + P_grid_arr
    demand = P_LOAD + x[:, 1]
    ax.fill_between(t, 0, P_PV, alpha=0.3, color='orange', label='光伏')
    ax.fill_between(t, P_PV, P_PV + P_WT, alpha=0.3, color='cyan', label='风电')
    ax.fill_between(t, P_PV + P_WT, P_PV + P_WT + x[:, 0], alpha=0.3, color='red', label='柴油机组')
    ax.fill_between(t, P_PV + P_WT + x[:, 0], supply, alpha=0.3, color='green', label='储能+电网')
    ax.plot(t, demand, 'k--', linewidth=2, label='总需求')
    ax.set_title('功率供需平衡', fontsize=13)
    ax.set_ylabel('kW', fontsize=11)
    ax.legend(fontsize=7, loc='upper right', ncol=2)
    ax.grid(True, alpha=0.3)

    # 2) 各机组出力
    ax = axes[0, 1]
    ax.plot(t, x[:, 0], 'r-', linewidth=1.5, marker='o', markersize=4, label='柴油机组')
    ax.plot(t, x[:, 1], 'b-', linewidth=1.5, marker='s', markersize=4, label='储能充电')
    ax.plot(t, x[:, 2], 'g-', linewidth=1.5, marker='^', markersize=4, label='储能放电')
    ax.plot(t, P_grid_arr, 'orange', linewidth=1.5, marker='d', markersize=4, label='电网交互')
    ax.axhline(y=0, color='gray', linewidth=0.5)
    ax.set_title('各机组优化出力', fontsize=13)
    ax.set_ylabel('kW', fontsize=11)
    ax.set_xlabel('时刻 (h)', fontsize=11)
    ax.legend(fontsize=8)
    ax.grid(True, alpha=0.3)

    # 3) SOC变化
    ax = axes[1, 0]
    soc_vals = [SOC_INIT * BATTERY_CAPACITY]
    for ti in range(NUM_PERIODS):
        new_soc = soc_vals[-1] + (x[ti, 1] * BATTERY_EFF - x[ti, 2] / BATTERY_EFF)
        soc_vals.append(new_soc / BATTERY_CAPACITY)
    ax.plot(range(NUM_PERIODS + 1), soc_vals, 'b-', linewidth=2)
    ax.fill_between(range(NUM_PERIODS + 1), SOC_MIN, SOC_MAX, alpha=0.1, color='green')
    ax.axhline(y=SOC_MIN, color='r', linestyle='--', linewidth=1, label=f'SOC下限 ({SOC_MIN:.0%})')
    ax.axhline(y=SOC_MAX, color='r', linestyle='--', linewidth=1, label=f'SOC上限 ({SOC_MAX:.0%})')
    ax.axhline(y=SOC_INIT, color='gray', linestyle=':', linewidth=1, label=f'初始SOC ({SOC_INIT:.0%})')
    ax.set_title('储能SOC变化', fontsize=13)
    ax.set_ylabel('SOC', fontsize=11)
    ax.set_xlabel('时刻 (h)', fontsize=11)
    ax.legend(fontsize=8)
    ax.grid(True, alpha=0.3)
    ax.set_ylim(0, 1.05)

    # 4) 成本分解与分时电价
    ax = axes[1, 1]
    dg_costs, grid_costs, ess_costs = [], [], []
    for ti in range(NUM_PERIODS):
        cost_dg = A_DG * x[ti, 0]**2 + B_DG * x[ti, 0] + C_DG
        cost_ess = COST_ESS * (x[ti, 1] + x[ti, 2])
        P_grid = P_grid_arr[ti]
        cost_grid = max(0, ELEC_PRICE[ti] * P_grid)  # 购电成本
        revenue_grid = max(0, -ELEC_PRICE[ti] * P_grid * 0.8)  # 售电收益
        dg_costs.append(cost_dg)
        grid_costs.append(cost_grid - revenue_grid)
        ess_costs.append(cost_ess)

    width = 0.7
    ax.bar(t, dg_costs, width, label='柴油机组', color='#E53935', alpha=0.8)
    bottoms = np.array(dg_costs)
    ax.bar(t, ess_costs, width, bottom=bottoms, label='储能运维', color='#43A047', alpha=0.8)
    bottoms = bottoms + np.array(ess_costs)
    ax.bar(t, grid_costs, width, bottom=bottoms, label='电网净成本', color='#1E88E5', alpha=0.8)

    ax2 = ax.twinx()
    ax2.plot(t, ELEC_PRICE, 'k--', linewidth=2, marker='x', label='分时电价')
    ax2.set_ylabel('电价 (元/kWh)', fontsize=11, color='gray')
    ax2.tick_params(axis='y', labelcolor='gray')

    ax.set_title('逐时成本分解 & 分时电价', fontsize=13)
    ax.set_ylabel('成本 (元)', fontsize=11)
    ax.set_xlabel('时刻 (h)', fontsize=11)

    lines1, labels1 = ax.get_legend_handles_labels()
    lines2, labels2 = ax2.get_legend_handles_labels()
    ax.legend(lines1 + lines2, labels1 + labels2, fontsize=8)
    ax.grid(True, alpha=0.3)

    plt.tight_layout(rect=[0, 0, 1, 0.95])
    return fig


# ============================================================
# 主实验
# ============================================================
def main():
    np.random.seed(42)
    max_iter = 300

    # 加载数据
    data = load_dataset_data()
    print_data_summary(data)

    print(f"\n优化问题规格:")
    print(f"  时段数: {NUM_PERIODS}h")
    print(f"  优化变量/时段: {VARS_PER_PERIOD} (P_dg, P_ch, P_dis, P_grid由功率平衡自动确定)")
    print(f"  总维度: {TOTAL_DIM}D (24×3)")
    print(f"  粒子数: 30")
    print(f"  最大迭代: {max_iter}")

    # ---- 运行标准PSO ----
    print("\n[1/2] 运行标准PSO ...")
    np.random.seed(42)
    t0 = time.time()
    std_pso = StandardPSO(microgrid_fitness, LB, UB, 30, max_iter)
    x_std, cost_std = std_pso.run()
    t_std = time.time() - t0
    print(f"  完成 (耗时 {t_std:.1f}s)")
    print(f"  最优成本: {cost_std:.2f} 元")

    # ---- 运行混合PSO ----
    print("\n[2/2] 运行混合PSO ...")
    np.random.seed(42)
    t0 = time.time()
    hyb_pso = HybridPSO(microgrid_fitness, LB, UB, 30, max_iter)
    x_hyb, cost_hyb = hyb_pso.run()
    t_hyb = time.time() - t0
    print(f"  完成 (耗时 {t_hyb:.1f}s)")
    print(f"  最优成本: {cost_hyb:.2f} 元")

    # ---- 结果对比 ----
    print("\n" + "=" * 60)
    print("  实验结果对比")
    print("=" * 60)
    print(f"  {'指标':<20} {'标准PSO':<20} {'混合PSO':<20}")
    print("-" * 60)
    print(f"  {'最优成本 (元)':<20} {cost_std:<20.2f} {cost_hyb:<20.2f}")
    improvement = (cost_std - cost_hyb) / cost_std * 100
    print(f"  {'成本降低':<20} {'':<20} {improvement:<20.1f}%")
    print(f"  {'运行时间 (s)':<20} {t_std:<20.1f} {t_hyb:<20.1f}")
    print("=" * 60)

    # ---- 生成图片 ----
    print("\n  生成可视化...")

    # 1) 收敛曲线
    fig1 = plot_convergence(np.array(std_pso.history), np.array(hyb_pso.history), max_iter)
    p1 = os.path.join(OUT_DIR, '05_微电网收敛曲线.png')
    fig1.savefig(p1, dpi=150, bbox_inches='tight')
    print(f"  已保存: {p1}")

    # 2) 调度方案（用更好的那个解）
    best_x = x_hyb if cost_hyb < cost_std else x_std
    best_name = '混合PSO' if cost_hyb < cost_std else '标准PSO'
    print(f"\n  使用 {best_name} 的最优解绘制调度方案...")
    analyze_solution(best_x, data)

    fig2 = plot_dispatch_schedule(best_x, data)
    p2 = os.path.join(OUT_DIR, '06_微电网调度方案.png')
    fig2.savefig(p2, dpi=150, bbox_inches='tight')
    print(f"  已保存: {p2}")
    plt.close('all')

    print(f"\n所有图片已保存到: {OUT_DIR}")


if __name__ == '__main__':
    main()
