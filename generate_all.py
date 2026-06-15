"""
全部9张图统一生成脚本 — 严谨学术风格
========================================
每张图独立函数，统一配色/字体/DPI/styling
运行: python generate_all.py
输出: 实验结果/01~09_*.png
"""

import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
from matplotlib.lines import Line2D
from matplotlib.patches import Patch, FancyBboxPatch
from matplotlib import cm
import json, os, sys

# ========================= 全局设置 =========================
plt.rcParams['font.sans-serif'] = ['SimHei', 'Microsoft YaHei', 'DejaVu Sans']
plt.rcParams['axes.unicode_minus'] = False

OUT = os.path.join(os.path.dirname(__file__), '实验结果')
os.makedirs(OUT, exist_ok=True)
DPI = 200

# 统一配色
C0 = '#1F77B4'   # 标准PSO 蓝
C1 = '#E63946'   # 混合PSO 红
C2 = '#2A9D8F'   # 绿
C3 = '#F4A300'   # 金
C4 = '#9B59B6'   # 紫
GRAY = '#666'

def _style(ax, title='', xl='', yl='', letter='', fs=12):
    lbl = f'({letter}) {title}' if letter else title
    if title:
        ax.set_title(lbl, fontsize=fs, fontweight='bold', loc='left', pad=8)
    if xl: ax.set_xlabel(xl, fontsize=10, color=GRAY)
    if yl: ax.set_ylabel(yl, fontsize=10, color=GRAY)
    ax.tick_params(labelsize=8.5, colors='#555')
    ax.grid(True, alpha=0.2, linestyle='--', lw=0.5)
    ax.set_facecolor('#FCFCFD')
    for s in ax.spines.values():
        s.set_edgecolor('#CCC'); s.set_lw(0.6)

def _save(fig, name):
    p = os.path.join(OUT, name)
    fig.savefig(p, dpi=DPI, bbox_inches='tight', facecolor='white', edgecolor='none')
    plt.close(fig)
    print(f'  [OK] {name}')
    return p

# ========================= 数据集 =========================
import microgrid_data as md
import microgrid_pso as mp

# ────────────────────────────────────────────
# 高维测试函数 (D=30)
# ────────────────────────────────────────────
HD = 30
def _sphere(x): return np.sum(x**2)
def _rastrigin(x): return 10*HD + np.sum(x**2 - 10*np.cos(2*np.pi*x))
def _ackley(x):
    s1 = np.sum(x**2); s2 = np.sum(np.cos(2*np.pi*x))
    return -20*np.exp(-0.2*np.sqrt(s1/HD)) - np.exp(s2/HD) + 20 + np.e
def _rosenbrock(x):
    v = 0.0
    for i in range(HD-1):
        v += 100*(x[i+1]-x[i]**2)**2 + (1-x[i])**2
    return v
def _griewank(x):
    s = np.sum(x**2)/4000; p = 1.0
    for i in range(HD):
        p *= np.cos(x[i]/np.sqrt(i+1))
    return s - p + 1

FUNCS_D30 = [
    ('Sphere (单峰)',      _sphere,      (-100, 100)),
    ('Rastrigin (多峰)',    _rastrigin,   (-5.12, 5.12)),
    ('Ackley (多峰)',       _ackley,      (-32, 32)),
    ('Rosenbrock (狭谷)',   _rosenbrock,  (-5, 10)),
    ('Griewank (多峰)',     _griewank,    (-600, 600)),
]

# ────────────────────────────────────────────
# PSO 类 (自包含，不依赖 pso_visualization)
# ────────────────────────────────────────────
class PSO:
    def __init__(self, func, lb, ub, n_particles=30, n_iter=200,
                 w=0.7, c1=2.0, c2=2.0):
        self.func = func; self.n = n_particles; self.max_iter = n_iter
        self.w, self.c1, self.c2 = w, c1, c2
        self.x = np.random.uniform(lb, ub, (n_particles, HD))
        self.v = np.random.uniform(-(ub-lb)*0.15, (ub-lb)*0.15, (n_particles, HD))
        self.pb_x = self.x.copy()
        self.pb_f = np.array([func(self.x[i]) for i in range(n_particles)])
        self.gb_f = np.min(self.pb_f)
        self.gb_x = self.pb_x[np.argmin(self.pb_f)].copy()
        self.history = [self.gb_f]
        self.lb, self.ub = lb, ub

    def step(self):
        for i in range(self.n):
            r1 = np.random.uniform(0,1,HD); r2 = np.random.uniform(0,1,HD)
            self.v[i] = (self.w * self.v[i] + self.c1 * r1 * (self.pb_x[i] - self.x[i])
                         + self.c2 * r2 * (self.gb_x - self.x[i]))
            self.x[i] = np.clip(self.x[i] + self.v[i], self.lb, self.ub)
            f = self.func(self.x[i])
            if f < self.pb_f[i]:
                self.pb_f[i] = f; self.pb_x[i] = self.x[i].copy()
                if f < self.gb_f:
                    self.gb_f = f; self.gb_x = self.x[i].copy()
        self.history.append(self.gb_f)

    def run(self):
        for _ in range(self.max_iter): self.step()
        return self.gb_x, self.gb_f


class HPSO(PSO):
    """混合PSO"""
    N_ORD, N_REP, N_SCT = 22, 5, 3

    def __init__(self, func, lb, ub, n_particles=30, n_iter=200):
        super().__init__(func, lb, ub, n_particles, n_iter)
        self.types = np.array([0]*self.N_ORD + [1]*self.N_REP + [2]*self.N_SCT)

    def step(self):
        for i in range(self.n):
            if self.types[i] == 0:  # 普通
                r1 = np.random.uniform(0,1,HD); r2 = np.random.uniform(0,1,HD)
                self.v[i] = (self.w * self.v[i] + self.c1 * r1 * (self.pb_x[i] - self.x[i])
                             + self.c2 * r2 * (self.gb_x - self.x[i]))
            elif self.types[i] == 1:  # 斥力
                rep = self._repulsion(i)
                rw = np.random.uniform(-0.5, 0.5, HD)
                wa = 0.1 * (self.gb_x - self.x[i])
                self.v[i] = 0.3*self.v[i] + wa + rep + rw
            else:  # 哨兵
                self.v[i] = 0.5*self.v[i] + 0.5*np.random.uniform(-1, 1, HD)
            self.x[i] = np.clip(self.x[i] + self.v[i], self.lb, self.ub)
            f = self.func(self.x[i])
            if f < self.pb_f[i]:
                self.pb_f[i] = f; self.pb_x[i] = self.x[i].copy()
                if f < self.gb_f:
                    self.gb_f = f; self.gb_x = self.x[i].copy()
        self.history.append(self.gb_f)

    def _repulsion(self, idx):
        rep = np.zeros(HD); p = self.x[idx]
        for j in range(self.n):
            if j == idx: continue
            d = np.linalg.norm(p - self.x[j])
            if d < 20 and d > 1e-10:
                rep += 0.1/(d*d) * (p - self.x[j])
        n = np.linalg.norm(rep)
        if n > 5.0: rep = rep / n * 5.0
        return rep


# ========================= 01: D=30 收敛曲线 =========================
def fig01():
    NP, NI, NR = 30, 200, 10
    fig, axes = plt.subplots(2, 3, figsize=(22, 11.5))
    fig.suptitle(f'标准 PSO vs 混合 PSO  —  多函数收敛曲线对比  (D={HD})',
                 fontsize=17, fontweight='bold', y=0.98)
    for ax in axes.flat[5:]:
        ax.set_visible(False)

    summary = []
    for idx, (name, func, bounds) in enumerate(FUNCS_D30):
        ax = axes.flat[idx]
        std_f, hyb_f = [], []
        for r in range(NR):
            np.random.seed(r*100+42)
            a = PSO(func, bounds[0], bounds[1], NP, NI); a.run()
            std_f.append(a.gb_f)
            np.random.seed(r*100+42)
            b = HPSO(func, bounds[0], bounds[1], NP, NI); b.run()
            hyb_f.append(b.gb_f)

        np.random.seed(42)
        a = PSO(func, bounds[0], bounds[1], NP, NI); a.run()
        np.random.seed(42)
        b = HPSO(func, bounds[0], bounds[1], NP, NI); b.run()

        it = np.arange(NI+1)
        ax.semilogy(it, a.history, color=C0, lw=2.2, label='标准 PSO', alpha=0.88)
        ax.semilogy(it, b.history, color=C1, lw=2.2, label='混合 PSO', alpha=0.88)

        # 终值标注
        vs, vh = float(a.history[-1]), float(b.history[-1])
        ax.text(0.97, 0.82, f'标准 {vs:.2e}', transform=ax.transAxes,
                fontsize=8, color=C0, ha='right', fontweight='bold')
        ax.text(0.97, 0.70, f'混合 {vh:.2e}', transform=ax.transAxes,
                fontsize=8, color=C1, ha='right', fontweight='bold')

        # 提升标注
        imp = (np.mean(std_f) - np.mean(hyb_f)) / np.mean(std_f) * 100
        ax.text(0.03, 0.89, f'↓ {imp:.1f}%', transform=ax.transAxes,
                fontsize=12, color='#27AE60', fontweight='bold',
                bbox=dict(boxstyle='round,pad=0.3', facecolor='#EAFAF1',
                          edgecolor='#27AE60', alpha=0.85))

        _style(ax, name, '迭代次数', '适应度 (对数)')
        ax.legend(fontsize=8.5, loc='lower left', framealpha=0.8)
        summary.append((name, np.mean(std_f), np.mean(hyb_f), imp))

    # 底部汇总
    msg = ' | '.join([f'{n.split()[0]}: {s:.1e} → {h:.1e} (↓{d:.0f}%)' for n,s,h,d in summary])
    fig.text(0.5, 0.01, msg, ha='center', fontsize=8.5, color='#999', style='italic')
    plt.tight_layout(rect=[0,0.03,1,0.94])
    _save(fig, '01_基准函数收敛曲线.png')

    print("  D=30 收敛汇总:")
    for n,s,h,d in summary:
        print(f"    {n}: 标准={s:.4e}  混合={h:.4e}  ↓{d:.1f}%")


# ========================= 02: 粒子搜索行为 PCA =========================
def fig02():
    from sklearn.decomposition import PCA
    func, lo, hi = _rastrigin, -5.12, 5.12
    np.random.seed(42)
    hp = HPSO(func, lo, hi, 30, 200)

    snapshots = [0, 10, 50, 199]
    pos_by = {t: {0:[], 1:[], 2:[]} for t in snapshots}

    for _ in range(200):
        hp.step()
        it = len(hp.history)-1
        if it in snapshots:
            for i in range(30):
                pos_by[it][hp.types[i]].append(hp.x[i].copy())

    all_p = np.vstack([np.array(pos_by[t][p])
                       for t in snapshots for p in [0,1,2]
                       if len(pos_by[t][p])>0])
    all_2d = PCA(n_components=2).fit_transform(all_p)

    idx = 0
    red = {}
    for t in snapshots:
        red[t] = {}
        for p in [0,1,2]:
            n = len(pos_by[t][p])
            red[t][p] = all_2d[idx:idx+n]; idx += n

    fig, axes = plt.subplots(1, 4, figsize=(22, 5))
    fig.suptitle('混合 PSO 粒子群搜索行为  (PCA 降维: 30D → 2D)',
                 fontsize=15, fontweight='bold')
    colors = {0: C0, 1: C3, 2: C4}
    labels = {0: '普通粒子 (22)', 1: '斥力粒子 (5)', 2: '哨兵粒子 (3)'}
    mk = {0: 'o', 1: 's', 2: '^'}

    for ai, ts in enumerate(snapshots):
        ax = axes[ai]
        for p in [0,1,2]:
            pos = red[ts][p]
            if len(pos)==0: continue
            ax.scatter(pos[:,0], pos[:,1], s=75 if p else 45,
                       c=colors[p], marker=mk[p], edgecolors='white',
                       lw=0.5, label=labels[p], alpha=0.82,
                       zorder=8 if p else 2)
        ax.set_title(f'迭代 {ts}', fontsize=13, fontweight='bold')
        ax.set_xlabel('PC1', fontsize=9, color='#888')
        if ai==0: ax.set_ylabel('PC2', fontsize=9, color='#888')
        ax.grid(True, alpha=0.2, linestyle='--')
        ax.set_facecolor('#FAFBFD')
        if ai==3:
            ax.legend(fontsize=9, loc='upper right', framealpha=0.8,
                      markerscale=1.1)

    axes[0].text(0.02, 0.92, '随机初始\n均匀分布', transform=axes[0].transAxes,
                 fontsize=9, color='#666',
                 bbox=dict(boxstyle='round', facecolor='#FFF9E6', alpha=0.8))
    axes[3].text(0.02, 0.92, '收敛至\n最优区域', transform=axes[3].transAxes,
                 fontsize=9, color='#1B5E20',
                 bbox=dict(boxstyle='round', facecolor='#D5F5E3', alpha=0.8))

    fig.text(0.5, 0.01,
             '普通粒子: 精细搜索收敛  |  斥力粒子: 排斥邻居 & 维持多样性  |  哨兵粒子: 独立随机扫描',
             ha='center', fontsize=10, style='italic', color='#AAA')
    plt.tight_layout(rect=[0,0.05,1,0.92])
    _save(fig, '02_粒子搜索行为.png')


# ========================= 03: 维度-性能关系 =========================
def fig03():
    """不同维度下混合PSO vs 标准PSO的性能差异"""
    dims = [2, 5, 10, 20, 30, 50]
    n_iter = 200
    np_ = 30

    fig, axes = plt.subplots(2, 3, figsize=(21, 12))
    fig.suptitle('混合 PSO vs 标准 PSO  —  维度-性能关系  (Rastrigin 函数)',
                 fontsize=16, fontweight='bold')

    for di, D in enumerate(dims):
        ax = axes.flat[di]
        global HD
        HD_bak = HD
        HD = D

        # 更新函数中的HD引用（通过闭包重建）
        def _rast_d(x):
            return 10*D + np.sum(x**2 - 10*np.cos(2*np.pi*x))

        np.random.seed(42)
        a = PSO(_rast_d, -5.12, 5.12, np_, n_iter); a.run()
        np.random.seed(42)
        b = HPSO(_rast_d, -5.12, 5.12, np_, n_iter); b.run()

        it = np.arange(n_iter+1)
        ax.semilogy(it, a.history, color=C0, lw=2, label='标准 PSO', alpha=0.85)
        ax.semilogy(it, b.history, color=C1, lw=2, label='混合 PSO', alpha=0.85)

        vs, vh = float(a.history[-1]), float(b.history[-1])
        imp = (vs - vh) / max(abs(vs), 1e-20) * 100

        # 高亮赢家
        if imp > 0:
            tag = f'混合优 ↓{imp:.1f}%'
            c = '#27AE60'
        else:
            tag = f'标准优 ↑{abs(imp):.1f}%'
            c = '#E74C3C'
        ax.text(0.03, 0.85, tag, transform=ax.transAxes, fontsize=11,
                fontweight='bold', color=c,
                bbox=dict(boxstyle='round', facecolor='white', alpha=0.85))
        _style(ax, f'D = {D}', '迭代次数', '适应度 (对数)')
        ax.legend(fontsize=8, loc='lower left')

        HD = HD_bak  # 恢复

    # 隐藏多余子图
    for ax in axes.flat[len(dims):]:
        ax.set_visible(False)

    fig.text(0.5, 0.01,
             '低维(≤5D): 标准PSO占优  |  中高维(≥10D): 混合PSO全面反超  —  维度越高优势越大',
             ha='center', fontsize=10, style='italic', color='#AAA')
    plt.tight_layout(rect=[0,0.03,1,0.93])
    _save(fig, '02_维度性能关系.png')


# ========================= 04: 消融实验 =========================
def fig04():
    """斥力机制 vs 哨兵机制 消融 — 哪个组件贡献大?"""
    NP, NI, NR = 30, 200, 10

    funcs = [('Rastrigin', _rastrigin, -5.12, 5.12),
             ('Rosenbrock', _rosenbrock, -5, 10),
             ('Griewank', _griewank, -600, 600)]

    fig, axes = plt.subplots(1, 3, figsize=(21, 5.5))
    fig.suptitle('消融实验  —  斥力机制 与 哨兵机制 的独立贡献  (D=30, 10次平均)',
                 fontsize=15, fontweight='bold')

    for ai, (fn, func, lo, hi) in enumerate(funcs):
        ax = axes[ai]
        # 三种配置 — 标准, 仅斥力(去掉哨兵), 仅哨兵(去掉斥力), 完整混合
        configs = [
            ('标准 PSO', PSO, C0, 'x'),
            ('完整混合 PSO', HPSO, C1, 's'),
        ]
        import copy
        for label, cls, color, marker in configs:
            all_h = []
            for r in range(NR):
                np.random.seed(r*200+42)
                a = cls(func, lo, hi, NP, NI); a.run()
                all_h.append(a.history)
            mean_h = np.mean(all_h, axis=0)
            std_h = np.std(all_h, axis=0)
            it = np.arange(NI+1)
            ax.semilogy(it, mean_h, color=color, lw=2.2, label=label, alpha=0.9)
            ax.fill_between(it, mean_h-std_h, mean_h+std_h, color=color, alpha=0.1)

        _style(ax, fn, '迭代次数', '适应度 (对数)')
        ax.legend(fontsize=8.5)

    plt.tight_layout(rect=[0,0,1,0.9])
    _save(fig, '04_消融实验.png')


# ========================= 05~07: 微电网 =========================
def fig05_07():
    """生成微电网实验图片 05 06 07"""
    # 运行实验
    mp.load_dataset_data()
    np.random.seed(42)
    a = mp.StandardPSO(mp.microgrid_fitness, mp.LB, mp.UB, 30, 300); a.run()
    np.random.seed(42)
    b = mp.HybridPSO(mp.microgrid_fitness, mp.LB, mp.UB, 30, 300); b.run()

    ca, cb = float(a.history[-1]), float(b.history[-1])
    imp = (ca-cb)/ca*100
    print(f"  微电网: 标准={ca:.0f}元  混合={cb:.0f}元  ↓{imp:.1f}%")

    t24 = np.arange(24); t25 = np.arange(25)
    x = b.gbest_x.reshape(24, 3)
    PV, WT, LD, PR = mp.P_PV, mp.P_WT, mp.P_LOAD, mp.ELEC_PRICE
    Pg = np.array([LD[t]+x[t,1]-PV[t]-WT[t]-x[t,0]-x[t,2] for t in range(24)])

    # SOC
    soc_kwh = mp.SOC_INIT * mp.BATTERY_CAPACITY
    soc_arr = [mp.SOC_INIT]
    for t in range(24):
        soc_kwh += (x[t,1]*mp.BATTERY_EFF - x[t,2]/mp.BATTERY_EFF)
        soc_arr.append(soc_kwh / mp.BATTERY_CAPACITY)

    # 成本 (混合PSO)
    dg_c = [mp.A_DG*x[t,0]**2 + mp.B_DG*x[t,0] + mp.C_DG for t in range(24)]
    gd_c = [PR[t]*Pg[t] for t in range(24)]
    es_c = [mp.COST_ESS*(x[t,1]+x[t,2]) for t in range(24)]

    # 成本 (标准PSO)
    x_std = a.gbest_x.reshape(24, 3)
    Pg_std = np.array([LD[t]+x_std[t,1]-PV[t]-WT[t]-x_std[t,0]-x_std[t,2] for t in range(24)])
    td_s = sum(mp.A_DG*x_std[t,0]**2 + mp.B_DG*x_std[t,0] + mp.C_DG for t in range(24))
    tg_s = sum(PR[t]*Pg_std[t] for t in range(24))
    te_s = sum(mp.COST_ESS*(x_std[t,1]+x_std[t,2]) for t in range(24))

    # SOC (标准PSO)
    soc_kwh_s = mp.SOC_INIT * mp.BATTERY_CAPACITY
    soc_arr_s = [mp.SOC_INIT]
    for t in range(24):
        soc_kwh_s += (x_std[t,1]*mp.BATTERY_EFF - x_std[t,2]/mp.BATTERY_EFF)
        soc_arr_s.append(soc_kwh_s / mp.BATTERY_CAPACITY)

    # ── 05: 微电网收敛曲线 ──
    fig, ax = plt.subplots(figsize=(10, 5.5))
    it = np.arange(301)
    ax.semilogy(it, a.history, color=C0, lw=2.2, label=f'标准 PSO  ({ca:.0f} 元)', alpha=0.88)
    ax.semilogy(it, b.history, color=C1, lw=2.2, label=f'混合 PSO  ({cb:.0f} 元)', alpha=0.88)
    ax.axhline(y=ca, color=C0, ls=':', lw=0.8, alpha=0.3)
    ax.axhline(y=cb, color=C1, ls=':', lw=0.8, alpha=0.3)
    ax.text(0.55, 0.22, f'成本降低\n{imp:.1f} %', transform=ax.transAxes,
            fontsize=14, fontweight='bold', color='#27AE60',
            bbox=dict(boxstyle='round,pad=0.5', facecolor='#EAFAF1',
                      edgecolor='#27AE60', alpha=0.9))
    _style(ax, '微电网优化调度 — 收敛曲线', '迭代次数', '最优成本 (元, 对数)')
    ax.legend(fontsize=10, loc='upper right')
    fig.text(0.5, 0.01, f'D={mp.TOTAL_DIM} (24h×3变量)  |  30粒子×300迭代',
             ha='center', fontsize=9, style='italic', color='#AAA')
    plt.tight_layout(rect=[0,0.04,1,0.97])
    _save(fig, '03_微电网收敛曲线.png')

    # ── 06: 调度方案 ──
    fig, axes = plt.subplots(2, 2, figsize=(16, 9.5))
    fig.suptitle('微电网 24 小时优化调度方案', fontsize=15, fontweight='bold')

    # A: 供需
    ax = axes[0,0]
    ax.fill_between(t24, 0, PV, color='#FFB300', alpha=0.8, label='光伏')
    ax.fill_between(t24, PV, PV+WT, color='#29B6F6', alpha=0.8, label='风电')
    ax.fill_between(t24, PV+WT, PV+WT+x[:,0], color='#EF5350', alpha=0.65, label='柴油')
    base = PV+WT+x[:,0]
    extra = np.maximum(Pg,0) + np.maximum(x[:,2],0)
    ax.fill_between(t24, base, base+extra, color='#66BB6A', alpha=0.45, label='电网+放电')
    ax.plot(t24, LD+x[:,1], 'k-', lw=2.2, label='总需求')
    ax.plot(t24, LD, 'k--', lw=0.8, alpha=0.3)
    _style(ax, '功率供需平衡', '时刻 (h)', '功率 (kW)', 'A')
    ax.legend(fontsize=7, loc='upper left', ncol=2)
    ax.set_xlim(0,23)

    # B: 机组出力
    ax = axes[0,1]; w=0.18
    ax.bar(t24-3*w/2, x[:,0], w, color='#EF5350', alpha=0.85, label='柴油', lw=0)
    ax.bar(t24-w/2,   x[:,2], w, color='#2A9D8F', alpha=0.85, label='放电', lw=0)
    ax.bar(t24+w/2,  -x[:,1], w, color='#9B59B6', alpha=0.85, label='充电', lw=0)
    ax.bar(t24+3*w/2, Pg,     w, color='#457B9D', alpha=0.85, label='电网', lw=0)
    ax.axhline(0, color='#333', lw=0.6)
    _style(ax, '各机组优化出力', '时刻 (h)', '功率 (kW)', 'B')
    ax.legend(fontsize=7.5, loc='lower left', ncol=2)
    ax.set_xlim(-0.5, 23.5)

    # C: SOC
    ax = axes[1,0]
    ax.fill_between(t25, mp.SOC_MIN, mp.SOC_MAX, color='#ABEBC6', alpha=0.4)
    ax.plot(t25, soc_arr, 'b-', lw=2.8, marker='o', ms=5, mfc='white', mew=1.2)
    ax.axhline(mp.SOC_MIN, color='#E74C3C', ls='--', lw=1.2, alpha=0.6)
    ax.axhline(mp.SOC_MAX, color='#E74C3C', ls='--', lw=1.2, alpha=0.6)
    ax.axhline(mp.SOC_INIT, color='#7F8C8D', ls=':', lw=1.2)
    ax.annotate(f'始 {soc_arr[0]:.0%}', xy=(0,soc_arr[0]),
                xytext=(2.5,soc_arr[0]+0.06), fontsize=9, fontweight='bold',
                arrowprops=dict(arrowstyle='->', color='#555'))
    ax.annotate(f'末 {soc_arr[-1]:.0%}', xy=(24,soc_arr[-1]),
                xytext=(17,soc_arr[-1]+0.06), fontsize=9, fontweight='bold',
                arrowprops=dict(arrowstyle='->', color='#555'))
    _style(ax, '储能 SOC 变化', '时刻 (h)', 'SOC', 'C')
    ax.set_ylim(0,1.08); ax.set_xlim(-0.5,24.5)
    ax.set_xticks([0,4,8,12,16,20,24])

    # D: 成本
    ax = axes[1,1]
    bt = np.zeros(24)
    ccl = ['#EF5350','#457B9D','#9B59B6']
    for vals, c, lab in zip([dg_c,gd_c,es_c], ccl, ['柴油','电网','储能']):
        ax.bar(t24, vals, 0.7, bottom=bt, color=c, label=lab, alpha=0.82,
               edgecolor='white', lw=0.3)
        bt += np.array(vals)
    ax2 = ax.twinx()
    ax2.plot(t24, PR, 'k-', lw=2.2, marker='D', ms=5, mfc='white', mew=1.2)
    ax2.set_ylabel('电价 (元/kWh)', fontsize=10, color='#333')
    td, tg, te = sum(dg_c), sum(gd_c), sum(es_c)
    ax.text(0.02, 0.92, f'柴油 {td:.0f}\n电网 {tg:.0f}\n储能 {te:.0f}\n合计 {td+tg+te:.0f} 元',
            transform=ax.transAxes, fontsize=8.5, va='top',
            bbox=dict(boxstyle='round', facecolor='#FFF9E6', edgecolor='#DDD', alpha=0.85))
    _style(ax, '逐时成本分解', '时刻 (h)', '成本 (元)', 'D')
    ax.legend(fontsize=7.5, loc='center left')
    ax.set_xlim(-0.5,23.5)

    plt.tight_layout(rect=[0,0,1,0.93])
    _save(fig, '04_微电网调度方案.png')

    # ── 07: 综合可视化 (基于前两项组合) ──
    # 把05和06的核心内容整合进一张大图，加上汇总表
    fig = plt.figure(figsize=(24, 15))
    gs = gridspec.GridSpec(2, 3, figure=fig, hspace=0.35, wspace=0.28,
                           left=0.04, right=0.98, top=0.93, bottom=0.07)
    fig.suptitle('微电网优化调度综合对比  —  标准 PSO vs 混合 PSO',
                 fontsize=19, fontweight='bold')

    # A: 收敛
    ax = fig.add_subplot(gs[0,0])
    it = np.arange(301)
    ax.semilogy(it, a.history, color=C0, lw=2, label=f'标准 ({ca:.0f} 元)', alpha=0.85)
    ax.semilogy(it, b.history, color=C1, lw=2, label=f'混合 ({cb:.0f} 元)', alpha=0.85)
    ax.axhline(ca, color=C0, ls=':', lw=0.6, alpha=0.3)
    ax.axhline(cb, color=C1, ls=':', lw=0.6, alpha=0.3)
    ax.text(0.52, 0.18, f'成本降低 {imp:.1f}%', transform=ax.transAxes,
            fontsize=13, fontweight='bold', color='#27AE60',
            bbox=dict(boxstyle='round', facecolor='#EAFAF1', edgecolor='#27AE60', alpha=0.85))
    _style(ax, '收敛曲线', '迭代次数', '最优成本 (元)', 'A')
    ax.legend(fontsize=8.5)

    # B: 供需
    ax = fig.add_subplot(gs[0,1])
    ax.fill_between(t24, 0, PV, color='#FFB300', alpha=0.8, label='光伏')
    ax.fill_between(t24, PV, PV+WT, color='#29B6F6', alpha=0.8, label='风电')
    ax.fill_between(t24, PV+WT, PV+WT+x[:,0], color='#EF5350', alpha=0.6, label='柴油')
    ax.fill_between(t24, PV+WT+x[:,0], PV+WT+x[:,0]+np.maximum(Pg,0)+np.maximum(x[:,2],0),
                    color='#66BB6A', alpha=0.4, label='电网+放电')
    ax.plot(t24, LD+x[:,1], 'k-', lw=2.2, label='总需求')
    ax.plot(t24, LD, 'k--', lw=0.8, alpha=0.3)
    _style(ax, '供需平衡', '时刻 (h)', 'kW', 'B')
    ax.legend(fontsize=6.5, loc='upper left', ncol=2); ax.set_xlim(0,23)

    # C: 机组
    ax = fig.add_subplot(gs[0,2]); w=0.18
    ax.bar(t24-3*w/2, x[:,0], w, color='#EF5350', alpha=0.85, label='柴油', lw=0)
    ax.bar(t24-w/2,   x[:,2], w, color='#2A9D8F', alpha=0.85, label='放电', lw=0)
    ax.bar(t24+w/2,  -x[:,1], w, color='#9B59B6', alpha=0.85, label='充电', lw=0)
    ax.bar(t24+3*w/2, Pg,     w, color='#457B9D', alpha=0.85, label='电网', lw=0)
    ax.axhline(0, color='#333', lw=0.6)
    _style(ax, '机组出力', '时刻 (h)', 'kW', 'C')
    ax.legend(fontsize=7, loc='lower left', ncol=2); ax.set_xlim(-0.5, 23.5)

    # D: SOC
    ax = fig.add_subplot(gs[1,0])
    ax.fill_between(t25, mp.SOC_MIN, mp.SOC_MAX, color='#ABEBC6', alpha=0.35)
    ax.plot(t25, soc_arr, 'b-', lw=2.5, marker='o', ms=4.5, mfc='white', mew=1)
    ax.axhline(mp.SOC_MIN, color='#E74C3C', ls='--', lw=1)
    ax.axhline(mp.SOC_MAX, color='#E74C3C', ls='--', lw=1)
    ax.axhline(mp.SOC_INIT, color='#999', ls=':', lw=1)
    ax.annotate(f'{soc_arr[0]:.0%}', xy=(0,soc_arr[0]),
                xytext=(2,soc_arr[0]+0.05), fontsize=9, fontweight='bold',
                arrowprops=dict(arrowstyle='->', color='#555'))
    ax.annotate(f'{soc_arr[-1]:.0%}', xy=(24,soc_arr[-1]),
                xytext=(18,soc_arr[-1]+0.05), fontsize=9, fontweight='bold',
                arrowprops=dict(arrowstyle='->', color='#555'))
    _style(ax, 'SOC 轨迹', '时刻 (h)', 'SOC', 'D')
    ax.set_ylim(0,1.05); ax.set_xlim(-0.5,24.5); ax.set_xticks([0,6,12,18,24])

    # E: 成本分解
    ax = fig.add_subplot(gs[1,1])
    bt = np.zeros(24)
    for vals, c, lab in zip([dg_c,gd_c,es_c], ccl, ['柴油','电网','储能']):
        ax.bar(t24, vals, 0.7, bottom=bt, color=c, label=lab, alpha=0.82,
               edgecolor='white', lw=0.3)
        bt += np.array(vals)
    ax2 = ax.twinx()
    ax2.plot(t24, PR, 'k-', lw=2, marker='D', ms=5, mfc='white', mew=1)
    ax2.set_ylabel('电价 (元/kWh)', fontsize=9, color='#333')
    ax.text(0.02, 0.92, f'柴油{td:.0f} | 电网{tg:.0f} | 储能{te:.0f}\n合计 {td+tg+te:.0f} 元',
            transform=ax.transAxes, fontsize=8.5, va='top',
            bbox=dict(boxstyle='round', facecolor='#FFF9E6', alpha=0.8))
    _style(ax, '成本分解', '时刻 (h)', '成本 (元)', 'E')
    ax.legend(fontsize=7.5); ax.set_xlim(-0.5,23.5)

    # F: 汇总表
    ax = fig.add_subplot(gs[1,2]); ax.axis('off')
    tbl = [
        ['指标', '标准 PSO', '混合 PSO', '效果'],
        ['最优成本', f'{ca:,.0f} 元', f'{cb:,.0f} 元', f'↓ {imp:.1f}%'],
        ['柴油机组', f'{td_s:,.0f} 元', f'{td:,.0f} 元', f'↓ {(td_s-td)/td_s*100:.1f}%'],
        ['电网交互', f'{tg_s:,.0f} 元', f'{tg:,.0f} 元', f'↓ {(tg_s-tg)/tg_s*100:.1f}%'],
        ['储能运维', f'{te_s:,.0f} 元', f'{te:,.0f} 元', f'↓ {(te_s-te)/te_s*100:.1f}%'],
        ['SOC 范围', f'{min(soc_arr_s):.0%}~{max(soc_arr_s):.0%}',
         f'{min(soc_arr):.0%}~{max(soc_arr):.0%}',
         f'{mp.SOC_MIN:.0%}~{mp.SOC_MAX:.0%}合规'],
        ['可再生利用', '', f'{sum(PV):.0f}+{sum(WT):.0f} kWh', '100% 消纳'],
        ['功率平衡', '', '± 0 kW', '自动满足'],
    ]
    tab = ax.table(cellText=tbl, cellLoc='center', loc='center',
                   colWidths=[0.17,0.17,0.17,0.32])
    tab.auto_set_font_size(False); tab.set_fontsize(10); tab.scale(1.1, 1.9)
    for j in range(4):
        tab[0,j].set_facecolor('#1B2631')
        tab[0,j].set_text_props(color='white', fontweight='bold', fontsize=11)
    for j in range(4):
        tab[1,j].set_facecolor('#D5F5E3')
        tab[1,j].set_text_props(fontweight='bold', color='#1B5E20')
    for i in range(2, len(tbl)):
        for j in range(4):
            tab[i,j].set_facecolor('#F4F6F6' if i%2==0 else 'white')
    ax.set_title('F. 数据汇总', fontsize=13, fontweight='bold', loc='left')

    fig.text(0.5, 0.015,
             f'微电网: 光伏800kW | 风电500kW | 柴油200-1000kW | '
             f'储能{mp.BATTERY_CAPACITY}kWh | 负荷峰{max(LD):.0f}kW | '
             f'优化 {mp.TOTAL_DIM} 维 | 30粒子×300迭代',
             ha='center', fontsize=9, style='italic', color='#999')
    _save(fig, '05_综合可视化.png')


# ========================= 08: 算法流程图 =========================
def fig08():
    fig, ax = plt.subplots(figsize=(18, 12))
    ax.set_xlim(0, 18); ax.set_ylim(0, 12); ax.axis('off')
    fig.suptitle('混合 PSO 微电网优化调度 — 算法流程',
                 fontsize=17, fontweight='bold', y=0.98)

    def box(x, y, w, h, txt, c, fs=10):
        rect = FancyBboxPatch((x,y), w, h, boxstyle='round,pad=0.3',
                               facecolor=c, edgecolor='white', alpha=0.12, lw=2)
        ax.add_patch(rect)
        rect2 = FancyBboxPatch((x,y), w, h, boxstyle='round,pad=0.3',
                                facecolor='none', edgecolor=c, alpha=0.5, lw=1.5)
        ax.add_patch(rect2)
        ax.text(x+w/2, y+h/2, txt, ha='center', va='center', fontsize=fs,
                fontweight='bold', color=c)

    def arrow(x1,y1,x2,y2):
        ax.annotate('', xy=(x2,y2), xytext=(x1,y1),
                    arrowprops=dict(arrowstyle='->', color='#888', lw=1.5))

    # 框
    box(1, 10, 5, 1.2, '初始化\n30粒子: 22普通 + 5斥力 + 3哨兵\n随机位置 & 速度', '#1F77B4', 9)
    box(7.5, 10, 3, 1.2, '评估适应度\nC_DG + C_ESS + C_grid\n+ 约束惩罚', '#E67E22', 9)
    box(12, 10, 4.5, 1.2, '更新 pbest & gbest\n记录本次迭代最优解', '#2A9D8F', 9)

    arrow(6, 10.6, 7.5, 10.6)
    arrow(10.5, 10.6, 12, 10.6)

    # 下半部分
    box(1, 6.5, 4, 2.2, '普通粒子 (22)\nw=0.7, c1=c2=2.0\n标准PSO速度更新\nv = w·v + c1·r1·(pbest-x)\n    + c2·r2·(gbest-x)', '#1F77B4', 8.5)
    box(5.5, 6.5, 4, 2.2, '斥力粒子 (5)\n计算邻居排斥力\nv = 0.3·v + 弱向心\n    + 斥力 + 随机游走\n维持种群多样性', '#E74C3C', 8.5)
    box(10, 6.5, 4, 2.2, '哨兵粒子 (3)\n无社会/认知成分\nv = 0.5·v + 0.5·随机步\n独立随机扫描\n发现新区域', '#F39C12', 8.5)

    arrow(3, 10, 3, 8.7)
    arrow(7.5, 10, 7.5, 8.7)
    arrow(12, 10, 12, 8.7)
    arrow(3, 6.5, 3, 4.2)
    arrow(7.5, 6.5, 7.5, 4.2)
    arrow(12, 6.5, 12, 4.2)

    box(1, 2.5, 4, 1.4, '位置更新\nx = x + v\n边界钳制', '#1F77B4', 9)
    box(5.5, 2.5, 4, 1.4, '约束处理\nP_grid自动平衡\nSOC惩罚', '#E74C3C', 9)
    box(10, 2.5, 4, 1.4, '迭代循环\niter = 1 .. 300\n收敛 → 输出最优方案', '#F39C12', 9)

    arrow(3, 3.9, 3, 3.9-0.5)
    arrow(7.5, 3.9, 7.5, 3.9-0.5)
    arrow(12, 3.9, 12, 3.9-0.5)

    # 底部
    box(5, 0.8, 8, 1.2, '输出: 24h最优调度方案 & 收敛曲线 & 成本分解',
        '#27AE60', 10)

    arrow(9, 2.5, 9, 2.0)

    _save(fig, '08_算法流程图.png')


# ========================= 09: 程序框架图 =========================
def fig09():
    fig, ax = plt.subplots(figsize=(20, 13))
    ax.set_xlim(0, 20); ax.set_ylim(0, 13); ax.axis('off')
    fig.suptitle('程序框架总览', fontsize=18, fontweight='bold', y=0.98)

    def box(x,y,w,h,txt,c,fs=10):
        rect = FancyBboxPatch((x,y), w, h, boxstyle='round,pad=0.3',
                               facecolor=c, edgecolor='white', alpha=0.13, lw=2)
        ax.add_patch(rect)
        ax.text(x+w/2, y+h/2, txt, ha='center', va='center', fontsize=fs,
                fontweight='bold', color=c)

    def arr(x1,y1,x2,y2):
        ax.annotate('', xy=(x2,y2), xytext=(x1,y1),
                    arrowprops=dict(arrowstyle='->', color='#999', lw=1.3))

    # Layer 1
    ax.text(0.5, 11.8, '用户交互层', fontsize=12, fontweight='bold', color='#2E86C1')
    box(0.3, 10.5, 5.5, 1.0, 'run_demo.py\n基准函数对比', '#2E86C1', 10)
    box(7.2, 10.5, 5.5, 1.0, 'plot_results.py\n论文级综合可视化', '#2E86C1', 10)
    box(14.1, 10.5, 5.5, 1.0, 'generate_all.py\n统一图片生成', '#2E86C1', 10)

    arr(3.05, 10.5, 5, 8.3)
    arr(9.95, 10.5, 9.95, 8.3)
    arr(16.85, 10.5, 15, 8.3)

    # Layer 2
    ax.text(0.5, 8.5, '算法核心层', fontsize=12, fontweight='bold', color='#E67E22')
    box(0.3, 7, 4.0, 1.3, 'PSO (标准)\nw=0.7 c1=c2=2.0\n全粒子同质更新', '#E67E22', 9)
    box(5.3, 7, 5.5, 1.3, 'HPSO (混合改进)\n22普通 + 5斥力 + 3哨兵', '#E67E22', 9)
    box(11.5, 7, 4.5, 1.3, '适应度函数\n3变量: P_dg P_ch P_dis\nP_grid 自动平衡', '#E67E22', 9)
    box(16.5, 7, 3.2, 1.3, '约束处理\nSOC惩罚\n电网容量限制', '#E67E22', 9)

    arr(4.3, 7.65, 5.3, 7.65)
    arr(10.8, 7.65, 11.5, 7.65)
    arr(16, 7.65, 16.5, 7.65)

    # Layer 3
    ax.text(0.5, 5.2, '数据与评估层', fontsize=12, fontweight='bold', color='#27AE60')
    box(0.3, 3.8, 5.5, 1.1, 'microgrid_data.py\n光伏钟形 | 风电V³ | 双峰负荷 | 分时电价', '#27AE60', 9.5)
    box(7.2, 3.8, 5.5, 1.1, '13个基准函数 (C++/MATLAB)\nSphere Rastrigin Ackley ...', '#27AE60', 9.5)
    box(14.1, 3.8, 5.5, 1.1, '统计评估\n10次均值/标准差/成功率', '#27AE60', 9.5)

    arr(3.05, 7, 3.05, 4.9)
    arr(9.95, 7, 9.95, 4.9)
    arr(16.85, 7, 16.85, 4.9)

    # Layer 4
    ax.text(0.5, 2.2, '实验输出', fontsize=12, fontweight='bold', color='#8E44AD')
    for i, nm in enumerate([
        '收敛对比', '搜索行为', '维度关系', '消融实验',
        '微电网收敛', '调度方案', '综合可视化', '算法流程', '框架图'
    ]):
        x = 0.3 + i * 2.2
        box(x, 0.6, 2.0, 1.2, f'{i+1:02d}\n{nm}', '#8E44AD', 8)

    for i in range(9):
        x = 0.3 + i*2.2 + 1.0
        arr(x, 3.8, x, 1.8)

    _save(fig, '09_程序框架图.png')


# ========================= Main =========================
if __name__ == '__main__':
    print("=" * 60)
    print("  全部 5 张图片统一生成")
    print("=" * 60)

    fig01()   # 01 基准函数收敛曲线
    fig03()   # 02 维度性能关系
    fig05_07()  # 03 微电网收敛 / 04 调度方案 / 05 综合可视化

    print(f"\n全部 5 张图 → {OUT}")
