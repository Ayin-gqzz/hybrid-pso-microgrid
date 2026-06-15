"""
微电网 PSO 优化 —— 论文级可视化 v2.0
========================================
优化内容:
  - 修复所有字体警告 (¥ → 元, 去掉 monospace)
  - 更专业的配色方案
  - 更清晰的子图标签
  - DPI 200 高质量输出
  - 增强版图例和注释
"""

import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
import json, os, sys

# 字体配置 — 同时覆盖 sans-serif 和 monospace
plt.rcParams['font.sans-serif'] = ['SimHei', 'Microsoft YaHei', 'DejaVu Sans']
plt.rcParams['font.monospace'] = ['SimHei', 'Microsoft YaHei', 'DejaVu Sans Mono']
plt.rcParams['axes.unicode_minus'] = False

import microgrid_pso as mp

OUT_DIR = os.path.join(os.path.dirname(__file__), '实验结果')
os.makedirs(OUT_DIR, exist_ok=True)
np.random.seed(42)


# ────────────────────────────────────────────
# 全局配色方案 — 专业学术风格
# ────────────────────────────────────────────
C = {
    'solar':      '#F4A300',   # 光伏 - 金色
    'wind':       '#00A8E8',   # 风电 - 天蓝
    'diesel':     '#E63946',   # 柴油 - 深红
    'discharge':  '#2A9D8F',   # 放电 - 墨绿
    'charge':     '#9B59B6',   # 充电 - 紫色
    'grid':       '#457B9D',   # 电网 - 灰蓝
    'std_pso':    '#1F77B4',   # 标准PSO - 蓝
    'hyb_pso':    '#E63946',   # 混合PSO - 红
    'price':      '#2D3436',   # 电价线 - 深灰
    'bg_light':   '#F8F9FA',   # 浅背景
    'table_hdr':  '#1B2631',   # 表头 - 深蓝黑
    'table_hl':   '#D5F5E3',   # 高亮行 - 浅绿
    'soc_fill':   '#ABEBC6',   # SOC合规区
}

# ────────────────────────────────────────────
# 工具函数
# ────────────────────────────────────────────

def run_exp(max_iter=300):
    mp.load_dataset_data()  # 初始化全局变量 P_PV, P_WT, P_LOAD, ELEC_PRICE
    print("运行标准PSO...")
    np.random.seed(42)
    s = mp.StandardPSO(mp.microgrid_fitness, mp.LB, mp.UB, 30, max_iter)
    xs, cs = s.run()
    print("运行混合PSO...")
    np.random.seed(42)
    h = mp.HybridPSO(mp.microgrid_fitness, mp.LB, mp.UB, 30, max_iter)
    xh, ch = h.run()
    return {
        'std_hist': np.array(s.history),
        'hyb_hist': np.array(h.history),
        'x_std': xs, 'x_hyb': xh,
        'cost_std': cs, 'cost_hyb': ch,
    }


def _style_ax(ax, title, xlabel='', ylabel='', letter=''):
    """统一子图样式"""
    label = f'{letter}. {title}' if letter else title
    ax.set_title(label, fontsize=13, fontweight='bold', loc='left',
                 pad=10, color='#2D3436')
    if xlabel:
        ax.set_xlabel(xlabel, fontsize=10.5, color='#555')
    if ylabel:
        ax.set_ylabel(ylabel, fontsize=10.5, color='#555')
    ax.tick_params(labelsize=9, colors='#555')
    ax.grid(True, alpha=0.25, linestyle='--', linewidth=0.5)
    ax.set_facecolor('#FAFBFC')
    for spine in ax.spines.values():
        spine.set_edgecolor('#DDD')
        spine.set_linewidth(0.8)


# ────────────────────────────────────────────
# 主图
# ────────────────────────────────────────────

def plot_main(results):
    x = results['x_hyb'].reshape(mp.NUM_PERIODS, mp.VARS_PER_PERIOD)
    t24 = np.arange(mp.NUM_PERIODS)
    t25 = np.arange(mp.NUM_PERIODS + 1)
    PV, WT, LD, PR = mp.P_PV, mp.P_WT, mp.P_LOAD, mp.ELEC_PRICE

    # 计算电网功率
    Pg = np.array([LD[t]+x[t,1]-PV[t]-WT[t]-x[t,0]-x[t,2]
                   for t in range(mp.NUM_PERIODS)])

    # SOC 轨迹
    soc_kwh = mp.SOC_INIT * mp.BATTERY_CAPACITY
    soc_arr = [mp.SOC_INIT]
    for t in range(mp.NUM_PERIODS):
        soc_kwh += (x[t,1]*mp.BATTERY_EFF - x[t,2]/mp.BATTERY_EFF)
        soc_arr.append(soc_kwh / mp.BATTERY_CAPACITY)

    # 逐时成本
    dg_c = [mp.A_DG*x[t,0]**2 + mp.B_DG*x[t,0] + mp.C_DG for t in range(24)]
    gd_c = [PR[t]*Pg[t] for t in range(24)]
    es_c = [mp.COST_ESS*(x[t,1]+x[t,2]) for t in range(24)]
    tot_dg, tot_gd, tot_es = sum(dg_c), sum(gd_c), sum(es_c)

    improvement = (results['cost_std']-results['cost_hyb'])/results['cost_std']*100

    # ═══════════════ 开始绘图 ═══════════════
    fig = plt.figure(figsize=(26, 17), facecolor='white')
    gs = gridspec.GridSpec(3, 3, figure=fig, hspace=0.42, wspace=0.28,
                           height_ratios=[1, 1, 0.65],
                           left=0.04, right=0.98, top=0.94, bottom=0.06)

    # ── 总标题 ──
    fig.suptitle(
        '微电网优化调度综合对比  —  标准 PSO vs 混合 PSO (普通+斥力+哨兵)',
        fontsize=20, fontweight='bold', y=0.985, color='#1B2631'
    )

    # ══ A. 收敛曲线 ══
    ax = fig.add_subplot(gs[0, 0])
    iters = np.arange(len(results['std_hist']))
    ax.semilogy(iters, results['std_hist'], color=C['std_pso'], lw=2.2, alpha=0.9,
                label=f'标准PSO  (终值 {results["cost_std"]:.0f} 元)')
    ax.semilogy(iters, results['hyb_hist'], color=C['hyb_pso'], lw=2.2, alpha=0.9,
                label=f'混合PSO  (终值 {results["cost_hyb"]:.0f} 元)')

    # 终值标注
    y_std, y_hyb = results['std_hist'][-1], results['hyb_hist'][-1]
    ax.axhline(y=y_std, color=C['std_pso'], lw=0.6, ls=':', alpha=0.4)
    ax.axhline(y=y_hyb, color=C['hyb_pso'], lw=0.6, ls=':', alpha=0.4)

    # 成本降低标签
    ax.text(0.58, 0.84, f'成本降低\n{improvement:.1f} %', transform=ax.transAxes,
            fontsize=16, fontweight='bold', color='#27AE60', ha='center',
            bbox=dict(boxstyle='round,pad=0.6', facecolor='#EAFAF1',
                      edgecolor='#27AE60', alpha=0.9))
    _style_ax(ax, '收敛曲线', '迭代次数', '最优成本 (元, 对数坐标)', 'A')
    ax.legend(fontsize=9, loc='upper right', framealpha=0.85, edgecolor='#DDD')

    # ══ B. 供需平衡 ══
    ax = fig.add_subplot(gs[0, 1])
    ax.fill_between(t24, 0, PV, color=C['solar'], alpha=0.75, label='光伏')
    ax.fill_between(t24, PV, PV+WT, color=C['wind'], alpha=0.75, label='风电')
    ax.fill_between(t24, PV+WT, PV+WT+x[:,0], color=C['diesel'], alpha=0.65, label='柴油机组')
    base = PV+WT+x[:,0]
    extra = np.maximum(Pg, 0) + np.maximum(x[:,2], 0)
    ax.fill_between(t24, base, base+extra, color=C['grid'], alpha=0.5, label='电网+放电')
    ax.plot(t24, LD+x[:,1], 'k-', lw=2.2, label='总需求 (负荷+充电)')
    ax.plot(t24, LD, 'k--', lw=0.8, alpha=0.35)
    _style_ax(ax, '功率供需平衡', '时刻 (h)', '功率 (kW)', 'B')
    ax.legend(fontsize=7.5, loc='upper left', ncol=2, framealpha=0.8, edgecolor='#DDD')
    ax.set_xlim(0, 23); ax.set_ylim(0, max(LD+x[:,1])*1.12)

    # ══ C. 各机组出力 ══
    ax = fig.add_subplot(gs[0, 2])
    w = 0.18
    ax.bar(t24-3*w/2, x[:,0], w, color=C['diesel'], alpha=0.85, label='柴油机组', lw=0)
    ax.bar(t24-w/2,   x[:,2], w, color=C['discharge'], alpha=0.85, label='储能放电', lw=0)
    ax.bar(t24+w/2,  -x[:,1], w, color=C['charge'], alpha=0.85, label='储能充电', lw=0)
    ax.bar(t24+3*w/2, Pg,     w, color=C['grid'], alpha=0.85, label='电网交互', lw=0)
    ax.axhline(y=0, color='#333', lw=0.7)
    _style_ax(ax, '各机组优化出力', '时刻 (h)', '功率 (kW)', 'C')
    ax.legend(fontsize=8, loc='lower left', ncol=2, framealpha=0.8, edgecolor='#DDD')
    ax.set_xlim(-0.5, 23.5)

    # ══ D. SOC 轨迹 ══
    ax = fig.add_subplot(gs[1, 0])
    ax.fill_between(t25, mp.SOC_MIN, mp.SOC_MAX, color=C['soc_fill'], alpha=0.5, label='合规区间')
    ax.plot(t25, soc_arr, 'b-', lw=3, marker='o', markersize=5.5,
            markerfacecolor='white', markeredgewidth=1.5)
    ax.axhline(mp.SOC_MIN, color='#E74C3C', ls='--', lw=1.2, alpha=0.7)
    ax.axhline(mp.SOC_MAX, color='#E74C3C', ls='--', lw=1.2, alpha=0.7)
    ax.axhline(mp.SOC_INIT, color='#7F8C8D', ls=':', lw=1.2)

    # 标注
    ax.annotate(f'起始 {soc_arr[0]:.0%}', xy=(0, soc_arr[0]),
                xytext=(2.5, soc_arr[0]+0.06), fontsize=9, fontweight='bold',
                arrowprops=dict(arrowstyle='->', color='#555'))
    ax.annotate(f'终止 {soc_arr[-1]:.0%}', xy=(24, soc_arr[-1]),
                xytext=(17, soc_arr[-1]+0.06), fontsize=9, fontweight='bold',
                arrowprops=dict(arrowstyle='->', color='#555'))

    custom_lines = [
        Line2D([0],[0], color='b', lw=2.5, marker='o', markersize=5,
               markerfacecolor='white', markeredgewidth=1.5, label='SOC 轨迹'),
        Patch(facecolor=C['soc_fill'], alpha=0.5, label=f'合规区 {mp.SOC_MIN:.0%}~{mp.SOC_MAX:.0%}'),
        Line2D([0],[0], color='#E74C3C', ls='--', lw=1.2, label='SOC 限值'),
    ]
    ax.legend(handles=custom_lines, fontsize=9, loc='lower right', framealpha=0.8, edgecolor='#DDD')
    _style_ax(ax, '储能 SOC 变化', '时刻 (h)', '荷电状态 (SOC)', 'D')
    ax.set_ylim(0, 1.08); ax.set_xlim(-0.5, 24.5)
    ax.set_xticks([0, 4, 8, 12, 16, 20, 24])

    # ══ E. 成本分解 + 电价 ══
    ax = fig.add_subplot(gs[1, 1])
    cc = [C['diesel'], C['grid'], C['charge']]
    labels = ['柴油机组', '电网交互', '储能运维']
    bt = np.zeros(24)
    for vals, color, label in zip([dg_c, gd_c, es_c], cc, labels):
        ax.bar(t24, vals, 0.7, bottom=bt, color=color, label=label, alpha=0.82,
               edgecolor='white', lw=0.3)
        bt += np.array(vals)

    ax2 = ax.twinx()
    ax2.plot(t24, PR, color=C['price'], lw=2.2, marker='D', markersize=5.5,
             markerfacecolor='white', markeredgewidth=1.2, label='分时电价')
    ax2.fill_between(t24, 0, PR, alpha=0.04, color='black')
    ax2.set_ylabel('电价 (元/kWh)', fontsize=10.5, color=C['price'])

    # 成本摘要
    ax.text(0.02, 0.93,
            f'柴油机组 {tot_dg:>6.0f} 元\n'
            f'电网交互 {tot_gd:>6.0f} 元\n'
            f'储能运维 {tot_es:>6.0f} 元\n'
            f'合计     {tot_dg+tot_gd+tot_es:>6.0f} 元',
            transform=ax.transAxes, fontsize=8.5, verticalalignment='top',
            bbox=dict(boxstyle='round,pad=0.5', facecolor='#FFF9E6',
                      edgecolor='#E0D5B7', alpha=0.9))

    _style_ax(ax, '逐时成本与分时电价', '时刻 (h)', '成本 (元)', 'E')
    lines1, labels1 = ax.get_legend_handles_labels()
    lines2, labels2 = ax2.get_legend_handles_labels()
    ax.legend(lines1+lines2, labels1+labels2, fontsize=8, loc='upper right',
              framealpha=0.8, edgecolor='#DDD')
    ax.set_xlim(-0.5, 23.5)

    # ══ F. 储能策略 vs 电价 ══
    ax = fig.add_subplot(gs[1, 2])
    ax.fill_between(t24, 0, x[:,1], color=C['charge'], alpha=0.55, label='储能充电')
    ax.fill_between(t24, 0, -x[:,2], color=C['discharge'], alpha=0.55, label='储能放电')
    ax.axhline(y=0, color='#333', lw=0.5)
    ax2 = ax.twinx()
    ax2.plot(t24, PR, color='#E74C3C', lw=2.2, alpha=0.75, label='分时电价')
    ax2.fill_between(t24, 0, PR, alpha=0.06, color='red')
    ax2.set_ylabel('电价 (元/kWh)', fontsize=10.5, color='#E74C3C')

    # 策略标注
    ch_peaks = [t for t in range(24) if PR[t]<0.5 and x[t,1]>120]
    ds_peaks = [t for t in range(24) if PR[t]>1.0 and x[t,2]>120]
    if ch_peaks:
        ti = ch_peaks[0]
        ax.annotate('谷时低价\n大量充电', xy=(ti, x[ti,1]),
                    xytext=(ti-3, 420), fontsize=9, color='#6C3483',
                    ha='center', fontweight='bold',
                    arrowprops=dict(arrowstyle='->', color='#6C3483', lw=1.5),
                    bbox=dict(boxstyle='round', facecolor='#F4ECF7', alpha=0.8))
    if ds_peaks:
        ti = ds_peaks[0]
        ax.annotate('峰时高价\n释放储能', xy=(ti, -x[ti,2]),
                    xytext=(ti+3, -420), fontsize=9, color='#1E8449',
                    ha='center', fontweight='bold',
                    arrowprops=dict(arrowstyle='->', color='#1E8449', lw=1.5),
                    bbox=dict(boxstyle='round', facecolor='#E8F8F5', alpha=0.8))
    _style_ax(ax, '储能充放电策略', '时刻 (h)', '充放电功率 (kW)', 'F')
    ax.legend(fontsize=8, loc='upper left', framealpha=0.8, edgecolor='#DDD')
    ax.set_xlim(-0.5, 23.5)

    # ══ G. 汇总表 ══
    ax = fig.add_subplot(gs[2, :]); ax.axis('off')
    tbl = [
        ['  指标  ', '  标准 PSO  ', '  混合 PSO  ', '  效果  '],
        [f'最优成本', f'{results["cost_std"]:,.2f} 元', f'{results["cost_hyb"]:,.2f} 元',
         f'{improvement:.1f} %  ↓   (成本降低)'],
        [f'柴油机组成本', '', f'{tot_dg:,.2f} 元', '24h 连续运行'],
        [f'电网交互成本', '', f'{tot_gd:,.2f} 元', '购售电净支出'],
        [f'储能运维成本', '', f'{tot_es:,.2f} 元', '充放电损耗'],
        [f'SOC 范围', '', f'{min(soc_arr):.0%} ~ {max(soc_arr):.0%}',
         f'合规区间: {mp.SOC_MIN:.0%} ~ {mp.SOC_MAX:.0%}'],
        [f'可再生能源利用', '', f'PV {sum(PV):.0f} + WT {sum(WT):.0f} kWh',
         '100% 消纳'],
        [f'功率平衡', '', '± 0 kW', 'P_grid 自动补偿'],
    ]
    tab = ax.table(cellText=tbl, cellLoc='center', loc='center',
                   colWidths=[0.15, 0.18, 0.18, 0.30])
    tab.auto_set_font_size(False); tab.set_fontsize(10.5); tab.scale(1.15, 2.0)

    # 表头
    for j in range(4):
        tab[0, j].set_facecolor(C['table_hdr'])
        tab[0, j].set_text_props(color='white', fontweight='bold', fontsize=11.5)
    # 高亮行
    for j in range(4):
        tab[1, j].set_facecolor(C['table_hl'])
        tab[1, j].set_text_props(fontweight='bold', color='#1B5E20')
    # 其余行样式
    for i in range(2, len(tbl)):
        for j in range(4):
            if i % 2 == 0:
                tab[i, j].set_facecolor('#F4F6F6')
            else:
                tab[i, j].set_facecolor('white')
    ax.set_title('G.  实验数据汇总', fontsize=14, fontweight='bold',
                 loc='left', x=0.03, y=0.88, color='#2D3436')

    # ── 底部注记 ──
    fig.text(0.5, 0.012,
             f'微电网规模: 光伏 800 kW  |  风电 500 kW  |  柴油机组 200–1000 kW  |  '
             f'储能 {mp.BATTERY_CAPACITY} kWh  |  负荷峰 {max(LD):.0f} kW  |  '
             f'优化 72 维 (24h x 3 变量) = 30 粒子 x 300 迭代',
             ha='center', fontsize=10, style='italic', color='#999')

    path = os.path.join(OUT_DIR, '07_综合可视化.png')
    fig.savefig(path, dpi=200, bbox_inches='tight', facecolor='white', edgecolor='none')
    print(f'\n[OK] 综合可视化: {path}')
    return path


# ────────────────────────────────────────────
# PCA 图（优化版）
# ────────────────────────────────────────────

def plot_pca(results):
    try:
        from sklearn.decomposition import PCA
    except ImportError:
        print('\n[!] sklearn 未安装，跳过 PCA (pip install scikit-learn)')
        return None

    np.random.seed(42)
    h = mp.HybridPSO(mp.microgrid_fitness, mp.LB, mp.UB, 30, 300)

    snapshots = [0, 30, 100, 299]
    pos_by_type = {t: {0:[], 1:[], 2:[]} for t in snapshots}
    for _ in range(300):
        h.step()
        it = len(h.history)-1
        if it in snapshots:
            for i in range(30):
                pos_by_type[it][h.types[i]].append(h.swarm_x[i].copy())

    all_pos = np.vstack([np.array(pos_by_type[t][pt])
                         for t in snapshots for pt in [0,1,2]
                         if len(pos_by_type[t][pt])>0])
    all_2d = PCA(n_components=2).fit_transform(all_pos)

    idx = 0
    reduced = {t: {0:[], 1:[], 2:[]} for t in snapshots}
    for t in snapshots:
        for pt in [0,1,2]:
            n = len(pos_by_type[t][pt])
            reduced[t][pt] = all_2d[idx:idx+n]; idx += n

    fig, axes = plt.subplots(1, 4, figsize=(24, 5.5), facecolor='white')
    fig.suptitle('混合 PSO 粒子群搜索行为分析  (PCA 降维: 72D → 2D)',
                 fontsize=16, fontweight='bold', y=0.96, color='#1B2631')

    colors = {0: '#1F77B4', 1: '#E67E22', 2: '#C0392B'}
    labels = {0: '普通粒子 (22)', 1: '斥力粒子 (5)', 2: '哨兵粒子 (3)'}
    markers = {0: 'o', 1: 's', 2: '^'}
    zorders = {0: 3, 1: 6, 2: 9}

    for ai, ts in enumerate(snapshots):
        ax = axes[ai]
        for pt in [0, 1, 2]:
            pos = reduced[ts][pt]
            if len(pos)==0: continue
            ax.scatter(pos[:,0], pos[:,1], s=85 if pt else 50,
                       c=colors[pt], marker=markers[pt], edgecolors='white',
                       lw=0.6, label=labels[pt], alpha=0.82,
                       zorder=zorders[pt])
        ax.set_title(f'迭代 {ts}', fontsize=14, fontweight='bold', color='#2D3436')
        ax.set_xlabel('PC1', fontsize=10, color='#777')
        if ai==0: ax.set_ylabel('PC2', fontsize=10, color='#777')
        ax.grid(True, alpha=0.25, linestyle='--'); ax.set_facecolor('#FAFBFC')
        for spine in ax.spines.values():
            spine.set_edgecolor('#DDD'); spine.set_linewidth(0.8)
        if ai==3:
            ax.legend(fontsize=10, loc='upper right', markerscale=1.1,
                      framealpha=0.85, edgecolor='#DDD')

    axes[0].text(0.02, 0.94, '初始分布\n均匀分散', transform=axes[0].transAxes,
                 fontsize=10, color='#555',
                 bbox=dict(boxstyle='round', facecolor='#FFF9E6', alpha=0.85))
    axes[3].text(0.02, 0.94, '最终分布\n收敛至最优', transform=axes[3].transAxes,
                 fontsize=10, color='#1B5E20',
                 bbox=dict(boxstyle='round', facecolor='#D5F5E3', alpha=0.85))

    fig.text(0.5, 0.015,
             '普通粒子: 精细搜索  |  斥力粒子: 维持多样性 & 防早熟  |  哨兵粒子: 全局随机扫描',
             ha='center', fontsize=11, style='italic', color='#999')

    plt.tight_layout(rect=[0, 0.04, 1, 0.91])
    p = os.path.join(OUT_DIR, '08_粒子搜索行为.png')
    fig.savefig(p, dpi=200, bbox_inches='tight', facecolor='white', edgecolor='none')
    print(f'[OK] 粒子搜索行为: {p}')
    return p


# ────────────────────────────────────────────
# Main
# ────────────────────────────────────────────
if __name__ == '__main__':
    print("=" * 60)
    print("  微电网 PSO 优化 — 论文级可视化 v2.0")
    print("=" * 60)
    results = run_exp(300)
    plot_main(results)
    plot_pca(results)
    print(f"\n所有图片 -> {OUT_DIR}")
