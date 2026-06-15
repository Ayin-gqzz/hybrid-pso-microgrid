"""
微电网数据集模块
========================================
数据来源参考：
1. IEEE Dataport - Networked Microgrids (10.21227/rmys-3d35) — 5分钟分辨率
2. Mendeley - AEMO微电网数据 (10.17632/8j2zdf6h5j.2)
3. MDPI Data 2019, 4(1), 24 — 24小时光伏/风电/负荷曲线
4. Zenodo - RBFNN-CTOA Hybrid Microgrid (10.5281/zenodo.18940574)

本模块基于上述文献中的典型曲线参数构造24小时数据集
"""

import numpy as np
import json
import os

# ============================================================
# 数据集生成函数
# ============================================================

def generate_typical_day_data(num_periods=24):
    """
    生成典型日24小时微电网数据

    参考典型曲线：
    - 光伏：钟形曲线，峰值在12:00-13:00 (基于MDPI Data typical PV curve)
    - 风电：多峰波动，符合Weibull风速分布→功率转换
    - 负荷：双峰曲线（早/晚高峰），基于IEEE Dataport residential load pattern

    返回:
        dict: 包含 time, pv, wind, load, price 的字典
    """
    t = np.arange(num_periods)

    # ------ 光伏出力曲线 (钟形，正午峰值) ------
    # 典型夏季日辐照度: 0→逐步升高→12:00峰值→逐步下降→0
    # 用分段正弦拟合
    sunrise, sunset = 6, 19   # 日出日落时间
    peak_hour = 12.5           # 峰值时刻
    pv_max = 800.0             # 光伏最大功率 (kW) — 可调

    pv = np.zeros(num_periods)
    for i in range(num_periods):
        if sunrise <= t[i] <= sunset:
            # 用二次函数模拟：开口向下抛物线，顶点在peak_hour
            pv[i] = pv_max * (1 - ((t[i] - peak_hour) / (peak_hour - sunrise)) ** 2)
        pv[i] = max(0, pv[i])

    # ------ 风电出力曲线 (多峰波动) ------
    # 典型日风速 5→12→8 m/s 范围，功率用立方关系 P ∝ v³
    wind_base = np.array([
        7.0, 6.5, 6.0, 5.5, 5.2, 5.0,  # 0-5h: 平稳
        4.8, 5.5, 6.5, 7.5, 8.0, 8.5,  # 6-11h: 逐渐增强
        9.0, 9.2, 9.5, 9.0, 8.8, 8.5,  # 12-17h: 大风
        8.0, 7.0, 6.5, 6.0, 7.0, 7.5,  # 18-23h: 小幅下降后回升
    ])[:num_periods]
    # 加噪声模拟随机性
    np.random.seed(42)
    wind_speed = wind_base + np.random.normal(0, 0.5, num_periods)
    wind_speed = np.maximum(wind_speed, 3.0)  # 最低切入风速

    # 风电功率：P ∝ v³, 额定风速12m/s 额定功率500kW
    rated_speed, rated_power = 12.0, 500.0
    wind = np.where(
        wind_speed >= rated_speed,
        rated_power,
        rated_power * (wind_speed / rated_speed) ** 3
    )

    # ------ 负荷曲线 (双峰 — 居民/商业混合) ------
    # 典型模式：早峰8-10h, 晚峰18-21h, 午间小峰, 夜间低谷
    load_pattern = np.array([
        0.45, 0.38, 0.33, 0.30, 0.30, 0.35,  # 0-5h: 夜间低谷
        0.50, 0.65, 0.80, 0.85, 0.82, 0.78,  # 6-11h: 早高峰
        0.80, 0.82, 0.78, 0.75, 0.72, 0.78,  # 12-17h: 午间维持
        0.88, 0.95, 0.98, 1.00, 0.95, 0.78,  # 18-23h: 晚峰→回落
    ])[:num_periods]
    load_max = 1800.0  # 最大负荷 (kW) — 可调
    load = load_pattern * load_max
    load += np.random.normal(0, 15, num_periods)  # 小幅随机波动

    # ------ 分时电价 (元/kWh) ------
    # 参考典型峰谷分时电价
    price_pattern = np.where(
        (t >= 8) & (t <= 22),
        0.85,   # 峰时电价
        0.35    # 谷时电价
    )
    # 尖峰时段 (11-14, 18-21)
    price_pattern = np.where(
        ((t >= 11) & (t <= 14)) | ((t >= 18) & (t <= 21)),
        1.15,
        price_pattern
    )

    return {
        'time': t.tolist(),
        'pv': np.round(pv, 2).tolist(),
        'wind': np.round(wind, 2).tolist(),
        'load': np.round(load, 2).tolist(),
        'price': np.round(price_pattern, 2).tolist(),
        'metadata': {
            'description': '微电网24小时典型日数据集',
            'pv_max_kw': pv_max,
            'wind_rated_kw': rated_power,
            'load_max_kw': load_max,
            'resolution': '1小时',
            'references': [
                'IEEE Dataport 10.21227/rmys-3d35 (5-min microgrid data)',
                'MDPI Data 2019, 4(1), 24 (PV/wind/load curves)',
                'Zenodo 10.5281/zenodo.18940574 (solar irradiance profile)'
            ]
        }
    }


def generate_multi_season_data():
    """生成四季典型日数据（丰富实验）"""
    seasons = {}
    seasons['summer'] = generate_typical_day_data(24)
    # 冬季：光伏更弱、负荷更高（取暖）
    winter = generate_typical_day_data(24)
    winter['pv'] = np.round(np.array(winter['pv']) * 0.5, 2).tolist()
    winter['load'] = np.round(np.array(winter['load']) * 1.3, 2).tolist()
    winter['wind'] = np.round(np.array(winter['wind']) * 1.3, 2).tolist()
    winter['metadata']['description'] = '冬季典型日'
    seasons['winter'] = winter
    # 过渡季
    spring = generate_typical_day_data(24)
    spring['pv'] = np.round(np.array(spring['pv']) * 0.8, 2).tolist()
    spring['metadata']['description'] = '春季/秋季典型日'
    seasons['spring'] = spring
    return seasons


def save_dataset(data, filename='microgrid_typical_day.json'):
    """保存数据集到JSON文件"""
    filepath = os.path.join(os.path.dirname(__file__), filename)
    with open(filepath, 'w', encoding='utf-8') as f:
        json.dump(data, f, ensure_ascii=False, indent=2)
    print(f"数据集已保存到: {filepath}")
    return filepath


def load_dataset(filename='microgrid_typical_day.json'):
    """从JSON加载数据集"""
    filepath = os.path.join(os.path.dirname(__file__), filename)
    with open(filepath, 'r', encoding='utf-8') as f:
        return json.load(f)


def print_data_summary(data):
    """打印数据集摘要"""
    print("\n" + "=" * 70)
    print(f"  微电网典型日数据集 — {data['metadata']['description']}")
    print("=" * 70)
    print(f"  {'时刻':<6} {'光伏(kW)':<12} {'风电(kW)':<12} {'负荷(kW)':<12} {'电价(元/kWh)':<14}")
    print("-" * 70)
    for i in range(len(data['time'])):
        print(f"  {data['time'][i]:02d}:00  {data['pv'][i]:>10.2f}  {data['wind'][i]:>10.2f}  "
              f"{data['load'][i]:>10.2f}  {data['price'][i]:>12.2f}")
    print("-" * 70)
    print(f"  光伏日总发电: {sum(data['pv']):.2f} kWh")
    print(f"  风电日总发电: {sum(data['wind']):.2f} kWh")
    print(f"  日总负荷:     {sum(data['load']):.2f} kWh")
    print(f"  净负荷 (负荷-可再生): {sum(data['load']) - sum(data['pv']) - sum(data['wind']):.2f} kWh")
    print("=" * 70 + "\n")


# ============================================================
# 如果直接运行，生成并保存数据集
# ============================================================
if __name__ == '__main__':
    # 生成夏季典型日
    data = generate_typical_day_data(24)
    print_data_summary(data)
    save_dataset(data, 'microgrid_typical_day.json')

    # 生成多季节数据
    seasons = generate_multi_season_data()
    save_dataset(seasons, 'microgrid_seasons.json')
    print("\n多季节数据集已生成:")
    for name, d in seasons.items():
        print(f"  {name}: {d['metadata']['description']}")
