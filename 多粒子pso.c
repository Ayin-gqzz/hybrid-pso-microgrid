#include <stdio.h>
#include <stdlib.h>
#include <math.h>
#include <time.h>
#include <string.h>

#define DIM 10              // 搜索空间的维度
#define NUM_PARTICLES 30    // 粒子总数
#define NUM_SCOUTS 3        // 哨兵粒子数量
#define NUM_REPULSIVE 5     // 斥力粒子数量
#define NUM_ORDINARY 22     // 普通粒子数量 (30 - 3 - 5 = 22)
#define MAX_ITER 500        // 最大迭代次数
#define X_MIN -5.12         // 搜索边界的最小值
#define X_MAX 5.12          // 搜索边界的最大值
#define STAGNATION_LIMIT 50 // 连续多少代没改进就判定收敛
#define REPULSION_RADIUS 2.0 // 斥力作用半径
#define REPULSION_STRENGTH 0.5 // 斥力强度
#define RUNS 30             // 独立运行次数
#define SUCCESS_THRESHOLD 1e-6 // 成功阈值（适应度小于此值视为成功）

// ============================================================
// 随机数生成：线性同余法
// ============================================================
static unsigned long rng_state = 123456789UL;

double rand_double(double min, double max) {
    rng_state = rng_state * 6364136223846793005ULL + 1442695040888963407ULL;
    double t = (double)(rng_state >> 33) / (double)(1ULL << 31);
    return min + (max - min) * t;
}

// ============================================================
// 测试函数集
// ============================================================
double sphere(double x[DIM]) {
    double sum = 0;
    for (int i = 0; i < DIM; i++) {
        sum += x[i] * x[i];
    }
    return sum;
}

double rastrigin(double x[DIM]) {
    double A = 10.0;
    double sum = A * DIM;
    for (int i = 0; i < DIM; i++) {
        sum += (x[i] * x[i] - A * cos(2.0 * 3.14159265358979323846 * x[i]));
    }
    return sum;
}

double rosenbrock(double x[DIM]) {
    double sum = 0;
    for (int i = 0; i < DIM - 1; i++) {
        double a = 1.0 - x[i];
        double b = x[i + 1] - x[i] * x[i];
        sum += 100.0 * b * b + a * a;
    }
    return sum;
}

double ackley(double x[DIM]) {
    double sum1 = 0, sum2 = 0;
    for (int i = 0; i < DIM; i++) {
        sum1 += x[i] * x[i];
        sum2 += cos(2.0 * 3.14159265358979323846 * x[i]);
    }
    return -20.0 * exp(-0.2 * sqrt(sum1 / DIM)) - exp(sum2 / DIM) + 20.0 + 2.718281828;
}

// ============================================================
// 粒子类型枚举
// ============================================================
#define TYPE_ORDINARY 0
#define TYPE_REPULSIVE 1
#define TYPE_SCOUT 2

// ============================================================
// 粒子结构体
// ============================================================
typedef struct {
    double x[DIM];
    double v[DIM];
    double pbest_x[DIM];
    double pbest_fitness;
    int particle_type;
} Particle;

// ============================================================
// 工具函数
// ============================================================
void init_particle(Particle *p, int type, double v_max, double *gbest_x, double *gbest_fitness, double (*func)(double*)) {
    for (int d = 0; d < DIM; d++) {
        p->x[d] = rand_double(X_MIN, X_MAX);
        p->v[d] = rand_double(-v_max, v_max);
        p->pbest_x[d] = p->x[d];
    }
    p->pbest_fitness = func(p->x);
    p->particle_type = type;

    if (p->pbest_fitness < *gbest_fitness) {
        *gbest_fitness = p->pbest_fitness;
        memcpy(gbest_x, p->x, sizeof(double) * DIM);
    }
}

void clamp_position(double *x) {
    for (int d = 0; d < DIM; d++) {
        if (x[d] < X_MIN) x[d] = X_MIN;
        if (x[d] > X_MAX) x[d] = X_MAX;
    }
}

void copy_position(double *dst, double *src) {
    memcpy(dst, src, sizeof(double) * DIM);
}

double distance(Particle *a, Particle *b) {
    double dist = 0;
    for (int d = 0; d < DIM; d++) {
        double diff = a->x[d] - b->x[d];
        dist += diff * diff;
    }
    return sqrt(dist);
}

void compute_repulsion(Particle *p, Particle swarm[], int swarm_size, double repulsion[]) {
    for (int d = 0; d < DIM; d++) {
        repulsion[d] = 0;
    }

    for (int i = 0; i < swarm_size; i++) {
        if (&swarm[i] == p) continue;

        double dist = distance(p, &swarm[i]);

        if (dist < REPULSION_RADIUS && dist > 1e-10) {
            for (int d = 0; d < DIM; d++) {
                double direction = p->x[d] - swarm[i].x[d];
                double force = REPULSION_STRENGTH / (dist * dist);
                repulsion[d] += force * direction;
            }
        }
    }

    double repulsion_norm = 0;
    for (int d = 0; d < DIM; d++) {
        repulsion_norm += repulsion[d] * repulsion[d];
    }
    repulsion_norm = sqrt(repulsion_norm);

    if (repulsion_norm > 1.0) {
        for (int d = 0; d < DIM; d++) {
            repulsion[d] /= repulsion_norm;
        }
    }
}

// ============================================================
// 统计结果结构体
// ============================================================
typedef struct {
    double best;        // 最优值
    double worst;       // 最差值
    double mean;        // 平均值
    double std;         // 标准差
    double median;      // 中位数
    int success_count;  // 成功次数
    double success_rate;// 成功率
    double avg_iter;    // 平均收敛代数
    double avg_time;    // 平均运行时间
} Statistics;

// ============================================================
// 计算统计指标
// ============================================================
Statistics calc_statistics(double results[], int iters[], int count) {
    Statistics stat;

    // 计算最优、最差、平均
    stat.best = results[0];
    stat.worst = results[0];
    double sum = 0;
    for (int i = 0; i < count; i++) {
        if (results[i] < stat.best) stat.best = results[i];
        if (results[i] > stat.worst) stat.worst = results[i];
        sum += results[i];
    }
    stat.mean = sum / count;

    // 计算标准差
    double variance = 0;
    for (int i = 0; i < count; i++) {
        variance += (results[i] - stat.mean) * (results[i] - stat.mean);
    }
    stat.std = sqrt(variance / count);

    // 计算中位数（排序）
    double sorted[RUNS];
    memcpy(sorted, results, sizeof(double) * count);
    for (int i = 0; i < count - 1; i++) {
        for (int j = i + 1; j < count; j++) {
            if (sorted[i] > sorted[j]) {
                double temp = sorted[i];
                sorted[i] = sorted[j];
                sorted[j] = temp;
            }
        }
    }
    stat.median = sorted[count / 2];

    // 计算成功率
    stat.success_count = 0;
    for (int i = 0; i < count; i++) {
        if (results[i] < SUCCESS_THRESHOLD) stat.success_count++;
    }
    stat.success_rate = (double)stat.success_count / count * 100.0;

    // 计算平均收敛代数
    double iter_sum = 0;
    for (int i = 0; i < count; i++) {
        iter_sum += iters[i];
    }
    stat.avg_iter = iter_sum / count;

    return stat;
}

// ============================================================
// 标准PSO
// ============================================================
double run_standard_pso(int *out_iter, double (*func)(double*)) {
    double w = 0.7, c1 = 2.0, c2 = 2.0;
    double v_max = (X_MAX - X_MIN) * 0.2;

    Particle swarm[NUM_PARTICLES];
    double gbest_x[DIM];
    double gbest_fitness = 1e9;

    for (int i = 0; i < NUM_PARTICLES; i++)
        init_particle(&swarm[i], TYPE_ORDINARY, v_max, gbest_x, &gbest_fitness, func);

    int stagnation = 0;
    double prev_gbest = gbest_fitness;

    for (int iter = 0; iter < MAX_ITER; iter++) {
        for (int i = 0; i < NUM_PARTICLES; i++) {
            for (int d = 0; d < DIM; d++) {
                double r1 = rand_double(0, 1);
                double r2 = rand_double(0, 1);
                swarm[i].v[d] = w * swarm[i].v[d] +
                                c1 * r1 * (swarm[i].pbest_x[d] - swarm[i].x[d]) +
                                c2 * r2 * (gbest_x[d] - swarm[i].x[d]);
                swarm[i].x[d] += swarm[i].v[d];
            }
            clamp_position(swarm[i].x);

            double fit = func(swarm[i].x);
            if (fit < swarm[i].pbest_fitness) {
                swarm[i].pbest_fitness = fit;
                copy_position(swarm[i].pbest_x, swarm[i].x);
            }
            if (fit < gbest_fitness) {
                gbest_fitness = fit;
                copy_position(gbest_x, swarm[i].x);
            }
        }

        if (fabs(prev_gbest - gbest_fitness) < 1e-10) {
            stagnation++;
            if (stagnation >= STAGNATION_LIMIT) {
                *out_iter = iter;
                return gbest_fitness;
            }
        } else {
            stagnation = 0;
            prev_gbest = gbest_fitness;
        }
    }
    *out_iter = MAX_ITER;
    return gbest_fitness;
}

// ============================================================
// 混合PSO：普通粒子 + 斥力粒子 + 哨兵粒子
// ============================================================
double run_hybrid_pso(int *out_iter, double (*func)(double*)) {
    double w = 0.7, c1 = 2.0, c2 = 2.0;
    double v_max = (X_MAX - X_MIN) * 0.2;
    double scout_w = 0.5;

    Particle swarm[NUM_PARTICLES];
    double gbest_x[DIM];
    double gbest_fitness = 1e9;

    for (int i = 0; i < NUM_PARTICLES; i++) {
        int type;
        if (i < NUM_ORDINARY) {
            type = TYPE_ORDINARY;
        } else if (i < NUM_ORDINARY + NUM_REPULSIVE) {
            type = TYPE_REPULSIVE;
        } else {
            type = TYPE_SCOUT;
        }
        init_particle(&swarm[i], type, v_max, gbest_x, &gbest_fitness, func);
    }

    int stagnation = 0;
    double prev_gbest = gbest_fitness;

    for (int iter = 0; iter < MAX_ITER; iter++) {
        for (int i = 0; i < NUM_PARTICLES; i++) {
            if (swarm[i].particle_type == TYPE_ORDINARY) {
                for (int d = 0; d < DIM; d++) {
                    double r1 = rand_double(0, 1);
                    double r2 = rand_double(0, 1);
                    swarm[i].v[d] = w * swarm[i].v[d] +
                                    c1 * r1 * (swarm[i].pbest_x[d] - swarm[i].x[d]) +
                                    c2 * r2 * (gbest_x[d] - swarm[i].x[d]);
                    swarm[i].x[d] += swarm[i].v[d];
                }
            } else if (swarm[i].particle_type == TYPE_REPULSIVE) {
                double repulsion[DIM];
                compute_repulsion(&swarm[i], swarm, NUM_PARTICLES, repulsion);

                for (int d = 0; d < DIM; d++) {
                    double r = rand_double(0, 1);
                    double random_walk = rand_double(-v_max, v_max) * r;
                    double weak_attraction = 0.1 * (gbest_x[d] - swarm[i].x[d]);

                    swarm[i].v[d] = 0.3 * swarm[i].v[d] +
                                    weak_attraction +
                                    repulsion[d] +
                                    random_walk;
                    swarm[i].x[d] += swarm[i].v[d];
                }
            } else {
                for (int d = 0; d < DIM; d++) {
                    double r = rand_double(0, 1);
                    swarm[i].v[d] = scout_w * swarm[i].v[d] +
                                    (1.0 - scout_w) * rand_double(-v_max, v_max) * r;
                    swarm[i].x[d] += swarm[i].v[d];
                }
            }
            clamp_position(swarm[i].x);

            double fit = func(swarm[i].x);
            if (fit < swarm[i].pbest_fitness) {
                swarm[i].pbest_fitness = fit;
                copy_position(swarm[i].pbest_x, swarm[i].x);
            }
            if (fit < gbest_fitness) {
                gbest_fitness = fit;
                copy_position(gbest_x, swarm[i].x);
            }
        }

        if (fabs(prev_gbest - gbest_fitness) < 1e-10) {
            stagnation++;
            if (stagnation >= STAGNATION_LIMIT) {
                *out_iter = iter;
                return gbest_fitness;
            }
        } else {
            stagnation = 0;
            prev_gbest = gbest_fitness;
        }
    }
    *out_iter = MAX_ITER;
    return gbest_fitness;
}

// ============================================================
// 主函数：多函数对比实验
// ============================================================
int main() {
    srand((unsigned)time(NULL));
    rng_state = (unsigned long)time(NULL);

    // 定义测试函数
    struct {
        char name[20];
        double (*func)(double*);
        double optimal;  // 理论最优值
    } test_funcs[] = {
        {"Sphere", sphere, 0.0},
        {"Rastrigin", rastrigin, 0.0},
        {"Rosenbrock", rosenbrock, 0.0},
        {"Ackley", ackley, 0.0}
    };
    int num_funcs = 4;

    printf("================================================================\n");
    printf("  混合PSO算法 (普通+斥力+哨兵) 性能对比实验\n");
    printf("  维度: D=%d | 粒子数: %d | 运行次数: %d\n", DIM, NUM_PARTICLES, RUNS);
    printf("================================================================\n\n");

    // 打印粒子配置
    printf("粒子配置:\n");
    printf("  普通粒子: %d 个 (标准PSO更新)\n", NUM_ORDINARY);
    printf("  斥力粒子: %d 个 (斥力机制+弱向心力)\n", NUM_REPULSIVE);
    printf("  哨兵粒子: %d 个 (随机探索)\n", NUM_SCOUT);
    printf("  斥力半径: %.1f | 斥力强度: %.1f\n\n", REPULSION_RADIUS, REPULSION_STRENGTH);

    // 打印表头
    printf("================================================================\n");
    printf("%-12s | %-10s | %-10s | %-10s | %-10s | %-10s | %-8s | %-8s\n",
           "Function", "Algorithm", "Best", "Worst", "Mean", "Std", "Success%", "AvgIter");
    printf("================================================================\n");

    // 对每个测试函数运行实验
    for (int f = 0; f < num_funcs; f++) {
        double std_results[RUNS], hyb_results[RUNS];
        int std_iters[RUNS], hyb_iters[RUNS];

        printf("\n--- %s 函数 (理论最优: %.1f) ---\n", test_funcs[f].name, test_funcs[f].optimal);

        for (int r = 0; r < RUNS; r++) {
            rng_state = (unsigned long)(time(NULL) ^ (r * 2654435761ULL));

            std_results[r] = run_standard_pso(&std_iters[r], test_funcs[f].func);
            hyb_results[r] = run_hybrid_pso(&hyb_iters[r], test_funcs[f].func);
        }

        Statistics std_stat = calc_statistics(std_results, std_iters, RUNS);
        Statistics hyb_stat = calc_statistics(hyb_results, hyb_iters, RUNS);

        printf("%-12s | %-10s | %.6e | %.6e | %.6e | %.6e | %5.1f%%   | %.1f\n",
               test_funcs[f].name, "Standard",
               std_stat.best, std_stat.worst, std_stat.mean, std_stat.std,
               std_stat.success_rate, std_stat.avg_iter);

        printf("%-12s | %-10s | %.6e | %.6e | %.6e | %.6e | %5.1f%%   | %.1f\n",
               "", "Hybrid",
               hyb_stat.best, hyb_stat.worst, hyb_stat.mean, hyb_stat.std,
               hyb_stat.success_rate, hyb_stat.avg_iter);

        printf("----------------------------------------------------------------\n");
    }

    printf("\n\n================================================================\n");
    printf("  统计指标说明:\n");
    printf("  - Best: 最优值 | Worst: 最差值 | Mean: 平均值\n");
    printf("  - Std: 标准差 | Success%%: 达到阈值(%.0e)的成功率\n", SUCCESS_THRESHOLD);
    printf("  - AvgIter: 平均收敛代数\n");
    printf("================================================================\n");

    return 0;
}
