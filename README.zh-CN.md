# 四面体棱元的旋度恢复与边界校正

[English](README.md)

这里复现论文 *Superconvergent curl recovery and adaptive refinement for tetrahedral edge elements in time-harmonic Maxwell problems* 算例二中的非齐次切向边界问题。对两类最低次 Nédélec 四面体棱元，分别在同一份有限元解上比较原始 PPR、仅配对和完整校正的恢复精度。

![存档数据绘制的三种恢复结果](reference/convergence.svg)

## 在 Linux 上运行

需要支持 C++17 的编译器、CMake 3.16 及以上版本、Make 等构建工具，以及 Python 3.8 及以上版本。OpenMP 可选。网格生成和 MINRES 求解器随代码提供，Python 只用标准库。

在仓库根目录运行

```bash
python3 reproduce.py
```

脚本自动编译，在两类棱元上计算 L2–L4，默认使用两个 OpenMP 线程。每组结果会核对三种方法在全部自由边、可配对自由边及单侧自由边上的加权误差。六组均通过时会看到六行 `PASS`。L4 的预期结果为

| 棱元 | 原始 PPR | 仅配对 | 完整校正 |
| --- | ---: | ---: | ---: |
| 第一类 | 1.23191e-3 | 1.00237e-3 | 1.07680e-5 |
| 第二类 | 1.61474e-3 | 1.28150e-3 | 8.47346e-5 |

若只想查看论文 L2–L7 的结果，直接运行

```bash
python3 reproduce.py --reference-only
```

此命令从 [存档误差](reference/errors.csv) 生成表格与矢量图，跳过编译和求解。新计算的结果保存在 `results/run/`，存档数据生成的结果保存在 `results/archive/`。

## 算例与校正方法

在单位立方体上取波数 $k=1$，令

$$
E=(-yz,-xz,2xy)^T/3,\qquad
\nabla\times E=(x,-y,0)^T,\qquad
f=\nabla\times\nabla\times E-E=-E.
$$

物理边界上的切向边矩取自精确电场。第 $\ell$ 层沿每个坐标方向均分为 $n=2^\ell$ 段，每个小立方体按 Kuhn 方式剖分为六个四面体，故 $h=1/n$。对这个二次场，PPR 从 Nédélec 插值可以精确恢复仿射旋度，因而适合考察有限元离散误差对恢复精度的影响。

1. **原始 PPR** 在由 $3\times3\times3$ 个小立方体组成的邻域内用边矩拟合二次电场，在目标边中点计算旋度。
2. **仅配对** 在能构造反射邻域时，取两次拟合在同一中点所得旋度的平均值。单侧边保留原始 PPR 值。
3. **完整校正** 在辅助区域上对数值旋度作二次 $L^2$ 投影，估计旋度的导数矩阵并去除迹。用估计量构造边界矩，复用主问题的约束矩阵求解一次边界补偿场。将补偿场加回有限元解后做配对恢复，再在单侧边上扣除剩余的一阶误差项。

第二类棱元求解时同时使用零阶和一次边矩。在旋度恢复时，离散梯度投影消去一次边矩对应的行，因此两类棱元的恢复程序都可使用零阶边矩。校正所需的导数由有限元解估计。

## 结果怎么看

`convergence.svg` 对应正文图 2，`edge_rms.csv` 中的 L6 对应正文表 2，`convergence.csv` 对应补充表 S3。存档 CSV 保留原始计算的加权误差和边数，脚本据此计算收敛阶和均方根误差。

设 $d_e$ 是自由边中点处的旋度误差向量，$S$ 是待统计的边集。加权误差与每条边的均方根误差（RMS）分别为

$$
R(S)=\left(h^3\sum_{e\in S}|d_e|^2\right)^{1/2},
\qquad
\mathrm{RMS}(S)=\frac{R(S)}{\sqrt{h^3 |S|}}.
$$

物理边界边仅提供边界数据。靠近边界且没有完整反射邻域的自由边计入单侧组。

| 文件 | 用途 |
| --- | --- |
| `convergence.csv` | 查看全部自由边中点的加权误差、相邻层收敛阶及完整校正误差占原始误差的百分比。若缺少前一层，收敛阶留空。 |
| `edge_rms.csv` | 分组查看每条边的均方根误差，以及仅配对误差与完整校正误差之比。 |
| `convergence.svg` | 横轴为每个方向的等分数，纵轴为加权误差，均为对数刻度。 |
| `F1_L4.csv` 等 | 每组实算结果，含边数、加权误差、主求解及辅助求解的迭代次数和相对残差、辅助立方体每边跨越的小立方体数。 |

存档数据中，L6 有 164,450 条单侧自由边。在这组边上，第一类和第二类棱元仅配对的 RMS 误差分别为完整校正的 **529.8 倍**和 **81.8 倍**。这个比较体现了边界补偿与单侧扣除的共同作用。L6 到 L7 的完整校正加权误差收敛阶分别为 **1.9871** 和 **1.9868**。

两次 MINRES 求解都使用 Jacobi 缩放，相对容差为 $10^{-11}$，绝对容差为 $10^{-14}$。主求解后另行检查自由度上的原方程残差和边界矩。对照存档数据时要求边数完全一致，各加权误差的相对差不超过 $10^{-4}$。这个核对阈值与线性系统的求解容差分开设置。

## 指定层级

只算第二类 L4，或完整计算两类 L2–L7，可分别使用

```bash
python3 reproduce.py --families 2 --levels 4 --output results/f2-l4
python3 reproduce.py --levels 2 3 4 5 6 7 --threads 2 --output results/full
```

**完整计算前请核对内存。** L7 有 12,582,912 个四面体。第二类装配时每个四面体最多预留 144 个稀疏矩阵条目，按每个条目 24 字节计算，仅这一项预留空间就约为 40.5 GiB。还需为其他矩阵、网格和向量保留空间。

## 源码与测试

[算例入口](src/quadratic.cpp) 给出方程数据、边界矩、主求解及误差统计。[邻域恢复](include/analysis/patch_recovery.hpp) 实现反射配对和单侧响应，[导数估计](include/analysis/curl_derivative.hpp) 计算投影多项式的导数，[边界校正](include/analysis/postprocessor.hpp) 实现补偿场求解与单侧扣除。

手动编译、运行两类 L2 回归测试并单独计算第一类 L4 的命令如下。

```bash
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release
cmake --build build --parallel 2
(cd build && ctest --output-on-failure)
OMP_NUM_THREADS=2 ./build/quadratic 4 1 > F1_L4.csv
```

可执行文件的两个参数依次是加密层级和棱元类别。结果写入标准输出，进度写入标准错误流。只编译 C++ 程序时，可在配置 CMake 时加上 `-DBUILD_TESTING=OFF`。
