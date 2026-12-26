# fast-molecular-rmsd

[English](README.md) · **简体中文**

[![CI on main](https://github.com/gentle1999/fast-molecular-rmsd/actions/workflows/test.yml/badge.svg?branch=main)](https://github.com/gentle1999/fast-molecular-rmsd/actions/workflows/test.yml?query=branch%3Amain)
[![Type checker: ty](https://img.shields.io/badge/type%20checker-ty-blue)](https://github.com/gentle1999/fast-molecular-rmsd/blob/main/.github/workflows/test.yml)
[![PyPI version](https://img.shields.io/pypi/v/fast-molecular-rmsd)](https://pypi.org/project/fast-molecular-rmsd/)
[![Python 3.10+](https://img.shields.io/badge/Python-3.10%2B-blue)](https://github.com/gentle1999/fast-molecular-rmsd/blob/main/pyproject.toml)
[![License: GPL-3.0-only](https://img.shields.io/badge/License-GPL--3.0--only-blue)](https://github.com/gentle1999/fast-molecular-rmsd/blob/main/LICENSE)

`fast-molecular-rmsd` 批量计算多个候选分子结构相对于同一参考结构的均方根偏差（RMSD）。可以按输入顺序固定原子对应关系，也可以让程序自动匹配同一元素的原子。

本项目最初的目标是用独立的 Python 库复现并加速 [pymatgen][ong] 的分子 RMSD 计算策略。在此基础上，本库还修正了 pymatgen 原有 `HungarianOrderMatcher` 策略中的一个错误。原算法的**匹配结果可能随分子朝向而改变**。

NumPy 和 PyTorch 实现都使用完整的分子坐标系进行匈牙利匹配，单独旋转参考结构或候选结构都能保持 RMSD 不变。

本库支持固定原子顺序的 [Kabsch 拟合][kabsch]、同元素原子排列的穷举搜索、`GeneticOrderMatcher` 采用的前缀搜索，以及[匈牙利匹配][kuhn]。四种方法均可独立运行，无需安装 pymatgen。

## 快速开始

需要 Python 3.10 或更高版本。发布流程为 Linux（x86-64 和 ARM64）、macOS（Intel 和 Apple 芯片）及 Windows（x64）构建包含 C++ 扩展的 wheel 包。

```sh
pip install fast-molecular-rmsd
```

默认情况下，程序按输入顺序配对原子，通过平移和旋转将候选结构与参考结构对齐。下例的坐标单位为埃（Å）。将双原子分子整体平移，RMSD 为 0 Å。将键长增至原来的两倍，RMSD 为 0.5 Å。

```python
import numpy as np
from fast_molecular_rmsd import molecular_rmsd_many

reference = np.array([[0.0, 0.0, 0.0], [1.0, 0.0, 0.0]])
candidates = np.stack([reference + 3, reference * 2])
scores = molecular_rmsd_many(reference, candidates)
np.testing.assert_allclose(scores, [0.0, 0.5], atol=1e-12)
```

## 匈牙利匹配的旋转不变性

[pymatgen 的原始实现][matcher]在匹配同元素原子之前，只对齐两组坐标的一条主轴。对齐后，分子仍可绕这条轴自由旋转。因此，即使分子结构完全相同，输入时的朝向也可能改变匈牙利算法选出的原子配对。后续的 Kabsch 拟合可以旋转分子，但无法更改已经确定的配对。

下面以包含四个原子的结构为例。第一个候选结构与参考结构相同，第二个由参考结构绕 z 轴旋转 180° 得到。在浮点精度范围内，修正后的匈牙利匹配对两者算出的 RMSD 都为零。

```python
import numpy as np
from fast_molecular_rmsd import RMSDPolicy, molecular_rmsd_many

atoms = np.array([6, 1, 1, 8])  # C, H, H, O
reference = np.array([[0, 0, 0], [1, 0, 0], [0, 2, 0], [0, 0, 3]], dtype=float)
candidates = np.stack([reference, reference * [-1, -1, 1]])
policy = RMSDPolicy(same_element_permutation=True, matcher="hungarian")
scores = molecular_rmsd_many(reference, candidates, atoms, policy)
np.testing.assert_allclose(scores, [0.0, 0.0], atol=1e-12)
```

| 匈牙利匹配实现 | 旋转前 RMSD（Å） | 旋转后 RMSD（Å） |
| --- | ---: | ---: |
| pymatgen-core 2026.12.3 | 0.000000 | 1.007185 |
| fast-molecular-rmsd 0.1.0（单轴对齐） | 0.000000 | 1.007185 |
| fast-molecular-rmsd（完整分子坐标系） | 0.000000 | 0.000000 |

在这个例子中，原算法在旋转后错误地交换了两个氢原子的配对。修正后的算法为每个结构建立右手坐标系，尝试四种保持右手性的坐标轴方向组合，取 Kabsch 拟合得到的最小 RMSD。设置 `allow_reflection=True` 还可将镜像结构纳入比较。

对于近似对称的分子，微小形变就可能改变主轴方向，因此算法还会尝试由原子位置确定的坐标系。当两个主惯性矩相等或接近时，算法会额外保留能唯一确定的主轴，将原子投影到垂直于该轴的平面内，再确定另外两条轴的方向。

同元素原子匹配只使用原子序数和坐标，因此可能将成键环境不同的原子配对。[Meli 和 Biggin（2020）][spyrmsd] 比较了这种匹配方式与保留分子连接关系的图同构方法。

### 与 0.1.0 版的兼容性

以下两种情况下，RMSD 可能与 0.1.0 版不同。

- 通过 `matcher="hungarian"` 直接使用匈牙利匹配。
- 在 UniTS 流程中，前缀搜索因剪枝未找到匹配或因超时结束，程序转而使用匈牙利匹配。

固定顺序拟合、穷举搜索和成功找到匹配的前缀搜索均不受影响。

匈牙利匹配在这里仍是一种启发式方法，无法保证找到所有同元素原子排列中的全局最小 RMSD。要复现 0.1.0 版的结果，请在匹配策略中设置 `legacy_orientation=True`，并保留输入坐标原来的朝向。详见[匹配方法的选择与搜索限制](docs/usage.md#choosing-a-matcher)。

[旋转不变性回归测试](tests/test_rotation_invariance.py)分别旋转候选结构和参考结构，验证 RMSD 保持不变，测试也涵盖 RMSD 非零的情况。[UniTS 测试](tests/test_units_k10_fixtures.py)在 30 个真实候选结构上验证了同一性质，绝对误差容限为 1e-9 Å。

## CPU 性能及与 pymatgen 的数值一致性

使用**传统单轴匹配算法**（`legacy_orientation=True`）时，完整 UniTS 流程在 **Intel Core i7-14700K 上加速 60.12 倍**，在**鲲鹏 920 上加速 123.39 倍**。加速比均以同一 CPU 上的 UniTS/pymatgen 参考实现为基准。所有性能对比中，直接调用和 UniTS 回退使用的匈牙利匹配均采用传统算法。

两个平台均使用来自 [UniTS-Lib](https://doi.org/10.6084/m9.figshare.31338676) 的 20 个参考结构（每个含 10 至 231 个原子）及其对应的 200 个候选结构。串行测试均使用原始坐标和单线程 BLAS，不设搜索时限，计时不含读取 XYZ 文件的时间。

### Intel Core i7-14700K · WSL2（x86-64）

测试使用 NumPy 2.5.5 和 pymatgen-core 2026.12.3。

| 计算方法 | 候选结构数 | 本库总耗时（ms） | pymatgen 总耗时（ms） | 加速比 | RMSD 最大绝对差（Å） |
| --- | ---: | ---: | ---: | ---: | ---: |
| 完整 UniTS 流程 | 200 | 5,158 | 310,080 | **60.12×** | 1.78e-15 |
| Kabsch（固定顺序） | 200 | 1.274 | 15.744 | 12.36× | 2.66e-15 |
| 穷举搜索 | 20/200 | 64.583 | 457.642 | 7.09× | 4.44e-16 |
| GeneticOrderMatcher | 200（33 个匹配成功） | 2,985.282 | 165,912.789 | **55.58×** | 6.66e-16 |
| 匈牙利匹配 | 200 | 72.747 | 142.084 | 1.95× | 1.78e-15 |

### 鲲鹏 920 · Linux（aarch64）

测试使用 NumPy 2.4.6 和 pymatgen-core 2026.10.31。

| 计算方法 | 候选结构数 | 本库总耗时（ms） | pymatgen 总耗时（ms） | 加速比 | RMSD 最大绝对差（Å） |
| --- | ---: | ---: | ---: | ---: | ---: |
| 完整 UniTS 流程 | 200 | 17,185 | 2,120,443 | **123.39×** | 1.33e-15 |
| Kabsch（固定顺序） | 200 | 5.677 | 78.374 | 13.81× | 6.22e-15 |
| 穷举搜索 | 20/200 | 202.822 | 2,968.496 | 14.64× | 8.88e-16 |
| GeneticOrderMatcher | 200（33 个匹配成功） | 9,920.748 | 1,083,642.999 | **109.23×** | 3.33e-16 |
| 匈牙利匹配 | 200 | 285.167 | 581.764 | 2.04× | 1.78e-15 |

### 两个平台的测试方法

完整流程对比了本库的原生后端和 UniTS 使用的 pymatgen 参考实现。双方均开启镜像比较和同元素原子匹配，预热后各串行运行一次。对于全部 200 个候选结构，两种实现与存档结果的偏差均在 1e-8 Å 以内。[运行完整流程](docs/development.md#real-units-timeout-cases)

单独测试各匹配方法时均关闭镜像比较。表中 GeneticOrderMatcher 一行对比了本库的前缀搜索与 pymatgen 的 `GeneticOrderMatcher.fit()`。双方均关闭匈牙利匹配回退，预热后各运行一次。在 0.5 Å 的阈值下，两者都为相同的 33 个候选结构找到了匹配。总耗时涵盖全部 200 次搜索，最大绝对差则根据这 33 个结构各自的最低 RMSD 计算。

Kabsch、穷举搜索和匈牙利匹配的耗时均取预热后 7 次运行的中位数。每次运行时，本库对每个参考结构调用一次批处理接口，pymatgen 则使用预先构建的分子和匹配器，对每个候选结构调用一次 `match()`。

穷举搜索只测试了两组数据，每组有 10 个候选结构。参考结构 2106 对应的每个候选结构需要检查 72 种排列，参考结构 1716 对应的每个候选结构需要检查 2,880 种排列。其余 180 个候选结构各有至少 4,877,107,200 种同元素原子排列，穷举的计算成本过高。[运行各匹配方法的对比测试](docs/development.md#pymatgen-benchmark)

### 并行计算 200 个候选结构的 RMSD

这里的加速比以**本库在同一 CPU 上的串行耗时**为基准。每种配置运行 3 次完整 UniTS 流程，取耗时中位数。测试启用传统算法（`legacy_orientation=True`），不设搜索时限，BLAS 使用单线程。串行时按参考结构分批，每批计算 10 个候选结构。并行时将 200 个任务一次性提交到同一队列，计时包括进程池或线程池的启动和关闭。

两个平台上，所有并行配置算出的 200 个 RMSD 均与各自的串行结果完全一致。

#### Intel Core i7-14700K

| 进程数或线程数 | 进程池（s） | 相对串行加速比 | 线程池（s） | 相对串行加速比 |
| ---: | ---: | ---: | ---: | ---: |
| 1（串行，不使用池） | 5.582 | 1.00× | 5.582 | 1.00× |
| 2 | 3.149 | 1.77× | 3.838 | 1.45× |
| 4 | 1.791 | 3.12× | 6.694 | 0.83× |
| 8 | 1.553 | 3.59× | 8.842 | 0.63× |

本次测试中，8 个进程最快，耗时 **1.553 秒，加速 3.59 倍**。使用 2 个线程比串行快，增加到 4 个或 8 个线程后，耗时均超过串行。

#### 鲲鹏 920

| 进程数或线程数 | 进程池（s） | 相对串行加速比 | 线程池（s） | 相对串行加速比 |
| ---: | ---: | ---: | ---: | ---: |
| 1（串行，不使用池） | 17.023 | 1.00× | 17.023 | 1.00× |
| 2 | 9.552 | 1.78× | 9.791 | 1.74× |
| 4 | 5.256 | 3.24× | 6.437 | 2.64× |
| 8 | 4.023 | 4.23× | 7.112 | 2.39× |

在鲲鹏 920 上逐个计算全部 200 个候选结构时，最初选取的 7 组数据占总耗时的 85%。以参考结构 1855 为例，整组耗时 2.517 秒，其中一个候选结构就用了 2.364 秒。

在另一次使用 8 个进程或线程的测试中，将全部 200 个任务一次性提交后，进程池耗时从 6.814 秒降至 4.041 秒，线程池耗时从 8.064 秒降至 6.574 秒。

#### 复现并行测试

在仓库根目录运行以下命令。[调度方式对比测试](docs/development.md#parallel-scheduling)还在两个平台上比较了按参考结构分组提交与一次性提交全部任务的耗时。

```sh
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 uv run python examples/parallel.py --workers 2 4 8 --repeats 3
```

### 昇腾 910B3 数值回归测试

33 项昇腾专项测试在 910B3 上全部通过。测试使用 aarch64 平台的 wheel 包，环境为 CANN 9.0.0、Python 3.11.15、PyTorch 2.9.0+cpu、torch-npu 2.9.0.post6 和 pymatgen-core 2026.8.30。完整测试套件中有 105 项通过，另有 7 项因 CUDA 不可用而跳过。

两项数值比对均覆盖 20 个参考结构对应的全部 200 个真实候选结构，所有结果均满足 **RMSD 绝对误差不超过 2e-5 Å** 的要求（`rtol=0`）。

- 固定顺序的 Kabsch 拟合在 NPU 上以 FP32 精度运行，结果与按版本统一 RMSD 计算方式后的 pymatgen 结果一致。
- 完整 UniTS 流程将坐标从 NPU 复制到 CPU，以 FP64 精度对原始结构和镜像结构分别进行同元素原子匹配并计算 RMSD，最后将结果以 FP32 精度返回 NPU。结果与 UniTS 存档值一致。

[复现昇腾测试](docs/development.md#ascend-hardware-regression)

## 更多文档

- [在 macOS 和 Windows 上编译原生扩展](docs/installation.md#native-builds-on-macos-and-windows)
- [NVIDIA CUDA 安装](docs/installation.md#nvidia-cuda)与[昇腾 NPU 安装](docs/installation.md#ascend-npu)
- [RMSD 计算、原子匹配与并行处理](docs/usage.md)
- [测试、构建、版本管理与许可证](docs/development.md)

## 参考文献

1. S. P. Ong et al. (2013). [Python Materials Genomics (pymatgen): A robust, open-source Python library for materials analysis][ong]. *Computational Materials Science* 68, 314–319.
2. W. Kabsch (1976). [A solution for the best rotation to relate two sets of vectors][kabsch]. *Acta Crystallographica Section A* 32, 922–923.
3. H. W. Kuhn (1955). [The Hungarian method for the assignment problem][kuhn]. *Naval Research Logistics Quarterly* 2, 83–97.
4. R. Meli and P. C. Biggin (2020). [spyrmsd: symmetry-corrected RMSD calculations in Python][spyrmsd]. *Journal of Cheminformatics* 12, 49.

[ong]: https://doi.org/10.1016/j.commatsci.2012.10.028
[kabsch]: https://doi.org/10.1107/S0567739476001873
[kuhn]: https://doi.org/10.1002/nav.3800020109
[spyrmsd]: https://doi.org/10.1186/s13321-020-00455-2
[matcher]: https://github.com/materialsproject/pymatgen-core/blob/v2026.12.3/src/pymatgen/core/molecule_matcher.py#L964-L1090
