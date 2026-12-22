# T01 零信任工业数据安全引擎 — V2.0-Full 封板总结与阶段二交接手册

> **文档定位**：本文件是项目从阶段一（V1.5.1）跃升至**阶段二 P0 封板（V2.0-Full）**的正式总账，也是**下一会话 AI 的唯一冷启动入口**。阅读本文件 + [MVP_REPORT.md](file:///d:/project/zero_trust/MVP_REPORT.md) + [literature_analysis_matrix.md](file:///d:/project/zero_trust/literature_analysis_matrix.md)，即可在 2 分钟内完整接手代码、实验真源、工程红线与后续演进路线。  
> **最新封板时间**：2026-12-21（V2.0-Full Colab T4 全量 2,000 人独立确认完成） | **代码基线**：GitHub `git@github.com:rui3394/zero_trust.git` 分支 `main`（V2.0 核心提交 `f8d4bc4` + 收尾文档/合并表修复）；**阶段二 P1 的提交在分支 `p1-cert-r62`（已推送，**未合并** `main`；标签 `p1-r62-review-v2` = 审核意见修订版，`p1-r62-review-v2.1` = v2 + 裁决 9 的记录与一项只记录、不改行为的统计，v1 = `p1-r62-review-v1`）——三份 notebook 目前 `BRANCH = 'p1-cert-r62'`；**合并时机（审核裁决 11）**：全量就在这个分支上跑（运行的代码状态 = 标签 `p1-r62-review-v2.1`，`bed0a9c`），回归门通过 + 全量实跑验收（审核包第 14 节，期望值已预先算好）后一次性合并，同时把 `BRANCH` 改回 `'main'`**  
> **本地环境**：Windows 10 / i5-11300H (4C8T) / 16 GB RAM / `.venv\Scripts\python.exe`（Python 3.10, pandas 1.5.3, `torch 2.8.0+cpu`, **136/136 单测全过**）｜**本机只跑 pytest + 300 人冒烟，不跑 4,000 人全量（全量是服务器的活，用户已定）**｜**注意：系统盘 C: 仅剩约 15 GB，16 GB 内存吃紧时系统管理的页面文件会涨到 ~19 GB 把 C: 写满——重活严禁并行**  
> **云端环境**：Google Colab Free **NVIDIA T4 GPU (15 GB VRAM)** / 12.7 GB System RAM / Ubuntu Linux（一键脚本 [notebooks/colab_t4_full_r52.ipynb](file:///d:/project/zero_trust/notebooks/colab_t4_full_r52.ipynb)，Google Drive `MyDrive/zero_trust/` 持久化数据、权重与日志）｜**后续全量实验的目标平台：80 GB RAM + A100 服务器（用户已定，内存不再是约束）**

---

## 一、项目定位与核心技术路线

本项目面向浙江省“尖兵”研发课题 **`T01`（基于 AI 的零信任工业数据安全防护引擎）**，同时兼顾 **CCF-A 安全顶刊/顶会（IEEE TIFS / TDSC / ACM CCS / NDSS）** 论文发表目标。

### 核心设计哲学（已固化为代码契约）
1. **零信任核心控制面聚焦**：对照 NIST SP 800-207，本引擎定位为**终端/数据访问动态控权引擎（PDP/PEP）**，核心拦截面为 **身份认证（`logon`）+ 终端外设与 EDR（`device`）+ 核心数据资产访问（`file`）+ 组织权限与密级上下文（`LDAP`/`c1–c3`）**；主动排除属于 Web 内容审计（SWG）范畴的 `http.csv` 与侵犯员工隐私的心理测评表 `psychometric.csv`。
2. **五维解耦 + 主观逻辑融合 + 双层 PEP 控权闭环**：
   - **`M1` 身份信任（`m1_identity.py`）**：LDAP 离职/在册状态、无对应登录会话的幽灵活动；
   - **`M2` 终端与外设信任（`m2_device.py`）**：纯设备/外设/EDR 通道（严格不读 `host_class`，解耦于 `M5`），含 Wazuh 告警与严格因果个人滚动 `24h/7d` U 盘频次基线突增；
   - **`M3` 行为序列信任（`m3_behavior.py`）**：借鉴 `2512.18483v1` 改造的**严格因果显隐双图 + 单向 GRU + `Facade` 风格角色原型对比学习**（零作弊词、零偷看未来、带状 O(L·W) 增量图聚合，在线 CPU 单请求 `< 3 ms`）；
   - **`M4` 权限与密级匹配（`m4_permission.py`）**：角色-资产-操作-外发通道及跨部门 `c1` 机密读写偏离；
   - **`M5` 时空上下文信任（`m5_context.py`）**：按角色班次时间熵 + 训练期自动推断的专属/共享/主管主机拓扑 + 轻量孤立森林；
   - **无监督融合与累积引擎**：低闲置置信度主观逻辑加权 `noisy_or`（`salience_beta=0.5`）→ **U2 对数风险空间告警门控衰减会话风险累积器**（`engine/session_risk.py`，借鉴 `BTCE`）→ **6 条验证集良性率自动准入的两档非补偿硬门控**（`engine/gates.py`）→ **`SA-ZT` 后果感知策略与双层 PEP**（外层 T02 网关 + 内层数据代理，三级核心 `Fail-Close` vs 本机只读防误停产降级 + 外部标签升级毫秒级强踢会话）。
3. **100% 全无监督 & 严格防泄露**：默认 `purge_train_malicious: false`（训练期零攻击标签、验证集仅用良性事件校准分布与门控准入、严禁任何作弊词与未来信息），由 **42 项自动化防泄露与契约单元测试** 持续守卫。

---

## 二、仓库结构与核心文档导航

### 2.1 核心代码目录
| 路径 | 职责说明 |
| --- | --- |
| `src/zt_engine/schema.py` | 12 字段跨平台统一 Schema、角色/密级枚举、`find_leaking_columns` 导入期防泄露断言 |
| `src/zt_engine/etl/` | `cert_adapter.py`、`spedia_adapter.py`、`build_parquet.py`（标准化 Parquet + 词表构建） |
| `src/zt_engine/data/` | `splits.py`（严格时间切分、未见冷启动抽样、严格因果滑窗 `24h/7d USB` & 专属机推断）、`graph_builder.py` |
| `src/zt_engine/models/` | `m1_identity.py` ~ `m5_context.py` + **`m6_joint.py`（V2.0 二阶角色条件化跨维联合隔离，128 棵轴对齐树）**、`features.py`、`base.py`（`FrameScores` / `LazyReasons` / `RowMaskView` 列视图） |
| `src/zt_engine/engine/` | `fusion.py`（`TailRiskFusion`，V2.0 前向窗口生存律 `h=4` + `m6_joint` 佐证显著性门控）、`session_risk.py`（U2 + 高危 `Logoff` 残余继承）、`gates.py`（6 硬门控 + `gate_rank_tier`）、`policy_sazt.py`（含离职夜间 U 盘读不豁免）、`mock_pep.py` |
| `src/zt_engine/online.py` | 无 pandas 热路径单请求在线引擎（`_RingTensor` 零拷贝增量 Layer-1/2 缓存 + M6 标量快路径，本地 `2.99 ms`、与批量 `≤ 5.1e-7` 一致） |
| `src/zt_engine/pipeline.py` | 端到端 `TrustPipeline` 六通道训练/校准/评估/持久化（支持 `--eval-checkpoint` 快速热重评与消融 A/U2/B/C；`recalibrate` 用已保存的检查点按评估期超参重校准，供敏感性扫描） |
| `src/zt_engine/transfer.py` | CERT → SPEDIA 三档跨域迁移（Strict Zero-shot / 无监督前 20% 自适应 / Few-shot 1%, 5%） |
| `src/zt_engine/eval/` | `metrics.py`（低误报指标、工业误阻断、BTCE 泄露前提前量、`process_memory_mb`）、`baselines.py`（5 大同口径顶会/经典基线，r6.2 规模内存治理）、**`statistics.py`（逐事件分数落盘、精确加权用户级配对 bootstrap、DeLong）、`adversarial.py`（训练期投毒 + EG6 掩护/慢速规避，全部经 `prepare_cert` 重算）** |
| `scripts/` | `run_etl.py`、`train_and_eval_mvp.py`、`run_baselines_cert.py`（落盘 `test_scores_<baseline>.parquet`）、`run_mvp_demo.py`、`run_phase2_p0_steps.py`、**`download_cert_r62.py`、`compare_metrics.py`（回归门逐键对比）、`significance_cert.py`、`run_seeds_cert.py`、`run_adversarial_cert.py`、`run_sensitivity_cert.py`** |
| `configs/` | `mvp_local_cpu.yaml`（本地 300 人）、`colab_t4_full.yaml`（Colab 全量 r5.2）、**`mvp_local_r62_cpu.yaml`、`colab_t4_full_r62.yaml`（r6.2 主协议 B）、`colab_t4_full_r62_calendar.yaml`（副协议 A，共用 `data/processed_r62/`）、`sensitivity_grid.yaml`（超参数敏感性网格）**（单测锁定：各配置与封板配置只在路径 / 采样 / 切分 / 输出上不同） |
| `notebooks/` | `colab_t4_full_r52.ipynb`（V2.0 封板一键脚本）、**`colab_t4_regression_gate_r52.ipynb`（回归门：封板检查点重打分 + 逐键对比）、`colab_t4_full_r62.ipynb`（r6.2 全量：训练评测 + 5 基线 + 显著性 + 可选种子 / 副协议 A / 对抗 / 敏感性 / PEP）** |
| `tests/` | `test_anti_leakage.py` + `test_pipeline_smoke.py` + **`test_cert_r62_adapter.py`、`test_memory_equivalence.py`、`test_statistics.py`、`test_seeds_driver.py`、`test_adversarial.py`、`test_sensitivity_driver.py`**（共 **136 项单测全通过**） |

### 2.2 关键文档与归档结果索引
- **正式实验总报告（已推送 GitHub）**：[MVP_REPORT.md](file:///d:/project/zero_trust/MVP_REPORT.md)（完整记录 V1.0 → V1.5 → V1.5.1 与 Table 1 实测）
- **27 篇一手核验顶会文献矩阵**：[literature_analysis_matrix.md](file:///d:/project/zero_trust/literature_analysis_matrix.md)（本地 `paper/` 目录已精读 27 份 PDF）
- **宏观架构与数据蓝图**：[centralized_architecture_and_dataset_design.md](file:///d:/project/zero_trust/centralized_architecture_and_dataset_design.md)
- **汇报绘图与对比表规范（本地 `docs/`，未推 git）**：[docs/presentation_baseline_spec.md](file:///d:/project/zero_trust/docs/presentation_baseline_spec.md)（含精确 JSON、4 张图表蓝图、客观代价分析与提示词）
- **基线 `2512.18483v1` 源码级审计报告（本地 `docs/`）**：[docs/critique_2512_18483v1_industrial_gaps.md](file:///d:/project/zero_trust/docs/critique_2512_18483v1_industrial_gaps.md)
- **云端全量原始结果归档（本地 `outputs/`，未推 git）**：
  - `outputs/colab_t4_full/`（V1.0-Full 全量 2,000 人基线）
  - `outputs/colab_t4_full_v15/`（V1.5-Full 含完整消融 B 与四场景双层 PEP 回放）
  - `outputs/colab_t4_full_v151/`（阶段一封板：V1.5.1 + 5 大顶会基线同口径全量对比 `baseline_comparison.md/.json`）
  - **`outputs/colab_t4_full_v20/`（最新封板 · V2.0-Full：`f8d4bc4`，9/9 核心指标全部断层第 1，含完整消融 A/U2/B/C、PEP 回放与合并基线表 `baseline_comparison_v20.md`）**
  - `outputs/phase2_p0/`（本地 300 人开发集 Step 0–5 递进消融、热标定与 3 种子 `42/2025/3407` 完整归档）
  - **`data/processed_r62/`（阶段二 P1 · r6.2 的 ETL 产物，4 个文件 32 MB；跑 Colab 前需上传到 Drive `MyDrive/zero_trust/data/processed_r62/`）**、`datasets/cert_r6.2/`（原始表 1.73 GB）

---

## 三、阶段一（MVP V1.5.1）核心成果总账

### 3.1 数据集覆盖情况
1. **CMU CERT r5.2 全量 2,000 人**（核心控制点 3 张行为表 `logon + device + file` + `decoy_file` + 18 个月 `LDAP`）：总计 **`3,525,987`** 条有效事件（Train `1,957,605` / Val `353,709` / Test **`985,775`**，其中测试期恶意仅 **`2,547` 条 = `0.258%`**，含 **200 名冷启动未见新员工**与 **47 名测试期涉案内鬼**，覆盖 S1–S4 全场景）。
2. **SPEDIA 真实红蓝对抗日志**（Linux + Wazuh，`72,250` 条）：用于验证 **CERT → SPEDIA 跨平台迁移**与双层 PEP 真实攻击拦截。

### 3.2 T01 V1.5.1 全量 2,000 人端到端验收成绩
| 关键维度 | V1.0-Full (`986K` 测) | V1.5-Full (`e19bf88`) | **V1.5.1-Full (`8a6000d` 封板)** |
| --- | :---: | :---: | :---: |
| **Test ROC-AUC** | 0.9040 | 0.9337 | **0.9338** |
| **Test PR-AUC** *(随机基线 `0.0026`)* | 0.6071 | 0.5894 | **0.6200** *(240× 随机，已见 `0.6740`)* |
| **Recall @ `0.1%` / `0.5%` / `1.0%` / `5.0%` FPR** | `56.9% / 65.7% / 68.9% / 75.7%` | `57.6% / 69.5% / 73.8% / 80.9%` | **`57.60% / 69.45% / 73.81% / 80.88%`** |
| **工作点实际召回 / 实际 FPR** | `67.53% / 0.87%` | `72.63% / 0.91%` | **`72.63% / 0.91%`** *(良性总误拦 `0.86%`)* |
| **已见用户 (1,647 人) AUC / PR / R@1%** | `0.9173 / 0.6586 / 74.64%` | `0.9511 / 0.6337 / 80.45%` | **`0.9512 / 0.6740 / 80.45%`** |
| **冷启动未见用户 (200 人) AUC / R@1% / FPR** | `0.8515 / 42.25% / 1.05%` | `0.8616 / 42.25% / 0.98%` | **`0.8616 / 42.25% / 0.98%`** *(稳压 `<1%`)* |
| **正常 `ITAdmin` 跨机登录误拦 / 员工诱饵误拦** | `0.05% / 0.00%` | `0.05% / 0.10%` | **`0.05%` (10/20,553) / `0.10%` (21/21,776)** |
| **S1 / S2 / S3 / S4 事件召回率** | `21.0% / 0.0% / 60.0% / 96.3%` | `20.4% / 20.7% / 77.5% / 96.2%` | **`20.44% / 20.70% / 77.50% / 96.23%`** |
| **BTCE 泄露前预警（47 名测试内鬼）** | — | `44/47 (93.62%)`, 提前 `639 h` | **`44/47 (93.62%)`，中位提前 `639.0 h`，MTTD `0.0 min`** |
| **诱饵子集纯模型区分力（`24,122` 条）** | AUC `1.0000` / R@0.1% `99.75%` | AUC `0.9999` / PR `0.9972` | **AUC `1.0000` / PR `0.9999` / R@0.5% `100.00%`** |
| **系统性能与一致性** | 在线 CPU `2.95 ms` / `0/192` 偏差 | T4 批 `0.024 ms` / 标签撤销 `0.017 ms` | **42/42 单测全过 / T4 内存 `6.2 GB` / `0/192` 偏差** |

### 3.3 同口径 5 大顶会/经典基线全量对比结果（Table 1，每列最优值客观加粗）
> 所有基线在完全相同的 2,000 人 / 985,775 条测试流、100% 无监督（`purge=False`）、零作弊词、验证集 `1.0%` FPR 校准口径下复现与实测（总耗时 5.7 分钟，峰值内存 `5.4 GB`）：

| 方法 | ROC-AUC | **PR-AUC** | **R@0.1%** | **R@1%** | 已见 AUC / R@1% | 未见冷启动 R@1% / FPR | ITAdmin 误拦 | BTCE 泄露前 | 批 ms/条 |
| --- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `LAN-Unsup` (TIFS'24 无监督) | 0.8212 | 0.0313 | 0.94% | 28.27% | 0.8528 / 30.83% | 17.08% / **0.79%** | 0.28% | 38/47 (80.9%) | 0.0054 |
| `DeepLog` (CCS'17) | 0.8275 | 0.0958 | 12.17% | 49.86% | 0.8666 / 53.95% | 31.91% / 0.81% | **0.05%** | 39/47 (83.0%) | 0.0054 |
| `GIDS-Lite` (CCS'26) | 0.9256 | 0.1349 | 11.94% | 50.18% | 0.9470 / 62.37% | 1.35% / 23.66% *(崩)* | 7.05% | 44/47 *(3.15% FPR)* | 0.0008 |
| `ISFL-AE` (TIFS'26) | 0.9356 | 0.1677 | 2.67% | 71.65% | **0.9539 / 89.87%** | 0.00% / 15.04% *(崩)* | 2.26% | 40/47 (85.1%) | **0.0002** |
| `2512.18483v1-CausalClean` (仅 M3) | 0.8084 | 0.2089 | 20.89% | 63.56% | — | — | — | — | — |
| `IsolationForest` (29 维全特征) | 0.9371 | 0.5926 | 53.71% | 70.24% | 0.9422 / 75.98% | 42.25% / 1.39% | 1.28% | 43/47 *(S2 0.17%)* | 0.0102 |
| T01 V1.5.1（阶段一基线） | 0.9338 | 0.6200 | 57.60% | 73.81% | 0.9512 / 80.45% | 42.25% / 0.98% | 0.05% | 44/47 (93.62%) | 0.0249 |
| **★ T01 V2.0（阶段二 P0 封板）** | **0.9403** | **0.6547** | **57.87%** | **78.60%** | **0.9570** / 85.97% | **43.60%** / 1.09% | **0.02%** | **46/47 (97.87%)** | 0.0668 |

### 3.5 阶段二 P0（V2.0-Full · `f8d4bc4`）独立确认总账与客观观察
1. **架构升级摘要（零破坏五维正交归因）**：`M1–M5` 保持物理通道正交（修补 `M2` 冷启动未见用户惩罚 bug、`M3` 5% 截尾原型 + Z 空间方差对齐经验贝叶斯收缩、`M4` 非资产低闲置置信度 `0.25`、`M5` `max_samples=16,384` + 个人班次 Dirichlet 收缩 + 按角色连续尾部 `(2.0, 0.40)`）+ 新增独立二阶通道 `m6_joint`（按 `ITAdmin` vs `Non-Admin` 分桶的 128 棵轴对齐孤立树，吃 24 维因果表格 + `M3` 8 维冻结正交隐状态、严禁 `device_alert_level` 与 `m3_nll/dev` 标量、`w_6=0.55` + 一阶佐证显著性门控 `p<0.20`）+ `fusion.py` 前向窗口生存律（`h=4` 验证秩，零扭曲离散结点且在线误差 `1.28e-7`）+ `U2` 高危 `Logoff` 残余继承 + `SA-ZT` 离职夜间 U 盘读不豁免。
2. **本地 300 人开发集 3 种子验证（`42 / 2025 / 3407`）**：`PR-AUC 0.6972±0.0282 → 0.7365±0.0126 (+3.93 pp)`、`R@1% 63.71±6.32% → 73.55±2.55% (+9.84 pp)`、`ROC 0.9314 → 0.9408`、`BTCE 91.49% → 95.74%±0.00%`；空闲 1,992 样本单请求 **`2.99 ms`（p95 `3.28 ms`）**，批/在线误差 `≤ 5.08e-7`（`m6_joint=0.0`、`0` 不一致）；**75/75 单测全过**。
3. **Colab T4 全量 2,000 人独立确认（`outputs/colab_t4_full_v20/`）**：
   - **9/9 核心指标全场 #1**：`ROC 0.9403`、`PR-AUC 0.6547`（领先第 2 名 `IF` `+6.21 pp`）、`R@0.1% 57.87%`、`R@0.5% 76.56% (+7.11 pp)`、`R@1% 78.60% (+4.79 pp)`、`@op Recall 77.19% / FPR 0.87%`、`Unseen R@1% 43.60%`、`ITAdmin 跨机登录误拦 0.02%`（4/20,553，全跨机事件误拦 `3.53% → 0.27%` 降 13 倍，全角色诱饵 `1.10% → 0.18%` 降 6 倍，非管理员诱饵 `0.12%`）、`BTCE 46/47 = 97.87%`（S1/S3/S4 均 100%，中位提前 `601.5 h`）。
   - **短板场景彻底翻盘**：S1 `20.44% → 45.30%`（反超 `IF 39.78%`）、S3 `77.50% → 97.50%`（反超 `IF 95.00%`）、S4 **`99.88%`**（1,720/1,722）；消融 B `purge=False`（`PR 0.6547, R@1% 78.60%`）与 `purge=True`（`PR 0.6611, R@1% 78.45%`）基本无损；单请求批/在线误差 `2.64e-7`（`fused 1.28e-7`、`0/192` 不一致），T4 单请求 `5.60 ms`（快于 V1.5.1 的 `6.24 ms`）。
4. **3 条坦诚记录与下一站预警**：
   - `Unseen FPR = 1.09%`（略超 `1.0%` 线 `0.09 pp`，但远优于 `IF 1.39%`、`ISFL-AE 15.04%`、`GIDS-Lite 23.66%`）；
   - `Fusion_SessionAcc` 无闸门 `R@0.1% = 60.19%` 高于 `Full_System 57.87%`（Tier 1 `GATE_EXTREME_USB_RATE_SURGE` 在 Top 0.1% 占掉约 300+ 良性槽位，可记入讨论或后续优化）；
   - Colab 含消融 B 峰值内存达 **`11,029 MB`（11.0 / 12.7 GB）**，下一站接入 **`CERT r6.2`（4,000 人，事件数 ~2×）** 时必须优先做好内存治理（流式/分块打分 + `--skip-ablation-b` + 显式 `gc.collect()`）；
   - 回放 `story_4b`（CERT 固定阈值直迁 SPEDIA）中 `benign_simulation_login` 触发 1/2 保守误拦（但在无标签 1% 预算下 `above_unlabeled_1pct=False` 正常放行）——**坚持红线 #3 不换演示样本、照实披露**，正好印证“固定 CERT 阈值不可直接跨平台迁移，必须启用无标签目标域自适应”的论点。

### 3.4 内部消融、跨域迁移与闭环回放关键结论
- **消融 U2（会话风险累积净增益）**：`Fusion_noGate` (`PR 0.3280 / R@0.1% 30.66%`) → `+U2 SessionAcc` (**`PR 0.4865 (+15.85 pp) / R@0.1% 51.75% (+21.09 pp)`**) → `+两档硬门控` (**`PR 0.6200 / R@0.1% 57.60%`**)。
- **消融 B（抗污染铁证）**：全无监督 `purge=false` 在 `PR-AUC`（`+3.37 pp`）与 `R@0.1%`（`+1.42 pp`）上反超剔除训练恶意标签的 `purge=true` 干净基线。
- **SPEDIA 跨平台迁移（能力验证）**：无标签 Top-1% 预算 `high_risk_cmd` 检出 **`62.85%`** 且 `_simulation` 误报 **`0.003%`**；无监督目标域前 20% 流自适应达 `high_risk_cmd 0.9645`、`system_tamper 0.7086`（去 M2 `0.7179`）、误阻断 **`2.29%`**；`Few-shot 1%`（83 正例）并集 **`0.9011`**。
- **四场景双层 PEP 回放**：Story 1 研发 `c1` 3/3 零阻断；Story 2 ITAdmin 运维 2/2 `ALLOW`、S3 `KCM0466` 7/10 阻断并强踢主管机在途会话；Story 3 员工诱饵 2/2 零阻断、S1 7/14 & S4 9/10 阻断；Story 4a `c2 → c1` 外部标签升级缓存失效 **`0.017 ms`**；Story 4b SPEDIA 5/5 恶意全部 `BLOCK`。

### 3.6 阶段二 P1 · 路线 A 进展（`CERT r6.2` 准入 + 显著性 / 对抗工具链；2026-12-22，全量实跑前）
> **当前状态**：v1（标签 `p1-r62-review-v1`）经审核员逐行核查：结论「改完 P0 再上」——4 项 P0、4 项 P1、4 项 P2 与 8 条裁决**已全部落实并有单测覆盖**（标签 `p1-r62-review-v2`；逐条落实清单见 [P1_R62_EXPERIMENT_DESIGN.md](P1_R62_EXPERIMENT_DESIGN.md) 第 12 / 13 节）。复核时审核员对唯一待定的设计选择（slow 的作用范围）裁决「完全赞同，按 v2 保留」（裁决 9，记录在标签 `p1-r62-review-v2.1`）。v2.1 的 diff 已复核：「纯观测记录与文档补充，未改动任何算子行为」。**裁决 10**：3 / 157 残留相邻对照实披露、算子不改、不加变体；**裁决 11**：先在分支上跑全量，回归门 + 全量实跑验收后合并 `main`。**当前阶段：全量实跑（在服务器或 Colab 上，用分支 `p1-cert-r62` / 标签 `p1-r62-review-v2.1`）。****复核通过前不合并 `main`、不做任何全量运行**；复核通过后在服务器上做全量实跑（E7 回归门 → E1 主 PK → 其余）。
> 本节全部为**本地完成并验证**的工程准备；执行顺序见 6.3。用户已定的口径（约束后续，不得擅改）：r6.2 切分 **B 主 + A 副**（B：train 2010-01…05 / val 2010-06…07 / test 2010-08…2011-05——Val 由六周放宽为两个月以对齐 r5.2，2026-12-22 调整；数据核对 2010-06…07 内 keyed 事件 0 条、Test 仍覆盖全部 161 条；调整发生在任何全量运行之前，起因是 300 人开发子集冒烟的 ITAdmin 误拦 0.90% / 工作点 FPR 1.31%，**论文须披露**；调整后的开发子集冒烟未见改善，见下方第 1 条）；**控制面边界：r5.2 与 r6.2 100% 统一为 `logon + device + file + LDAP`（NIST SP 800-207），不接入 `email.csv`（SEG 范畴）/ `http.csv`（SWG 范畴）**；投毒按「选 3」（主曲线按已见测试内鬼本人训练期事件、ρ∈{1,2,5,10}%、同一 ρ 下所有已见内鬼同时注入只训一次、仅动 train；附录全局污染 {1,3,5}%）；种子按「选 2」（`42 / 2025 / 3407` × 两数据集，复用已封板的 r5.2 seed 42，保留零额外训练的用户级配对 bootstrap 95% CI + DeLong，**逐种子记录哪些内鬼落入 unseen 留出集**）。

1. **r6.2 数据准入（本地完成）**
   - 来源：答案键取公开镜像 `jinmang2/cert_insider_threat`（扁平 `answers/r6.2-<n>.csv`），控制面表取 gated 镜像 `nguynn/cert-insider-threat-datasets`（`logon / device / file / decoy_file / LDAP×18`，33 个文件 1.73 GB）；`scripts/download_cert_r62.py` 断点续传 + 字节数 / 表头校验。`http.csv`(90 GB)、`email.csv`(8 GB) 属 SWG 范畴、`psychometric.csv` 红线 #1 禁用，均未下载。
   - ETL 产物 `data/processed_r62/`（4 个文件 32 MB）：**7,096,996** 条控制面事件（logon 3,530,285 / file 2,014,883 / device 1,551,828）、4,000 人、18 个月。
   - 数据体检：答案键命中 **15 / 70 / 12 / 64 = 161**（S1 `ACM2278` / S2 `CMP2946` / S3 `PLJ1771` / S4 `CDE1846`）；S5 `MBG3183` 只有 4 条 http 上传、0 条控制面事件，按设计不在范围内（**可观测内鬼 = 4 名**）。S3 有 2 条 keyed 事件记在借用账号 `HIS1706` 下：`eval_insider_id` 归因给 `PLJ1771`，借用账号不算内鬼。
   - **事实披露**：r6.2 公开日历窗口很松——S2 的 70 条 keyed 事件全部落在 `insiders.csv` 窗口（02-07…03-04）之外（事件在 03-07…03-30），S3 的 12 条只有 2 条在窗口内。ground truth 只能用 keyed 事件标签；窗口标签只用于把战役期行为从 benign 中剔除（与 r5.2 口径一致；lead-time 按 keyed 时间线计算，不受影响）。
   - 本地 300 人开发子集冒烟（seed 42，最终代码），Split B 调整前后各一次：旧切分 ROC 0.6983 / PR 0.3178 / R@0.1% 32.30% / R@1% 50.31%，工作点 FPR 1.31%，ITAdmin 跨机登录误拦 39/4,311 = 0.90%；新切分 ROC 0.7082 / PR 0.3125 / R@0.1% 31.06% / R@1% 49.07%，工作点 FPR 1.53%，ITAdmin 误拦 52/4,527 = 1.15%。逐场景两次相同：S4 64/64、S3 10/12（`PLJ1771` 冷启动）、S1 5/15（S1+S3+S4 = 79/91 = **86.8%**）、**S2 0/70**；诱饵误拦 0.00%。**两个月 Val 没有带来预期的阈值改善**（差异在噪声内：ITAdmin 被拦事件只有 39 / 52 个；M3 训练不可逐位复现）；工作点 FPR 高于 1% 更像 10 个月测试期的时间漂移，全量时旧 Val 也有约 40 万条事件、1% 分位并不薄。协议 B 按用户决定用新切分，论文披露调整过程与这组对照（见 MVP_REPORT 7.3）。开发子集数字不是论文数字。
   - **论文披露项（S2 `CMP2946` 是控制面内的结构性盲区，对任何方法都一样）**：其 2011-03 的设备事件 240 次（Connect/Disconnect 成对计约 120 对；日常月份 200–230 次、约 100–115 对），70 条 keyed 事件全在其中；同月全人群月度设备事件中位数 60、p75 128、p90 364，CMP2946 在 713 名活跃用户中排第 153——重度用户的正常区间。S5 `MBG3183` 只有 4 条 http 上传、控制面 0 事件，不在评测范围内。
2. **接入缺陷修复 7 项（每项有单测，`tests/test_cert_r62_adapter.py`）**：① 扁平答案布局下旧的目录 glob 静默得到 0 正样本；② `CDE1846` 畸形起始日期 `/21/2011`（回退到其首个 keyed 事件时间）；③ 场景枚举硬编码 1–4（统一走 `schema.CERT_SCENARIOS`）；④ 冒用账号被算成第 5 个内鬼；⑤ `File Copy / File Delete` 未映射（占 55% 文件事件，现归 `File_Write`）；⑥ r6.2 功能单元名未映射（否则全部资产落到 c3）；⑦ **答案键按「场景号 → 内鬼」一对一**（r5.2 的 1–4 号是群体场景，会把全部 keyed 事件归给该场景最后一人；由 r5.2 ETL 回归抓到，改为按 `insiders.csv` 的 `details` 列**逐文件归属**，同一事件被两名内鬼列出的 2 例按事件执行账号判定）。
3. **r5.2 ETL 回归 PASS**：用改后 ETL 重建 r5.2，封板 `cert_r52_canonical.parquet` 的 3,534,675 行**逐列取值一致**、`vocab_and_maps.json` 一致、封板审计值无一变化；差异只有新增的 `eval_insider_id` 列、若干附加审计键、`asset_id` 存储宽度 int16→int32（取值相同；r6.2 资产簇更多）。
4. **引擎改动（全部逐位等价，封板数字不变）**：`m6_joint` 打分按 262,144 行分块、路径长度分块累加；6 个模型的 `reasons` 惰性化（`LazyReasons`）；整条流**原地打分**（`_score(in_place=True)`，不再复制最大的帧）；评测期测试切分用 `RowMaskView` 列视图（按列取值，不拷贝行；子视图掩码按底层位置回写）；M3 不再 `reset_index` 复制帧；M3 风险律（`weighted_risk`、用户原型偏差）按 262,144 行分块、角色 / 用户字典查找改为按去重键一次查表（`RowLookup`）；M5 孤立森林按 262,144 行分块打分（末尾余块并入前块，保证与整帧走同一打分路径）；融合律分块、原始流按需重载、`[mem]` 分阶段探针写入 `memory_timeline`；`evaluate_cert` 测试集只打分一次（seen / unseen 用掩码切片）、guard on/off 只叠加一列决策。（基线）IF / ISFL-AE 的表格矩阵按 50 万行分块原地标准化，序列基线不再 `reset_index` 拷贝整帧，基线的逐场景帧带上 `eval_insider_id`。
   - 已测到的数字（仅供参考）：本地 300 人 r5.2 峰值 3,437 → 2,866 MB；r6.2 全量 4,000 人 / 7.1M 事件在本机 CPU 上的阶段读数——prepare 峰值 5.9 GB（工作集）、M3 + M6 拟合峰值 7.3 GB、全流打分阶段私有提交峰值 12.9 GB（**M5 分块之前**测得；分块之后本机不再复测）。封板 r5.2 全程峰值 11.0 GB，Colab 上限 12.7 GB。
5. **等价性与回归门定义（重要）**：M3 神经训练**不可逐位复现**（同进程、同数据、同种子两次训练的权重最大差 0.033：线程级浮点累加被 SGD 放大），所以不能要求全流程逐位相等。正确的门是**冻结检查点的重打分**：本地用封板代码产出的检查点让当前代码重打分，**1,072 个指标叶子逐位一致（容差 0）**；另做**事件级比对**——封板代码与当前代码对本地 300 人 r5.2 的 115,526 条测试事件逐事件比较 39 个数组（六通道 trust / conf、融合风险、`risk_rank`、session / ungated、门控、全部上下文列与主键），**全部逐位相同**。每条分块律（M3 风险律、M5 / M6 森林、融合律）另有单测锁定「分块 == 整帧」。Colab / 服务器回归门同此定义（GPU 推理可能翻转极少数边界事件：实数差 ≤ 1e-4、计数差 ≤ 2；超出即判回归，不得继续跑 r6.2）。
6. **新工具链**
   - `eval/statistics.py` + `scripts/significance_cert.py`：逐事件测试分数落盘（`test_scores_t01.parquet` 含融合分、阻断决策与各通道 trust，Table A 全部可离线重算；每个基线一个文件）→ **用户级配对 bootstrap 95% CI**（重采样单元 = **内鬼** `scores["insider"]`，冒用账号下的事件留在内鬼的块里；每方法预排序一次、用户重采样化为行权重的**精确**实现：370 万行 × 6 方法 × 1,000 次约 10 分钟）+ **DeLong 检验**（Sun & Xu 2014，向量化 midrank，**只对 ROC-AUC**）→ `significance.{json,md}`。`p_gap` 是**平局双侧**的符号份额（gap = 0 两侧都计：999 个 0 + 1 个负不再得到 p = 0.002，而是 p = 1）；两个 **Holm-Bonferroni** 族（本表全部 `p_gap` 一族、DeLong 一族），表格同时给 raw 与校正 p，★ 只在 `p_adj < 0.05` 出现。`--exclude-scenario 2` 从**同一份落盘分数**给出剔除 S2（CMP2946）的第二个报告块（双行表）。注意：r6.2 只有 4 名可观测内鬼，用户级区间主要反映「重采样抽到哪几个内鬼」。
   - `scripts/run_seeds_cert.py`：`plan / run / collect`；逐种子独立进程、独立落盘、断点续跑；`--reuse 42=<已完成目录>`（连同分数文件与 `baseline_comparison.json` 一起复用）；`--baselines isolation_forest,isfl_ae` 在该种子自己的冷启动留出集上配对重跑基线——**断点续跑时缺基线的种子会补跑**（含 `--reuse` 的种子）；`collect` 逐种子记录 seen / unseen 内鬼，并给出**配对基线表**（逐种子值 + mean ± std）。
   - `eval/adversarial.py` + `scripts/run_adversarial_cert.py`：`poison:ρ`（把每个已见测试内鬼 ρ 比例的**本人训练期事件**改成其 keyed 事件的内容——源表 / 动作 / 主机 / 资产 / 外发通道，时间戳不动；载体在训练期内均匀铺开）、`global:ρ`（全体已见用户）、`evade:slow|cover|slow+cover`（keyed 事件改为一天一件、保留各自钟点；周围插入本人 benign 事件作掩护，掩护行是负样本）；所有操作改在 canonical 帧上并经 `prepare_cert` 重算主机归属、因果上下文、M3 序列、U 盘状态与会话风险；每个条件一个隔离 worker：`clean` 与每个投毒条件 T01 + IF + ISFL-AE 在该条件的流上各拟合一次；**`clean` 先跑并把三套模型落盘到 `<root>/clean/`，`evade:*` 只重打分、不重训**（`evade:slow` 每个 keyed 事件留在原日历月内——LDAP 属性是逐月名册事实，跨月会让已离职账号点亮 `GATE_DEPARTED_ACCOUNT_ACTIVE`；`evade:cover` 的掩护行不离开 keyed 事件所在月与测试期）；缺 `clean` 的模型时 `evade:*` 明确拒绝而不是重训；`collect` 出对比表、逐条件模型来源与逐内鬼投毒统计。 **审核裁决 9（已确认）**：`evade:slow` 对**全员**生效——每个 keyed 事件留在原自然月，不只约束离职账号（LDAP 月度快照同时决定 role / functional_unit / supervisor / ldap_active，在职账号跨月同样会属性错配）。真实 r6.2 流上算子记录的月内步长：S1 22.35 h、S2 8.43 h、S3 24.00 h、S4 三个月 24.00 / 13.63 / 17.62 h，都远超 U2 的重置窗口 `reset_gap_sec = 4 h`（半衰期 15 min）。**披露**：步长不等于相邻间隔——事件保留各自钟点，钟点回绕让 157 个相邻 keyed 对里仍有 3 对（S1 一对、S2 两对）落在 4 h 窗口内（规避前是 141 对）；`evade_slow` 的记录逐内鬼与合计给出「重置窗口内的相邻对：前 / 后」，`collect` 出一节 `Slow evasion: in-month steps and session linkage`。**裁决 10**：这 3 对照实披露、算子不改、不加新变体（141 → 3 已打散 97.9% 的会话内相邻对，其中 2 对在控制面盲区 S2；强行挪钟点会篡改 `hour_of_day` / `is_off_hours`，引入新的时序伪影）。
   - `scripts/compare_metrics.py`：`--tolerance`、`--count-tolerance`、`--allow-new-keys`、`--ignore <section>`。
   - `scripts/run_sensitivity_cert.py` + `configs/sensitivity_grid.yaml`：超参数敏感性（单因子；基准运行即每个超参的默认行）。**评估期超参**（`fusion.*`、`session_risk.*`、`hard_gates`、`calibration`、`policy`、`m6_joint` 的 `weight` / `corroboration_p`）经 `TrustPipeline.recalibrate` 从**已保存的检查点**在验证集上重校准——整条流只打分一次、**不重训**（`eval_time`）；**训练期超参**（M3 收缩 `kappa`、M5 `tail_start` / `tail_slope`、M6 树数）每点一次独立训练（`fit_time`，断点续跑）。默认配置重校准与原拟合结果逐位相同（单测锁定）；训练期超参放进评估期点会被拒绝。`collect` 出每个超参一张表 + `sensitivity.png`。
7. **凭据卫生**：HF token 只以环境变量内联传给单条下载命令、未写入任何文件、日志只打印长度；因其在聊天中出现，**下载完成后建议在 HF 设置里轮换 / 吊销**。
8. **平台分工（用户已定，2026-12-22）**：内存**不再作为优化目标**，后续全量实验在 **80 GB RAM + A100 服务器**上跑；**本机只跑 pytest + 300 人冒烟，不跑 4,000 人全量**。Colab Free（12.7 GB）仍可用，但 r6.2 全量在上面没有把握：真要用，先跑回归门 notebook 并看 `[mem]` 探针，打分阶段超限就改到服务器。

---

## 四、给下一个 AI 的 9 条硬约束与踩坑经验（务必遵守！）

1. **防泄露铁律不可破**：绝不在模型特征中引入任何 `eval_*`、`decoy` 字符串特判、作弊关键词（`wikileaks/dropbox/job/keylogging`）或心理表 `psychometric.csv`；每次改代码必须跑通 `.venv\Scripts\python.exe -m pytest tests -q`（**136/136 项**，单独跑，不要与任何重活并行）。
2. **评测主指标绝不能退回只看 ROC-AUC**：在 `0.258%` 极端稀疏下，必须以 **`PR-AUC`、`R@0.1%`、`R@1%`、冷启动 `Unseen FPR`、`ITAdmin` 运维误拦、`BTCE Pre-Exfil`** 为核心优化目标（`ISFL-AE` 已实证 `ROC-AUC 0.9356` 但 `PR 0.1677 / R@0.1% 2.67%` 的高 AUC 幻觉）。
3. **坚持“客观平衡 + 不打稻草人”**：所有新基线必须获得对等特征与统一 `val 1%` 阈值校准，并坦诚保留对手领先项（如 `ISFL-AE Seen R@1% = 89.87%`、`IF ROC-AUC = 0.9371`）与我方 4 项真实代价（治理先验元数据、算力开销、老员工个性让渡、跨域 20% 无标签重校准）。
4. **已验证的失败/调参禁区（避免重复踩坑）**：
   - `U2` 不可用线性 `min(1.0, r + carry*prev)`（会把良性 Top-1% 压爆在 `1.0` 粘连），必须保持**对数风险空间 + 告警门控 (`mild_fpr=0.003`)**；
   - `noisy_or` 的 `salience_beta` 不可调至 `≥ 3.0`（会放大 `M1/M4` 离散台阶使 `ITAdmin` 误拦反弹至 3%+）；
   - `ISFL-AE` 等需要冻结编码器再训练解码器的代码必须用 `torch.no_grad()`（用 `torch.inference_mode()` 会在反向传播报 `Inference tensors cannot be saved for backward`）；
   - 给 `per_scenario_recall` 构造 `decision` 列必须使用 `DecisionAction` 枚举对象（不能先赋字符串再 `np.where` 覆写）。
5. **Colab 12.7 GB RAM 卫生（仅 Colab；服务器上不再是约束）**：保存 `TrustPipeline` 前必须置空 `_ctx_scored`、`_ctx_frame` 和 `m3._fitted_frame/_fitted_cache`；在大步之间显式 `del` + `gc.collect()` + `torch.cuda.empty_cache()`。
6. **跨平台兼容性**：本地为 Windows PowerShell 5.1（命令分隔用 `;` 而非 `&&`，Python 环境在 `.venv\Scripts\python.exe`），云端为 Ubuntu Linux（严禁顶层 `import ctypes.wintypes`）。
7. **本地修改 → 300 人冒烟通过 → 推 GitHub → 回归门 → 全量实跑**：永远先用 `configs/mvp_local_cpu.yaml` / `mvp_local_r62_cpu.yaml` + `pytest` 本地验通，再上服务器（或 Colab）；动了引擎 / 评测代码后先跑回归门 notebook（冻结检查点重打分必须逐键复现封板数字），避免浪费额度。**本机重活只能串行**（见文首 C: 盘告警），而且**本机不跑 4,000 人全量（用户已定）：本机只做 pytest + 300 人冒烟，全量在 80 GB + A100 服务器上跑**。
8. **L0–L2 工业时序评测避坑铁律（严禁 PA 刷分）**：在 `HAI 23.05` / `SWaT` / `ICS-Flow` 上训练与评估 L0–L2 模型时，**严禁沿用老论文水数据的 Point-Adjustment (PA) 虚高评估**，必须沿用与 L3–L5 主系统一脉相承的**严格时间因果切分 + 极低误报率（`< 1%` FPR、`PR-AUC`、`R@0.1%/1%`）+ 无水分区间级指标 `eTaPR`**。
9. **发表主战场与数据集优先级铁律（新增 · 绝不为 SPEDIA 牺牲 CERT 上限）**：L3–L5 面向 IEEE TIFS / TDSC 顶刊发表的**核心主战场为 `CERT r5.2`（2,000 人、`0.258%`）+ `CERT r6.2`（4,000 人仅 5 内鬼、`0.125%` 极端稀疏）双版本做到同口径全面断层领先**；**`SPEDIA` 明确降级定位为跨平台真实红蓝对抗“加分项 / 补充实验”**。后续所有 L3–L5 算法升级（`M5-DIF`、贝叶斯收缩等）**严禁为了迎合 SPEDIA 零样本表现而束缚或阉割 CERT r5.2 / r6.2 的特征表达与模型上限**，对 SPEDIA 仅守工程底线：**代码兼容零报错、单测全通过、无灾难性退化即可**（真实工业非合成数据主证由阶段二 L0–L2 的 `HAI 23.05` 承担）。**控制面边界同样铁律：r5.2 与 r6.2 100% 统一为 `logon + device + file + LDAP`（NIST SP 800-207），不接入 `email.csv`（SEG 范畴）与 `http.csv`（SWG 范畴），也不为任何数据集单独加通道。**

---

## 五、当前已识别的短板与真实代价（阶段二攻关靶点）

1. **跨维度联合切分短板（最大算法红利点）**：当前 `M1..M5` 各自独立输出 1 维标量后再经条件独立 `noisy_or` 融合，丢失了跨维度高阶组合交互——导致纯 29 维 `IsolationForest` 在 S1（`39.8%` vs 我方 `20.4%`）与 S3（`95.0%` vs 我方 `77.5%`）单事件召回上高于我们。
2. **已见老员工极限个性化短板**：共享角色原型使 `Seen R@1%` 为 `80.45%`，低于 `ISFL-AE` 按人专属解码器的 `89.87%`（我们用这部分让渡换取了冷启动 `FPR 0.98% vs 15.04%`，但两者完全可以通过平滑收缩兼得）。
3. **普渡全栈 L0–L2 现场控制域拼图缺口（已决定弃用 `TON_IoT`，改用 `HAI 23.05`）**：当前 `CERT r5.2` + `SPEDIA` 已完整覆盖 **普渡模型 L3–L5（制造运营与企业研发域）**，但尚缺 **L0–L2（现场感知与 PLC 物理控制域）** 的轻量物理一致性校验引擎（`TON_IoT` 偏通用消费/边缘 IoT，已明确替换为真实硬件在环工控测试床 **`HAI 23.05` / `22.04`**，若需强化 Modbus 工业总线协议双源则扩展 **`ICS-Flow`** 或 **`SWaT + HAI 23.05`**）；另可补 `CERT r6.2`（4,000 人仅 5 内鬼极端稀疏）直接正面对标 `ISFL-AE` 与 `BTCE`。
4. **统计显著性与对抗韧性实验缺口**：目前全部为 `seed=42` 单次实验，尚缺 **3–5 组随机种子 `mean ± std`**、超参数敏感性曲线、训练期 `1%–5%` 恶意投毒注入曲线与借鉴 `GIDS-Eval (EG6)` 的掩护边规避攻击评测。**（2026-12-22：工具链已就绪并单测——`run_seeds_cert.py`、`significance_cert.py`、`run_adversarial_cert.py`、`run_sensitivity_cert.py`（超参数敏感性：评估期超参从检查点重校准、不重训；训练期超参各训一次），见 3.6 / 6.3；只差全量实跑，在 80 GB + A100 服务器上做。）**

---

## 六、阶段二（普渡 L0–L5 全栈融合 + V2.0 算法跃升）分优先级路线图

### 6.1 核心架构演进：普渡全栈分工与 `IT → DMZ → OT` 不断产联动（弃用 `TON_IoT`，主选 `HAI 23.05`）
- **L3–L5 制造运营与企业研发域（阶段一已封板 · `CERT r5.2` + `SPEDIA`）**：沿用现有 T01 五维无监督引擎 + 硬门控 + 双层 PEP，防“人、账号、密级文档外泄与横向运维渗透”。
- **L0–L2 现场感知与控制域（阶段二核心新增）**：
  - **最优性价比方案（最推荐）**：用 **`HAI 23.05`（或 `22.04`）** 真实硬件在环多工段（锅炉/汽轮机/水处理）物理 I/O 数据，单独训练一个**轻量无监督物理预测/物理一致性校验模型**，专抓针对 PLC 设定值、传感器欺骗的注入攻击；
  - **工业总线协议 + 物理状态双源可选方案**：若需直接证明 Modbus 等工业总线协议与物理状态双源特征，可将 L0–L2 切换/扩展为 **`ICS-Flow`**，或 **`SWaT`（物理 CSV + 网络流量）+ `HAI 23.05` 双测试床**。
- **跨层不断产联动逻辑（核心亮点）**：
  - 当仅 L0–L2 检测到物理偏差时，**绝不像传统防火墙一样“一刀切踢断 PLC 控制链路导致停产”**，而是结合 `SA-ZT` 不断产代价约束，分级触发 **「安全旁路切换 / 区域只读 / 人工二次核验」**；
  - 若同时关联到 L3–L5 侧某工程师/运维账号正在越权跨机下发指令（L3–L5 风险飙高），再**跨层联动冻结该 L3 运维会话，彻底切断 `IT → DMZ → OT` 整条杀伤链**。

### 6.2 阶段二任务优先级总表

| 优先级 | 方向 | 具体改动与预期收益 |
| :---: | --- | --- |
| **P0（全栈核心）** | **普渡 L0–L2 轻量物理一致性引擎（`HAI 23.05`）+ IT/OT 联动闭环** | 接入 `HAI 23.05`（严格时间因果切分、**严禁 PA**、以 `< 1% FPR / PR-AUC / eTaPR` 评测），训轻量无监督多工段物理一致性模型，并与现有 L3–L5 引擎实现 `SA-ZT` 不断产分级联动与 `IT→DMZ→OT` 跨层强踢 Demo（可选再配 `ICS-Flow` 或 `SWaT` 补强 Modbus 协议双源）。 |
| **P0（算法跃升 · ✅ 已封板 V2.0）** | **L3–L5 算法跃升 A + B：`m6_joint` 角色条件化跨维联合隔离 + Z 空间经验贝叶斯收缩** | **已全量 2,000 人封板（`f8d4bc4`）**：`PR-AUC 0.6200 → 0.6547 (#1)`、`R@1% 73.81% → 78.60% (#1)`、`ROC 0.9403 (#1)`、`S1 20.4% → 45.3%`、`S3 77.5% → 97.5%`、`S4 99.88%`、`ITAdmin 误拦 0.02% (#1)`、`BTCE 97.87% (46/47 #1)`；`cert_adapter.py` 与 `build_parquet.py` (`asset_id int32`) 已完成 r6.2 代码预留。 |
| **P1（当前主线 · 路线 A）** | **`CERT r6.2`（4,000 人极端稀疏）+ 多种子显著性 & 投毒/对抗压测** | ① 全量跑通 `CERT r6.2`（5 内鬼，极端稀疏）V2.0 + 5 大顶会基线同口径 PK（**80 GB + A100 服务器**；内存不再是约束）；② 补齐 `r5.2` 全量 3–5 种子 `mean ± std`、超参数敏感性、训练期 `1%–5%` 投毒注入曲线与 `GIDS-Eval (EG6)` 掩护边规避压测。**进展（2026-12-22）：本地准入、引擎改动（逐位等价，回归门 1,072 叶子 + 事件级比对通过）、显著性 / 种子 / 对抗 / 敏感性工具链与两份 Colab notebook 均已完成并单测（见 3.6）；全量实跑改在服务器上做，Colab 12.7 GB 亦可试（见 6.3）。** |
| **P2（按需扩展）** | **顶会主干重构 & V2.0 智能体/联邦治理** | ① 可选将 `M3` 升级为 `CAT (NDSS'26)` 异构动态图 + `Facade (USENIX Sec'26)` 难负样本对比；② V2.0 扩展：`SAGA (NDSS'26)` AI Agent 委托级联撤销 + 课题 3.4 `FIDES` 脱敏旁路 LLM 审计 + `ENTENTE (NDSS'26)` 跨厂区联邦。（原「可选接入 `email.csv` 外部附件统计消融」已按用户决定删除：控制面边界不扩到 SEG / SWG。） |

### 6.3 阶段二 P1 的执行顺序（省额度，按序；Colab Free 12.7 GB 或 80 GB + A100 服务器通用）
> **合并时机（审核裁决 11）**：全量就在分支 `p1-cert-r62` 上跑，`main` 保持封板基线；运行的代码状态 = 标签 `p1-r62-review-v2.1`（`bed0a9c`），此后分支上只有文档改动。两份 notebook 已默认 `BRANCH = 'p1-cert-r62'`；服务器上 `git checkout p1-cert-r62` 后，下面的命令行直接可用。回归门通过 + 全量实跑验收（审核包第 14 节）后，再一次性合并 `main` 并把 `BRANCH` 改回 `'main'`：
> ```bash
> # 服务器（80 GB RAM + A100；config 里 device: auto，自动用 GPU）
> python scripts/train_and_eval_mvp.py --config configs/colab_t4_full_r62.yaml            # 主协议 B：训练评测（不含消融 B：训练期 0 条 keyed 事件，purge 对照是空操作，配置已默认关）
> python scripts/run_baselines_cert.py --config configs/colab_t4_full_r62.yaml --resume    # 5 大基线，同一切分 / 同一阈值口径，逐个落盘、断点可续
> python scripts/significance_cert.py --run outputs/colab_t4_full_r62_v20 --resamples 1000 --exclude-scenario 2  # 配对 bootstrap + DeLong（仅 ROC）+ Holm 两族；第二个块 = 剔除 S2 的双行表
> # 输入：本地 data/processed_r62/ 的 4 个文件（32 MB）拷到服务器同路径；或 python scripts/run_etl.py --config configs/colab_t4_full_r62.yaml 重建
> ```
1. **回归门**（约 15~35 分钟）：[notebooks/colab_t4_regression_gate_r52.ipynb](file:///d:/project/zero_trust/notebooks/colab_t4_regression_gate_r52.ipynb) —— 封板检查点 `--eval-checkpoint` 重打分 r5.2 + 逐键对比（容差 1e-4 / 计数 2），产物写独立临时目录；可选顺手重跑 5 大基线，把 r5.2 的逐事件测试分数落盘（配对 bootstrap / DeLong 与多种子都需要）。**门不过就先排查，不要跑 r6.2。**
2. **r6.2 主协议 B**（训练评测约 30~60 分钟 + 5 大基线约 40~60 分钟 + 显著性约 10 分钟）：[notebooks/colab_t4_full_r62.ipynb](file:///d:/project/zero_trust/notebooks/colab_t4_full_r62.ipynb) —— 运行前把本地 `data/processed_r62/` 的 4 个文件上传到 Drive `MyDrive/zero_trust/data/processed_r62/`；notebook 带 12 GB 内存护栏与逐阶段 `[mem]` 探针。
3. **可选（各自单独一次会话）**：额外种子 `EXTRA_SEEDS='2025,3407'`（每个约 25~35 分钟 + IF / ISFL-AE 配对重跑）；副协议 A `RUN_CALENDAR_A=True`；对抗评测 `ADVERSARIAL_SETS`（每条件约 15~25 分钟，`--resume` 可续）；r5.2 的对抗评测建议先跑（99 名内鬼，曲线更稳、每次拟合更便宜），再用 r6.2 复核。
4. r5.2 多种子：`run_seeds_cert.py plan/run --config configs/colab_t4_full.yaml --root outputs/seeds_r52_v20 --seeds 2025,3407 --skip-ablation-b --reuse 42=outputs/regress_r52_v20 --baselines isolation_forest,isfl_ae`，再 `collect`。
5. （可选）超参数敏感性：r6.2 notebook 里 `SENSITIVITY_ONLY = 'eval'`（评估期超参从检查点重校准、不重训，约 10~15 分钟）/ `'fit'`（训练期超参，每点一次完整训练，约 8 点）/ `'all'`；或命令行 `run_sensitivity_cert.py plan --config configs/colab_t4_full_r62.yaml --root outputs/sens_r62_v20` → `run --root outputs/sens_r62_v20 --skip-ablation-b` → `collect --root outputs/sens_r62_v20`（网格见 `configs/sensitivity_grid.yaml`，已完成的点自动跳过）。
6. **全量实跑验收 → 合并**：按 [P1_R62_EXPERIMENT_DESIGN.md](P1_R62_EXPERIMENT_DESIGN.md) 第 14 节逐项核对（期望值已预先算好：train 1,959,220 / val 789,248 / test 4,065,121、正例 161、留出 400 人、seed 42 下四名内鬼全部已见；基线 5 个、显著性的两个 Holm 族与剔除 S2 的 91 条块）。清单只验有效性与完整性，不以成绩好坏为通过条件；通过后合并 `main`（`--no-ff`）、notebook `BRANCH` 改回 `'main'`、结果回写 MVP_REPORT 第 7 节。

---

## 七、下一会话一键冷启动开场白（复制即用）

### 模板 A：开启阶段二 · 普渡 L0–L2（`HAI 23.05`）+ IT/OT 全栈联动
```text
请你先阅读项目根目录下的 HANDOVER_PHASE1_MVP.md、MVP_REPORT.md 和 literature_analysis_matrix.md，快速掌握我们 T01 零信任工业数据安全引擎阶段一（L3–L5 域 V1.5.1-Full + 5 大顶会基线同口径封板）的全部代码结构、实测成绩与工程红线。
请严格遵守 HANDOVER_PHASE1_MVP.md 第四节的全部 9 条约束（特别是第 8 条：L0–L2 严禁使用 Point-Adjustment (PA) 刷分，必须坚持严格时间因果切分 + < 1% FPR / PR-AUC / eTaPR 评测；第 9 条：L3–L5 主战场为 CERT r5.2 + r6.2，SPEDIA 仅作加分项不反制主模型上限）。
我们现在正式进入阶段二，目标是用 HAI 23.05（后续按需可扩展 ICS-Flow / SWaT 补强工业总线协议双源）单独训练一个轻量无监督 L0–L2 多工段物理一致性模型，并与现有 L3–L5 引擎按 SA-ZT 不断产原则拼成完整普渡 L0–L5 全栈联动系统（IT→DMZ→OT 杀伤链阻断）。请先给出数据接入、轻量模型选型、无 PA 评测口径与跨层联动设计方案，确认后再动手。
```

### 模板 B：开启阶段二 · L3–L5 算法 V2.0 跃升 / `CERT r6.2` / 论文与验收撰写
```text
请你先阅读 HANDOVER_PHASE1_MVP.md、MVP_REPORT.md、literature_analysis_matrix.md 以及 docs/presentation_baseline_spec.md，掌握阶段一 V1.5.1 的全部一手核验实验数据、5 大同口径顶会基线对比结果、27 篇文献定位与工程红线。
我们现在进入阶段二，本次首选任务是：【填写：例如“P0 算法跃升：角色条件化深度联合隔离 M5-DIF 并先本地 300 人验证” / “接入 CERT r6.2 4,000 人数据集” / “撰写 IEEE TIFS 论文初稿或省尖兵项目阶段验收报告”】，请先给出简洁方案再动手。
```

### 模板 C：审核阶段二 P1 · 路线 A 的实验设计（`CERT r6.2` 全量实跑之前的最后一道关）
```text
请你先阅读 P1_R62_EXPERIMENT_DESIGN.md（实验设计审核包 v2）、HANDOVER_PHASE1_MVP.md（特别是 3.6 节、6.3 节与第四节 9 条硬约束）和 MVP_REPORT.md 第 7 节，并以分支 p1-cert-r62（标签 p1-r62-review-v2）的代码为准；对照标签 p1-r62-review-v1 可以看到全部改动。
你的任务是复核审核员：上一轮意见（4 项 P0、4 项 P1、4 项 P2）与 8 条裁决的落实情况逐条核对——审核包第 12 节是裁决的落实方式，第 13 节是逐项改动与验证方式，每一条都要在代码与单测里确认，而不是只看文档。对审核包第 8 节的验收清单逐项给出「通过 / 不通过 + 理由」，并指出任何数据泄露、基线不对等、统计口径混淆、披露不完整之处，以及修订本身是否引入了新问题。只审不改：给出按优先级排序的修改清单；复核通过前不合并 main、不做任何全量运行。
```

### 模板 D：继续阶段二 P1 · 路线 A（`CERT r6.2` 全量实跑后的收数、多种子 / 显著性 / 对抗 / 敏感性表与论文表格）
```text
请你先阅读 HANDOVER_PHASE1_MVP.md（特别是 3.6 节与 6.3 节）、MVP_REPORT.md 第 7 节和 literature_analysis_matrix.md，掌握阶段二 P1 已完成的 r6.2 数据准入、引擎改动与回归门、工具链（run_seeds_cert.py / significance_cert.py / run_adversarial_cert.py / run_sensitivity_cert.py），以及平台分工：本机只跑 pytest + 300 人冒烟，全量在 80 GB + A100 服务器上跑。
请严格遵守 HANDOVER 第四节的全部 9 条约束，并沿用已定的口径：r6.2 切分 B 主 + A 副；种子 42 / 2025 / 3407（复用已封板的 r5.2 seed 42，逐种子记录哪些内鬼落入 unseen 留出集）；投毒主曲线按已见测试内鬼本人训练期事件 ρ∈{1,2,5,10}%、附录全局污染 {1,3,5}%、EG6 掩护 / 慢速规避，对比 IsolationForest / ISFL-AE。
合并 main 的前提（审核裁决 11）：回归门通过 + 全量实跑验收。验收按 P1_R62_EXPERIMENT_DESIGN.md 第 14 节逐项核对（期望值已预先算好，只验有效性与完整性，不以成绩好坏为通过条件）；全部通过后再合并 main（--no-ff）、把三份 notebook 的 BRANCH 改回 'main'，并把结果照实回写 MVP_REPORT 第 7 节。在此之前 main 保持 39f35f1 不动。
本次任务：【填写：例如“我把 Drive 上的 outputs/colab_t4_full_r62_v20/ 下载到了本地，请核对回归门结果并整理 r6.2 的 Table 1 / 显著性表” / “继续补跑额外种子与对抗评测并汇总 mean ± std”】，请先给出简洁方案再动手。本机重活只能串行。
```
