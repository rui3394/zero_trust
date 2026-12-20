# T01 零信任工业数据安全引擎 — 阶段一（MVP V1.5.1）项目总结与阶段二交接手册

> **文档定位**：本文件是阶段一（MVP 第一版）的正式收官总结，也是**下一会话 AI 的唯一冷启动入口**。阅读本文件 + [MVP_REPORT.md](file:///d:/project/zero_trust/MVP_REPORT.md) + [literature_analysis_matrix.md](file:///d:/project/zero_trust/literature_analysis_matrix.md)，即可在 2 分钟内完整接手代码、实验真源、工程红线与阶段二演进路线。  
> **封板时间**：2026-12-07 | **代码基线**：GitHub `git@github.com:rui3394/zero_trust.git` 分支 `main`（最新代码提交 `71d1f99` 之上追加本手册）  
> **本地环境**：Windows 11 / i5-11300H (4C8T) / 16 GB RAM / `.venv\Scripts\python.exe`（Python 3.10, `torch 2.8.0+cpu`, `pytest 9.2`）  
> **云端环境**：Google Colab Free **NVIDIA T4 GPU (15 GB VRAM)** / 12.7 GB System RAM / Ubuntu Linux（一键脚本 [notebooks/colab_t4_full_r52.ipynb](file:///d:/project/zero_trust/notebooks/colab_t4_full_r52.ipynb)，Google Drive `MyDrive/zero_trust/` 持久化数据、权重与日志）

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
| `src/zt_engine/models/` | `m1_identity.py` ~ `m5_context.py`、`features.py`、`base.py`（五维独立打分模型） |
| `src/zt_engine/engine/` | `fusion.py`（`TailRiskFusion`）、`session_risk.py`（U2）、`gates.py`（6 硬门控 + `gate_rank_tier`）、`policy_sazt.py`、`mock_pep.py` |
| `src/zt_engine/online.py` | 无 pandas 热路径单请求在线引擎（`_RingTensor` 零拷贝增量 Layer-1/2 缓存，与批量 `< 1e-6` 一致） |
| `src/zt_engine/pipeline.py` | 端到端 `TrustPipeline` 训练/校准/评估/持久化（支持 `--eval-checkpoint` 快速热重评与消融 A/U2/B/C） |
| `src/zt_engine/transfer.py` | CERT → SPEDIA 三档跨域迁移（Strict Zero-shot / 无监督前 20% 自适应 / Few-shot 1%, 5%） |
| `src/zt_engine/eval/` | `metrics.py`（低误报指标、工业误阻断、BTCE 泄露前提前量）、`baselines.py`（5 大同口径顶会/经典基线） |
| `scripts/` | `run_etl.py`、`train_and_eval_mvp.py`、`run_baselines_cert.py`、`run_mvp_demo.py` |
| `configs/` | `mvp_local_cpu.yaml`（本地 300 人快速迭代）、`colab_t4_full.yaml`（Colab T4 全量 2,000 人） |
| `notebooks/colab_t4_full_r52.ipynb` | Colab T4 一键脚本（支持 `baselines_plus_hot_eval` / `baselines_only` / `full_retrain_only`、Drive 直链与自动断连） |
| `tests/` | `test_anti_leakage.py` + `test_pipeline_smoke.py`（共 **42 项单测全通过**） |

### 2.2 关键文档与归档结果索引
- **正式实验总报告（已推送 GitHub）**：[MVP_REPORT.md](file:///d:/project/zero_trust/MVP_REPORT.md)（完整记录 V1.0 → V1.5 → V1.5.1 与 Table 1 实测）
- **27 篇一手核验顶会文献矩阵**：[literature_analysis_matrix.md](file:///d:/project/zero_trust/literature_analysis_matrix.md)（本地 `paper/` 目录已精读 27 份 PDF）
- **宏观架构与数据蓝图**：[centralized_architecture_and_dataset_design.md](file:///d:/project/zero_trust/centralized_architecture_and_dataset_design.md)
- **汇报绘图与对比表规范（本地 `docs/`，未推 git）**：[docs/presentation_baseline_spec.md](file:///d:/project/zero_trust/docs/presentation_baseline_spec.md)（含精确 JSON、4 张图表蓝图、客观代价分析与提示词）
- **基线 `2512.18483v1` 源码级审计报告（本地 `docs/`）**：[docs/critique_2512_18483v1_industrial_gaps.md](file:///d:/project/zero_trust/docs/critique_2512_18483v1_industrial_gaps.md)
- **云端全量原始结果归档（本地 `outputs/`，未推 git）**：
  - `outputs/colab_t4_full/`（V1.0-Full 全量 2,000 人基线）
  - `outputs/colab_t4_full_v15/`（V1.5-Full 含完整消融 B 与四场景双层 PEP 回放）
  - `outputs/colab_t4_full_v151/`（**最新封板**：V1.5.1 两档门控修复 + 5 大顶会基线同口径全量对比 `baseline_comparison.md/.json`）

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
| `IsolationForest` (29 维全特征) | **0.9371** | 0.5926 | 53.71% | 70.24% | 0.9422 / 75.98% | **42.25%** / 1.39% | 1.28% | 43/47 *(S2 0.17%)* | 0.0102 |
| **★ T01 V1.5.1（我方全系统）** | 0.9338 | **0.6200** | **57.60%** | **73.81%** | 0.9512 / 80.45% | **42.25%** / 0.98% | **0.05%** | **44/47 (93.62%)** | 0.0249 |

### 3.4 内部消融、跨域迁移与闭环回放关键结论
- **消融 U2（会话风险累积净增益）**：`Fusion_noGate` (`PR 0.3280 / R@0.1% 30.66%`) → `+U2 SessionAcc` (**`PR 0.4865 (+15.85 pp) / R@0.1% 51.75% (+21.09 pp)`**) → `+两档硬门控` (**`PR 0.6200 / R@0.1% 57.60%`**)。
- **消融 B（抗污染铁证）**：全无监督 `purge=false` 在 `PR-AUC`（`+3.37 pp`）与 `R@0.1%`（`+1.42 pp`）上反超剔除训练恶意标签的 `purge=true` 干净基线。
- **SPEDIA 跨平台迁移（能力验证）**：无标签 Top-1% 预算 `high_risk_cmd` 检出 **`62.85%`** 且 `_simulation` 误报 **`0.003%`**；无监督目标域前 20% 流自适应达 `high_risk_cmd 0.9645`、`system_tamper 0.7086`（去 M2 `0.7179`）、误阻断 **`2.29%`**；`Few-shot 1%`（83 正例）并集 **`0.9011`**。
- **四场景双层 PEP 回放**：Story 1 研发 `c1` 3/3 零阻断；Story 2 ITAdmin 运维 2/2 `ALLOW`、S3 `KCM0466` 7/10 阻断并强踢主管机在途会话；Story 3 员工诱饵 2/2 零阻断、S1 7/14 & S4 9/10 阻断；Story 4a `c2 → c1` 外部标签升级缓存失效 **`0.017 ms`**；Story 4b SPEDIA 5/5 恶意全部 `BLOCK`。

---

## 四、给下一个 AI 的 9 条硬约束与踩坑经验（务必遵守！）

1. **防泄露铁律不可破**：绝不在模型特征中引入任何 `eval_*`、`decoy` 字符串特判、作弊关键词（`wikileaks/dropbox/job/keylogging`）或心理表 `psychometric.csv`；每次改代码必须跑通 `.venv\Scripts\python.exe -m pytest tests -q`（42/42 项）。
2. **评测主指标绝不能退回只看 ROC-AUC**：在 `0.258%` 极端稀疏下，必须以 **`PR-AUC`、`R@0.1%`、`R@1%`、冷启动 `Unseen FPR`、`ITAdmin` 运维误拦、`BTCE Pre-Exfil`** 为核心优化目标（`ISFL-AE` 已实证 `ROC-AUC 0.9356` 但 `PR 0.1677 / R@0.1% 2.67%` 的高 AUC 幻觉）。
3. **坚持“客观平衡 + 不打稻草人”**：所有新基线必须获得对等特征与统一 `val 1%` 阈值校准，并坦诚保留对手领先项（如 `ISFL-AE Seen R@1% = 89.87%`、`IF ROC-AUC = 0.9371`）与我方 4 项真实代价（治理先验元数据、算力开销、老员工个性让渡、跨域 20% 无标签重校准）。
4. **已验证的失败/调参禁区（避免重复踩坑）**：
   - `U2` 不可用线性 `min(1.0, r + carry*prev)`（会把良性 Top-1% 压爆在 `1.0` 粘连），必须保持**对数风险空间 + 告警门控 (`mild_fpr=0.003`)**；
   - `noisy_or` 的 `salience_beta` 不可调至 `≥ 3.0`（会放大 `M1/M4` 离散台阶使 `ITAdmin` 误拦反弹至 3%+）；
   - `ISFL-AE` 等需要冻结编码器再训练解码器的代码必须用 `torch.no_grad()`（用 `torch.inference_mode()` 会在反向传播报 `Inference tensors cannot be saved for backward`）；
   - 给 `per_scenario_recall` 构造 `decision` 列必须使用 `DecisionAction` 枚举对象（不能先赋字符串再 `np.where` 覆写）。
5. **Colab 12.7 GB RAM 卫生**：保存 `TrustPipeline` 前必须置空 `_ctx_scored`、`_ctx_frame` 和 `m3._fitted_frame/_fitted_cache`；在大步之间显式 `del` + `gc.collect()` + `torch.cuda.empty_cache()`。
6. **跨平台兼容性**：本地为 Windows PowerShell 5.1（命令分隔用 `;` 而非 `&&`，Python 环境在 `.venv\Scripts\python.exe`），云端为 Ubuntu Linux（严禁顶层 `import ctypes.wintypes`）。
7. **本地修改 → 300 人冒烟通过 → 推 GitHub → Colab T4 全量实跑**：永远先用 `configs/mvp_local_cpu.yaml` + `pytest` 本地验通，再上 Colab，避免浪费 T4 额度。
8. **L0–L2 工业时序评测避坑铁律（严禁 PA 刷分）**：在 `HAI 23.05` / `SWaT` / `ICS-Flow` 上训练与评估 L0–L2 模型时，**严禁沿用老论文水数据的 Point-Adjustment (PA) 虚高评估**，必须沿用与 L3–L5 主系统一脉相承的**严格时间因果切分 + 极低误报率（`< 1%` FPR、`PR-AUC`、`R@0.1%/1%`）+ 无水分区间级指标 `eTaPR`**。
9. **发表主战场与数据集优先级铁律（新增 · 绝不为 SPEDIA 牺牲 CERT 上限）**：L3–L5 面向 IEEE TIFS / TDSC 顶刊发表的**核心主战场为 `CERT r5.2`（2,000 人、`0.258%`）+ `CERT r6.2`（4,000 人仅 5 内鬼、`0.125%` 极端稀疏）双版本做到同口径全面断层领先**；**`SPEDIA` 明确降级定位为跨平台真实红蓝对抗“加分项 / 补充实验”**。后续所有 L3–L5 算法升级（`M5-DIF`、贝叶斯收缩等）**严禁为了迎合 SPEDIA 零样本表现而束缚或阉割 CERT r5.2 / r6.2 的特征表达与模型上限**，对 SPEDIA 仅守工程底线：**代码兼容零报错、单测全通过、无灾难性退化即可**（真实工业非合成数据主证由阶段二 L0–L2 的 `HAI 23.05` 承担）。

---

## 五、当前已识别的短板与真实代价（阶段二攻关靶点）

1. **跨维度联合切分短板（最大算法红利点）**：当前 `M1..M5` 各自独立输出 1 维标量后再经条件独立 `noisy_or` 融合，丢失了跨维度高阶组合交互——导致纯 29 维 `IsolationForest` 在 S1（`39.8%` vs 我方 `20.4%`）与 S3（`95.0%` vs 我方 `77.5%`）单事件召回上高于我们。
2. **已见老员工极限个性化短板**：共享角色原型使 `Seen R@1%` 为 `80.45%`，低于 `ISFL-AE` 按人专属解码器的 `89.87%`（我们用这部分让渡换取了冷启动 `FPR 0.98% vs 15.04%`，但两者完全可以通过平滑收缩兼得）。
3. **普渡全栈 L0–L2 现场控制域拼图缺口（已决定弃用 `TON_IoT`，改用 `HAI 23.05`）**：当前 `CERT r5.2` + `SPEDIA` 已完整覆盖 **普渡模型 L3–L5（制造运营与企业研发域）**，但尚缺 **L0–L2（现场感知与 PLC 物理控制域）** 的轻量物理一致性校验引擎（`TON_IoT` 偏通用消费/边缘 IoT，已明确替换为真实硬件在环工控测试床 **`HAI 23.05` / `22.04`**，若需强化 Modbus 工业总线协议双源则扩展 **`ICS-Flow`** 或 **`SWaT + HAI 23.05`**）；另可补 `CERT r6.2`（4,000 人仅 5 内鬼极端稀疏）直接正面对标 `ISFL-AE` 与 `BTCE`。
4. **统计显著性与对抗韧性实验缺口**：目前全部为 `seed=42` 单次实验，尚缺 **3–5 组随机种子 `mean ± std`**、超参数敏感性曲线、训练期 `1%–5%` 恶意投毒注入曲线与借鉴 `GIDS-Eval (EG6)` 的掩护边规避攻击评测。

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
| **P0（算法跃升）** | **L3–L5 算法跃升 A + B：`M5-DIF` 角色条件化深度联合隔离 + 冷启动贝叶斯收缩个体残差** | ① 将 `M5` 升级为按角色分桶（`ITAdmin` 独立森林 vs 其余角色共享森林）的跨维联合深度隔离层，融合 29 维上下文 + `M3` 因果双图隐状态，预期把 S1 拉至 `45%–55%`、S3 拉至 `95%+`、全量 `PR-AUC` 冲击 **`0.72–0.78`**；② 在 `M3` 角色原型上叠加按历史样本数 $n_u$ 平滑收缩的轻量个体残差，吸收 `ISFL-AE` `89.87%` 已见优势同时保持冷启动 `FPR < 1%`。 |
| **P1（顶刊压测）** | **`CERT r6.2` 极端稀疏 + 多随机种子 & 对抗韧性套件** | ① 适配 `CERT r6.2`（4,000 人仅 5 内鬼，`0.125%` 稀疏）正面对标 `ISFL-AE` / `BTCE`；② 补齐 3–5 组随机种子 `mean ± std`、训练期 `1%–5%` 恶意投毒曲线与 `GIDS-Eval (EG6)` 掩护边规避压测；③ 按需接入 `LAN` / `2512.18483v1` 官方原仓核心模型类交叉核验。 |
| **P2（按需扩展）** | **顶会主干重构 & V2.0 智能体/联邦治理** | ① 可选将 `M3` 升级为 `CAT (NDSS'26)` 异构动态图 + `Facade (USENIX Sec'26)` 难负样本对比；② 可选接入无作弊 `email.csv` 外部附件统计消融；③ V2.0 扩展：`SAGA (NDSS'26)` AI Agent 委托级联撤销 + 课题 3.4 `FIDES` 脱敏旁路 LLM 审计 + `ENTENTE (NDSS'26)` 跨厂区联邦。 |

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
