# 阶段二 P1 · `CERT r6.2` 实验设计审核包（v2.1 · 复核通过；全量在分支上跑，验收清单见第 14 节）

> **用途**：v1 经审核员逐行核查后的修订版（v2），复核后补入裁决 9–11 与只记录、不改行为的统计（v2.1）。4 项 P0、4 项 P1、4 项 P2 全部改完并有单测覆盖，11 条裁决全部落实；v2.1 的 diff 已复核为「纯观测记录与文档补充，未改动任何算子行为」。**按裁决 11，全量实跑在分支 `p1-cert-r62` 上进行，`main` 保持封板基线，回归门通过 + 第 14 节验收通过后一次性合并。**
> **版本**：分支 `p1-cert-r62`。全量运行的代码状态 = 标签 `p1-r62-review-v2.1`（`bed0a9c`）；此后分支上只有文档改动（`git diff --stat p1-r62-review-v2.1..p1-cert-r62` 可核）。历史：`p1-r62-review-v2` = 审核意见修订版，`p1-r62-review-v1` = 初版。本地已验证的范围见第 10 节；任何 r6.2 全量数字都**还没有**。
> **配套阅读**：[HANDOVER_PHASE1_MVP.md](HANDOVER_PHASE1_MVP.md)（3.6 / 6.3 节与第四节硬约束）、[MVP_REPORT.md](MVP_REPORT.md) 第 7 节。

---

## 0. 审核范围与结论

本包覆盖 7 组实验：主 PK（E1）、显著性（E2）、多种子（E3）、训练期投毒（E4）、EG6 掩护 / 慢速规避（E5）、超参数敏感性（E6）、回归门（E7）。

v1 的审核结论是「架构洁净度、防泄露意识、逐位等价内存治理与基线对等性都非常高，但代码级核查抓出 4 项必须在全量前修复的 P0 硬缺陷，改完 P0 再上」。本版是改完之后的状态：第 8 节逐项对应，第 12 节记录 8 条裁决的落实方式，第 13 节列出全部改动与验证方式。

---

## 1. 研究问题

- **H1（主结论）**：在 4,000 人、极端稀疏（测试期正样本 0.0040% = 161 / 4,065,121）的 `CERT r6.2` 上，T01 V2.0 与 5 大顶会 / 经典基线在**完全相同**的切分、特征边界、无监督口径、验证集阈值校准下同口径 PK，低误报指标（`PR-AUC`、`R@0.1%`、`R@1%`、冷启动误拦、`ITAdmin` 运维误拦、`BTCE` 泄露前拦截）是否仍全面领先。
- **H2（冷启动）**：对训练期从未出现过的 10% 用户，误拦率与检出是否保持（r5.2 封板结果：`Unseen` 良性阻断率 `1.09% vs 15.04%`；1.087% 取整，v1 误写成 0.98%，那是 V1.5.1 的数字）。
- **H3（对抗韧性）**：训练期投毒 1–10%、测试期 EG6 掩护 / 慢速规避下，T01 相对 `IsolationForest` / `ISFL-AE` 的退化幅度。
- **H4（稳定性）**：3 个随机种子的 `mean ± std`、用户级配对 bootstrap 95% CI、DeLong 显著性（Holm 校正后），以及单因子超参数敏感性。

---

## 2. 数据与边界

### 2.1 控制面边界（r5.2 与 r6.2 100% 统一，不再变动）

只用 NIST SP 800-207 零信任控制面的四类数据：**`logon` + `device` + `file`（含 `decoy_file`）+ `LDAP`**。
不接入：`http.csv`（SWG 范畴，90 GB）、`email.csv`（SEG 范畴，8 GB）、`psychometric.csv`（红线：心理测评表）。

### 2.2 r6.2 规模与答案键

| 项 | 数值 |
| --- | --- |
| 控制面事件 | **7,096,996**（logon 3,530,285 / file 2,014,883 / device 1,551,828） |
| 用户 / 主机 | 4,000 人；主机约 4,400 台 |
| 时间跨度 | 2010-01 … 2011-05（18 个月 LDAP） |
| 答案键命中（控制面） | **15 / 70 / 12 / 64 = 161**：S1 `ACM2278` / S2 `CMP2946` / S3 `PLJ1771` / S4 `CDE1846` |
| 不在范围内 | S5 `MBG3183`：仅 4 条 `http` 上传，控制面 0 事件 |
| 冒用账号 | S3 有 2 条 keyed 事件记在借用账号 `HIS1706` 下：`eval_insider_id` 归因给 `PLJ1771`，`HIS1706` 不算内鬼 |

- 答案键按 `insiders.csv` 的 `details` 列**逐文件归属**（r5.2 的 1–4 号是群体场景，不能按场景号一对多）；已用 r5.2 ETL 回归验证（封板 parquet 3,534,675 行逐列取值一致）。
- 公开日历窗口很松（S2 的 70 条 keyed 事件全部落在公开窗口之外，S3 的 12 条只有 2 条在窗口内）：**ground truth 只用 keyed 事件标签**；窗口标签（`eval_is_insider_window`，共 545 行，全在测试期）只用于把战役期行为从「良性」里剔除，不参与任何训练或校准。

---

## 3. 协议

### 3.1 主协议 B（整月边界，已锁定）

| 分区 | 日期 | 事件数 | keyed 事件 | 窗口行 |
| --- | --- | --- | --- | --- |
| train | 2010-01-01 … 2010-05-31 | 2,161,213 † | **0** | **0** |
| val | 2010-06-01 … 2010-07-31 | 870,642 † | **0** | **0** |
| test | 2010-08-01 … 2011-05-31 | **4,065,121** | **161**（全部） | 545 |

† train / val 是**移除 10% 冷启动留出用户之前**的人数（`prepare_cert` 先按整条流切分，再把留出用户的行从 train / val 里去掉；精确到留出之后的人数在运行日志的 `splits` 里逐次记录）。test 是 `prepare_cert` 切到 2011-05-31 末之后的人数：canonical 流在测试期内共 4,065,141 行，其中 **20 行晚于 2011-05-31**（数据文件在 6 月初还有零星记录），按切分定义被丢弃（`dropped_after_test_window = 20`）。v1 把 4,065,141 写成了测试事件数，已更正。

- 严格时间因果：`train.max < val.min`、`val.max < test.min`，由 `assert_strict_ordering` 断言。
- Val 两个月，与 r5.2 日历的 Val 长度对齐；Val 内 0 条 keyed 事件，所以 `fusion.mode` 固定为 `noisy_or`（只需良性行）。
- **冷启动留出**：按运行时角色分层、由种子决定、与标签无关地抽 10% 用户（`select_unseen_users`）；他们的事件**不进 train 与 val**，但全部出现在 test。每个种子单独记录哪些内鬼落入留出集（r6.2 只有 4 名可观测内鬼，这是抽样方差，不是模型方差）。
- **所有方法共用同一切分**（T01 与 5 大基线）。

**披露（须写入论文）**：B 的 Val 原为 2010-07-01 … 08-11（六周）。在 300 人开发子集冒烟（非论文数字）上看到 `ITAdmin` 误拦 0.90% / 工作点 FPR 1.31% 后，于**任何全量运行之前**调整为上述整月边界。调整后的开发子集冒烟未见改善（FPR 1.53% / 误拦 1.15%，差异在噪声内）；完整对照见 MVP_REPORT 7.3。T01 的全部算法超参数是封板的 r5.2 V2.0 配置**原样迁移，未在 r6.2 上调过**。

### 3.2 副协议 A（r5.2 日历，次要）

train 2010-01…10 / val 2010-11…12 / test 2011-01…05，测试期只含 S2 / S4 共 134 条 keyed 事件。**裁决 7：推迟到附录阶段**，第一版全量不跑。

---

## 4. 无监督与防泄露机制（逐条对应代码与测试）

| # | 机制 | 代码落点 | 守卫 |
| --- | --- | --- | --- |
| 1 | 训练不读任何攻击标签 | `training.purge_train_malicious: false` → `normal_event_mask` 在该模式下返回全 1，不读 `eval_*` 列 | `tests/test_anti_leakage.py`（54 项） |
| 2 | 融合律不依赖验证集正例 | `fusion.mode: noisy_or`（固定），只用良性验证行拟合尾律 | 配置断言 + `test_anti_leakage` |
| 3 | 阈值只用良性验证行 | `calibrate_threshold(benign_risk, target)`：block 1% / step-up 5% / mask 10% | `labeled_benign_mask` 仅用于校准与报告，不用于拟合 |
| 4 | 硬门控准入 | 每条门控的**良性验证率 ≤ 0.05%** 才启用（`hard_gates.max_benign_val_rate`） | `_calibrate` 逐门控记录 `gate_val_rates` |
| 5 | 零作弊词、零 `eval_*` 特征 | `schema.find_leaking_columns` 在导入期断言；特征白名单 | 导入期即失败 |
| 6 | 严格因果上下文 | 主机归属 / 会话状态 / USB 频次只用事件自身及之前的事件；训练期产物只在 train 上拟合 | `test_anti_leakage` 的前缀一致性测试 |
| 7 | 冷启动留出与标签无关 | `select_unseen_users` 只按角色分层 + 种子 | r6.2 适配测试 |
| 8 | 答案键归属正确 | `cert_adapter.load_cert_answers` 按 `details` 逐文件；重复内鬼 / 无事件标签即报错 | `tests/test_cert_r62_adapter.py`（21 项） |
| 9 | 回归门 | 封板检查点重打分必须逐键复现封板数字 | `colab_t4_regression_gate_r52.ipynb`（实数差 ≤ 1e-4、计数差 ≤ 2） |

**Ablation B 在协议 B 下是空操作（裁决 8）**：训练期（2010-01…05）内 keyed 事件 **0 条**、窗口行 **0 条**（第 3.1 节的表，由数据核对得到），所以 `purge_train_malicious: true` 的对照训练读到的是**同一条训练流**，重训只会测到 M3 的训练噪声。r6.2 两个配置已设 `evaluation.run_ablation_b: false`，Notebook 默认 `SKIP_ABLATION_B = True`。purge 消融的意义保留在 r5.2 / 协议 A（训练期含 2010 年攻击标签）的运行里，那里照跑。

---

## 5. 方法与对等规则

### 5.1 T01 V2.0（六通道）

`M1` 身份 / `M2` 终端外设 / `M3` 因果序列（显隐双图 + 单向 GRU + 角色原型 + Z 空间经验贝叶斯收缩）/ `M4` 权限密级 / `M5` 时空上下文（角色班次 + 主机拓扑 + 孤立森林连续尾）/ `M6` 角色条件化联合隔离森林 → `noisy_or` 尾律融合 → U2 会话风险 → 6 条硬门控 → `SA-ZT` 策略。
超参数 = `configs/colab_t4_full_r62.yaml`（与封板 r5.2 配置只在路径 / 切分 / 输出上不同，单测锁定）。

### 5.2 五大基线（同口径，不打稻草人）

| 基线 | 出处 | 一句话 |
| --- | --- | --- |
| `IsolationForest` | 经典（ISFL-AE Table VII） | 29 维表格无监督孤立森林 |
| `GIDS-Lite` | ACM CCS'26 | 免编码器的统计实体-边异常评分 |
| `DeepLog` | CCS'17 / LAN Table II | 单向 2 层 LSTM 自回归预测 |
| `ISFL-AE` | IEEE TIFS'26 | 共享 128-64-32 编码器 + 按人专属解码器（冷启动回退共享解码器） |
| `LAN-Unsup` | IEEE TIFS'24（因果无监督改造） | 单向 LSTM 序列编码 + top-k=10 邻居图聚合 |

对等规则：**同一切分**、**同一特征边界**（零作弊词因果上下文）、**100% 无监督**、**同一验证集 1% FPR 阈值校准**、逐基线落盘 `test_scores_<baseline>.parquet`（与 T01 的 `test_scores_t01.parquet` 同一套测试事件）。基线超参数沿用 r5.2 封板设定，未在 r6.2 上调。r5.2 上对手领先的项（如 `ISFL-AE` Seen `R@1% = 89.87%`、`IF ROC-AUC = 0.9371`）照实保留。

---

## 6. 评价指标（裁决 2：六个预登记主指标）

- **主指标（六个，预登记，全部进 Holm 校正族）**：`PR-AUC`、`R@0.1%`、`R@1%`、冷启动 `Unseen` 良性阻断率、`ITAdmin` 跨机登录误拦率、`BTCE` 泄露前拦截率。
- **次要**：`ROC-AUC`（DeLong 检验的唯一对象）、`R@0.5%` / `R@5%`、诱饵文件误拦率、工作点（验证集阈值）召回 / FPR / 精确率、`BTCE` 提前量、逐场景事件召回与用户召回、seen / unseen 分解、SPEDIA 零样本（加分项）。
- **双行报告（裁决 3）**：T01 与 5 个基线都并列两行——「全部 S1–S4（161 条）」与「剔除 S2（CMP2946）后 S1 / S3 / S4（91 条）」。后者由 `significance_cert.py --exclude-scenario 2` 从**同一份落盘分数**算出，零额外训练、零重拟合。
- **口径说明**：`R@FPR` 用测试集上的 oracle 阈值（通行报告口径）；工作点指标用验证集校准的固定阈值。两者分别列出，不混用。

---

## 7. 实验矩阵

| 编号 | 实验 | 做法 | 产出 | 预计耗时（T4 参考） |
| --- | --- | --- | --- | --- |
| E7 | 回归门 | 封板 r5.2 检查点重打分，逐键对比（容差 1e-4 / 计数 2）；**不过不跑 r6.2** | 回归门结果 | 15–35 分钟 |
| E1 | 主 PK | `train_and_eval_mvp.py`（含消融 A / U2 / C；**不含消融 B**，见第 4 节）+ `run_baselines_cert.py`（5 大基线） | `mvp_metrics.json`、`baseline_comparison.md` | 30–60 + 40–60 分钟 |
| E2 | 显著性 | 用户级**配对** bootstrap 95% CI（1,000 次，精确加权实现，**以内鬼为重采样单元**）+ DeLong（Sun & Xu 2014，**仅 ROC-AUC**）；`p_gap` 为**平局双侧**符号份额；两个 Holm 族（全部 `p_gap` 一族、DeLong 一族），同时报 raw 与校正 p，**校正后 < 0.05 才算显著**；S2 剔除的双行表 | `significance.{json,md}` | 约 10 分钟 |
| E3 | 多种子 | 种子 `42 / 2025 / 3407`（seed 42 = 主运行，`--reuse` 记录、不重跑）；逐种子独立进程、独立落盘、断点续跑；每个种子在自己的冷启动留出集上配对重跑 `IsolationForest` / `ISFL-AE`，`collect` 给出配对基线的逐种子值与 `mean ± std` | `seed_statistics.{json,md}` | 每个新种子 25–35 分钟 + 配对基线 |
| E4 | 训练期投毒 | 主曲线：每个**已见**测试内鬼 ρ ∈ {1, 2, 5, 10}% 的本人训练期良性事件改成其 keyed 事件的内容（时间戳不动、均匀铺开），同一 ρ 全部已见内鬼同时注入、只动 train；附录：全局污染 ρ ∈ {1, 3, 5}%（裁决 6） | `adversarial_results.{json,md}` + 逐内鬼统计 | 每个条件 15–25 分钟 |
| E5 | EG6 规避 | `evade:slow`（keyed 事件一天一件、保留各自钟点、**每个事件留在原来的日历月内**）/ `evade:cover`（周围插入本人良性事件作掩护，掩护行是负样本，**不离开 keyed 事件所在的月份与测试期**）/ `slow+cover`；回答键不变。**`clean` 先跑并落盘 T01 / IF / ISFL-AE 的拟合产物，`evade:*` 只重打分、不重训** | 同上 | `clean` 15–25 分钟；每个 `evade:*` 条件只做 prepare + 打分 |
| E6 | 敏感性 | 单因子：评估期（`session_risk.*`、`fusion.tail_mass`）从检查点重校准不重训；训练期（M3 `kappa`、M5 `tail_start` / `tail_slope`、M6 树数：`n_raw_trees + 32` → 80 / 128 / 224）每点一次独立训练 | `sensitivity.{json,md,png}` | 评估期 10–15 分钟；训练期每点约一次完整训练 |

- E4 的每个条件在隔离进程里：先改 canonical 流，再经 `prepare_cert` 重算主机归属、因果上下文、M3 序列与 U2；T01、`IsolationForest` 与 `ISFL-AE` 在同一条被投毒的流上各拟合一次。冷启动内鬼没有训练足迹，无法被投毒（照实记录）。
- E5 只改测试期：训练流与 `clean` 完全相同，所以三个模型都复用 `clean` 的（落盘在 `<root>/clean/`），规避行与 `clean` 的差异只来自操纵本身，不混入训练噪声（M3 训练不可逐位复现；`ISFL-AE` 的逐用户解码器在 CPU 上也有约 1e-7 的固有非确定性，本地实测同一进程连跑两次也不逐位相同）。
- **为什么 slow 要留在原月份**：LDAP 属性（在职、角色、域、主管）是逐月名册事实，名册缺席连击按月计数。把事件挪到下个月，要么让它背上过期的名册属性，要么（对已离职账号）把缺席连击推到第 2 个月、点亮「离职账号活跃」硬门控——那不是规避，是日历伪影。测试 `test_slow_evasion_keeps_every_keyed_event_in_its_own_month` 用一个 2 月 25 日开始、账号已离职的战役验证：压缩进 2 月、连击不变；反事实地挪一条到 3 月，连击即为 2。
- **审核裁决 9（已确认）**：全员留在原自然月，不只约束离职账号。LDAP 月度快照同时决定 `role / functional_unit / supervisor / ldap_active`，这样既封死离职账号的缺席连击 ≥ 2 伪触发，也消除了在职账号跨月换岗 / 换主管 / 次月离职的属性错配，威胁模型对称且干净。在真实 r6.2 流上用算子本身的记录实算（只读 4 列、不训练）：月内步长 S1 `ACM2278` 22.35 h、S2 `CMP2946` 8.43 h、S3 `PLJ1771` 24.00 h、S4 `CDE1846` 跨三个月分别 24.00 / 13.63 / 17.62 h，最小步长是 U2 会话风险重置窗口（`reset_gap_sec = 4 h`，半衰期 15 min）的 2.1 倍以上。
- **步长不是全部（披露）**：步长 ≠ U2 实际看到的相邻间隔：每个事件保留自己的钟点，钟点回绕（深夜事件后面跟一个清晨事件）会让个别相邻对仍落在重置窗口内。按时间排序的 157 个相邻 keyed 事件对里，规避前有 141 对（90%）在 4 h 窗口内，规避后剩 **3 对（2%）**：S1 一对（56 min）、S2 两对（9 min、0 min；S2 本来就是 23 天的长战役）。这三对是 U2 仍可跨事件累积的全部余地，照实披露；算子的记录逐内鬼与合计给出「重置窗口内的相邻对：前 / 后」，对抗结果表里有专门一节。
- ρ 跨过 5% 的理由：M3 个人参考的截尾线是 `trim_q = 0.95`。
- 建议 E4 / E5 先在 r5.2 上跑（99 名内鬼，曲线更稳、每次拟合更便宜），再用 r6.2 复核。
- r6.2 只有 4 名可观测内鬼：用户级 bootstrap 区间主要反映「重采样抽到哪几个内鬼」，论文须说明。

---

## 8. 验收清单（v1 的 11 项；复核已通过，合并前的全量实跑验收见第 14 节）

| # | 检查项 | 现状（v2） | 结论 |
| --- | --- | --- | --- |
| 1 | 切分严格时间因果、无重叠；val 0 正例；test 覆盖全部 161 条；全方法共用 | 数据核对通过（第 3.1 节，人数已更正）；`assert_strict_ordering` | 已复核 |
| 2 | 训练 / 校准不读攻击标签；融合律与阈值只用良性验证行 | 第 4 节 #1–#4 | 已复核 |
| 3 | 无作弊词、无 `eval_*` 特征、无未来信息 | 第 4 节 #5–#6 | 已复核 |
| 4 | 冷启动留出与标签无关，且逐种子记录内鬼归属 | 第 3.1 节；`run_seeds_cert.py collect` | 已复核 |
| 5 | 基线对等：同切分 / 同特征边界 / 无监督 / 同阈值口径；不删对手领先项 | 第 5.2 节 | 已复核 |
| 6 | 评价指标预先指定，主次分明，口径（oracle 阈值 vs 验证集阈值）不混用 | 第 6 节（六个主指标已预登记） | 已复核 |
| 7 | 统计方案：3 种子 mean ± std；配对 bootstrap CI；DeLong | 第 7 节 E2 / E3；Holm 两族、平局双侧 `p_gap`、以内鬼为单元（第 13 节 P0-1 / P1-3） | 已复核 |
| 8 | 投毒 / 规避的威胁模型定义清楚、可复现、基线同流 | 第 7 节 E4 / E5；`evade:*` 复用 `clean` 模型、slow 不跨月（第 13 节 P0-2 / P1-2） | 已复核 |
| 9 | 披露项完整（切分调整、CMP2946、S5、4 名内鬼、M3 不可逐位复现） | 第 9 节 | 已复核 |
| 10 | 回归门先于任何 r6.2 运行；失败即停 | 第 7 节 E7 | 已复核 |
| 11 | 第 12 节的待定问题已有裁决 | **11 条裁决全部落实**，逐条见第 12 节 | 已复核 |

---

## 9. 已知局限与披露

1. **S2 `CMP2946` 是控制面内的结构性盲区（对任何方法都一样）**：其 2011-03 的设备事件 240 次（Connect / Disconnect 成对约 120 对；日常月份 200–230 次、约 100–115 对），70 条 keyed 事件全在其中；同月全人群月度设备事件的中位数 60、p75 128、p90 364，CMP2946 在 713 名活跃用户中排第 153。开发子集上 S2 事件召回 0/70。论文照实披露，并说明 5 大基线在相同控制面下同样看不到它；主表并列「剔除 S2」的那一行（裁决 3）。
2. **S5 控制面 0 事件**：不在评测范围内，可观测内鬼 = 4 名。
3. **统计功效**：161 条正例、4 名内鬼；用户级区间的含义有限（见第 7 节）。
4. **M3 训练不可逐位复现**（同种子两次训练权重最大差 0.033）：所以报多种子 mean ± std；封板数字的复现以冻结检查点重打分为准。
5. **切分调整**：见第 3.1 节的披露。
6. **时间漂移**：开发子集上工作点 FPR（1.3–1.5%）高于验证集 1% 目标；测试期长达 10 个月。全量结果出来后照实报告，不为此事后调阈值。
7. **`R@FPR` 的 oracle 口径**：见第 6 节。
8. **投毒威胁模型的边界**：只考虑「本人训练期事件 → 本人攻击内容」与全局污染两种；不考虑投毒验证集、不考虑对抗性优化、不考虑冷启动内鬼（无训练足迹）。ρ 以本人训练期事件数为基准（裁决 6）。
9. **EG6 规避保持回答键**：keyed 事件仍是正例，掩护行是负例；slow 模式下，某个月放不下一天一件时取能放进**该月**的最大步长（不小于一分钟）。
10. **慢速规避的残留相邻对**：步长 ≠ U2 实际看到的相邻间隔：每个事件保留自己的钟点，钟点回绕（深夜事件后面跟一个清晨事件）会让个别相邻对仍落在重置窗口内。按时间排序的 157 个相邻 keyed 事件对里，规避前有 141 对（90%）在 4 h 窗口内，规避后剩 **3 对（2%）**：S1 一对（56 min）、S2 两对（9 min、0 min；S2 本来就是 23 天的长战役）。这三对是 U2 仍可跨事件累积的全部余地，照实披露；算子的记录逐内鬼与合计给出「重置窗口内的相邻对：前 / 后」，对抗结果表里有专门一节。
11. **seed 42 下四名可观测内鬼全部是已见用户**：用引擎的切分函数在真实流上算出，`ACM2278 / CMP2946 / PLJ1771 / CDE1846` 都不在冷启动留出集里（400 人），所以主运行的冷启动内鬼数为 0；冷启动内鬼的结果取决于其他种子是否把某名内鬼抽进留出集（逐种子记录，见 E3）。

---

## 10. 已验证 / 未验证

**已验证（本地，最终代码）**
- 回归门：封板检查点重打分，**1,072 个指标叶子逐位一致（容差 0）**。
- 事件级比对：封板代码 vs 当前代码，115,526 条测试事件 × 39 个数组逐位相同（引擎的全部内存治理改动逐位等价）。
- `pytest`：**136 passed**（v1 的 126 项 + v2 新增 9 项：对抗 3、统计 3、种子 2、敏感性 1；另更新配置一致性测试以区分协议 B / A 的消融开关；v2.1 再加 1 项：慢速规避的相邻对计数）。
- 慢速规避在真实 r6.2 流上的记录（只读数据、不训练）：在真实 r6.2 流上用算子本身的记录实算（只读 4 列、不训练）：月内步长 S1 `ACM2278` 22.35 h、S2 `CMP2946` 8.43 h、S3 `PLJ1771` 24.00 h、S4 `CDE1846` 跨三个月分别 24.00 / 13.63 / 17.62 h，最小步长是 U2 会话风险重置窗口（`reset_gap_sec = 4 h`，半衰期 15 min）的 2.1 倍以上。 相邻对：步长 ≠ U2 实际看到的相邻间隔：每个事件保留自己的钟点，钟点回绕（深夜事件后面跟一个清晨事件）会让个别相邻对仍落在重置窗口内。按时间排序的 157 个相邻 keyed 事件对里，规避前有 141 对（90%）在 4 h 窗口内，规避后剩 **3 对（2%）**：S1 一对（56 min）、S2 两对（9 min、0 min；S2 本来就是 23 天的长战役）。这三对是 U2 仍可跨事件累积的全部余地，照实披露；算子的记录逐内鬼与合计给出「重置窗口内的相邻对：前 / 后」，对抗结果表里有专门一节。
- 基线重构的逐位等价：`IsolationForest` 新旧实现同一份输入逐位相同；`ISFL-AE` 同一份权重下新旧打分路径逐位相同，落盘重载后逐位相同。
- 300 人 r6.2 冒烟：切分调整前后各一次，均端到端通过（峰值 5.4 GB）；数字见 MVP_REPORT 7.3（非论文数字）。

**未验证（待全量实跑）**
- r6.2 全量的任何 T01 数字；5 大基线在 r6.2 上的任何数字；多种子、投毒、规避、敏感性的任何结果。
- 全量打分阶段的内存峰值在 M5 分块之后的实测值（分块之前本机测到 12.9 GB 私有提交；prepare 阶段 6.5 GB）。

---

## 11. 复现步骤

服务器（80 GB RAM + A100）或 Colab（T4 / 12.7 GB）通用；`device: auto` 自动用 GPU。输入：本地 `data/processed_r62/` 的 4 个文件（32 MB）拷到同路径，或 `python scripts/run_etl.py --config configs/colab_t4_full_r62.yaml` 重建。

```bash
# 1) 回归门（先于一切 r6.2 运行；Colab 用 notebooks/colab_t4_regression_gate_r52.ipynb）
# 2) 主 PK + 基线 + 显著性（含剔除 S2 的双行表）
python scripts/train_and_eval_mvp.py --config configs/colab_t4_full_r62.yaml
python scripts/run_baselines_cert.py --config configs/colab_t4_full_r62.yaml --resume
python scripts/significance_cert.py --run outputs/colab_t4_full_r62_v20 --resamples 1000 --exclude-scenario 2
# 3) 可选：多种子（seed 42 复用主运行；配对基线断点续跑）/ 对抗 / 敏感性（详见 HANDOVER 6.3）
python scripts/run_seeds_cert.py plan --config configs/colab_t4_full_r62.yaml --root outputs/seeds_r62_v20 --seeds 42,2025,3407
python scripts/run_seeds_cert.py run --config configs/colab_t4_full_r62.yaml --root outputs/seeds_r62_v20 --seeds 42,2025,3407 --reuse 42=outputs/colab_t4_full_r62_v20 --baselines isolation_forest,isfl_ae --skip-ablation-b
python scripts/run_seeds_cert.py collect --root outputs/seeds_r62_v20
python scripts/significance_cert.py --root outputs/seeds_r62_v20 --resamples 1000 --exclude-scenario 2
```

Colab 一键脚本：[notebooks/colab_t4_full_r62.ipynb](notebooks/colab_t4_full_r62.ipynb)。Notebook 里 `BRANCH = 'p1-cert-r62'`：审核版合并进 `main` 之前先拉这个分支，合并后改回 `'main'`。

---

## 12. 审核裁决（11 条，已全部落实）

| # | 问题 | 裁决 | 落实 |
| --- | --- | --- | --- |
| 1 | 多重比较 | **必须做 Holm-Bonferroni** | `statistics.holm_bonferroni`；两个族（全部 `p_gap`、DeLong）；表格列 `p_gap raw / Holm`、`p_DeLong raw / Holm`，★ 仅在 `p_adj < 0.05` 时出现；JSON 里 `holm.p_gap` / `holm.delong` 保存逐检验的 raw 与校正 p |
| 2 | 主指标预登记 | **六个**：`PR-AUC`、`R@0.1%`、`R@1%`、`Unseen` 良性阻断率、`ITAdmin` 跨机误拦、`BTCE` 泄露前拦截率 | 第 6 节；种子统计与敏感性表的列都以这六个开头（`run_seeds_cert.PRIMARY` 单一定义，敏感性表直接引用它，`test_the_primary_metrics_are_the_six_preregistered_ones_and_come_first` 锁定） |
| 3 | S2 的处理 | **双行**：全部（161）与剔除 S2（91），T01 与全部基线同口径 | `significance_cert.py --exclude-scenario 2`，从同一份落盘分数算出第二个报告块，Notebook 的每条 r6.2 显著性命令都带它 |
| 4 | 种子数 | **3 个足够**（42 / 2025 / 3407）；seed 42 复用主运行 | `run_seeds_cert.py --reuse 42=<主运行目录>`，不重跑 |
| 5 | 配对基线范围 | `IsolationForest` + `ISFL-AE` **认可**，但 `collect` 必须汇总它们的 mean ± std | `run_seeds_cert.py collect`：`## Paired baselines` 表（逐种子 + mean ± std，六个主指标与逐场景召回），JSON `paired_baselines` |
| 6 | 投毒比例基准 | 以**本人训练期事件数**为基准，认可；全局污染留附录 | 未改；文档与表格注释写明 |
| 7 | 副协议 A | **推迟到附录** | Notebook 默认 `RUN_CALENDAR_A = False`；第一版全量不跑 |
| 8 | 消融 B | 协议 B 下**跳过**（`--skip-ablation-b`），并用数据证明是空操作 | 两个 r6.2 配置 `run_ablation_b: false`；第 4 节用「训练期 keyed = 0」的数据事实证明 |
| 9 | slow 的作用范围（复核时提出） | **全员留在原自然月**，无需改回只限离职账号：**审核裁决 9（已确认）**：全员留在原自然月，不只约束离职账号。LDAP 月度快照同时决定 `role / functional_unit / supervisor / ldap_active`，这样既封死离职账号的缺席连击 ≥ 2 伪触发，也消除了在职账号跨月换岗 / 换主管 / 次月离职的属性错配，威胁模型对称且干净。 | 设计不变；算子记录新增「重置窗口内的相邻对：前 / 后」的逐内鬼与合计统计，`collect` 出一节（第 7 节、第 9 节第 10 条） |
| 10 | 慢速规避残留的 3 / 157 相邻对（复核时提出） | **照实披露、算子不改、不加新变体**：141 → 3 已打散 97.9% 的会话内相邻对，其中 2 对落在控制面盲区 S2；可观测场景 S1 / S3 / S4 只剩 S1 跨零点回绕的 1 对（56 min）。强行挪钟点会反过来篡改 `hour_of_day` / `is_off_hours`，引入新的时序伪影；照实披露最经得起审稿人检验 | 设计不变；披露在第 9 节第 10 条；算子记录逐次给出这对计数 |
| 11 | 合并时机 | **先在分支 `p1-cert-r62`（`p1-r62-review-v2.1`）上直接跑全量**；`main`（`39f35f1`）保持已封板 V2.0 的纯净基线；回归门通过 + 全量实跑验收后一次性合并，同时把 notebook 的 `BRANCH` 切回 `'main'` | 第 14 节的全量实跑验收清单（期望值已预先算好）；HANDOVER 6.3 与模板 D |

---

## 13. 审核意见落实清单

### P0（全量前必须修）

| # | 意见 | 改动 | 验证 |
| --- | --- | --- | --- |
| P0-1 | `p_gap` 平局只计一侧：999 个 0 + 1 个负 → p = 0.002；DeLong 的 p 印在全部 6 张表里；没有多重比较校正 | `statistics.py`：`p_gap = min(1, 2·(min(n_le, n_ge)+1)/(n+1))`，平局两侧都计，新增 `gap_ties`；`holm_bonferroni`（step-down，NaN 透传）；`significance_report` 返回两个 Holm 族；渲染器只在 `roc_auc` 表给出 `p_DeLong` 列，全部 p 显示为 `raw / Holm`，★ 仅在 `p_adj < 0.05` | `test_statistics.py`：全平局 → p = 1.0；混合情形 `p = 2·(ties+1)/(n+1)`；Holm 数值用例（含 step-down 单调性与 NaN 透传——这个用例抓出并修掉了实现里「按键名而不是按 p 排序」的 bug）；`p_DeLong` 列只出现在 ROC 表；`--exclude-scenario 2` 的第二块 |
| P0-2 | `evade:slow` 跨月会点亮 `GATE_DEPARTED_ACCOUNT_ACTIVE`；`evade:*` 每个条件重训，混入训练噪声 | `adversarial.evade_slow`：每个 keyed 事件留在原日历月，放不下就取该月内最大步长；结束时断言月份与测试期都没越界。`baselines.py`：`IsflAeFit` / `IsolationForestFit`（`save` / `load` / 重打分）。`run_adversarial_cert.py`：`clean` 先跑并把 T01 检查点、编码器、IF、ISFL-AE 落盘到 `<root>/clean/`；`evade:*` 用 `TrustPipeline.load(...).attach(prepared)` 复用，三个模型都不重训；缺产物时明确拒绝而不是重训；结果里记录 `model_fit` 与逐方法 `fit_source` | `test_adversarial.py`：离职账号的晚月战役被压进当月、连击不变、反事实对照；`evade:*` 端到端走复用路径、`fit_seconds` 为空；`planned_conditions` 保证 `clean` 先跑；新旧打分路径逐位比对 |
| P0-3 | Notebook 导入不存在的 `RoleConditionedJointModel`；敏感性 `--only eval\|fit` 被 argparse 拒绝 | 三个 Notebook 的导入改为 `JointIsolationModel`；`run_sensitivity_cert.py --only` 同时接受 `eval` / `fit` 与全名 | Notebook 生成器逐 cell `compile()`；`test_sensitivity_driver.py::test_only_takes_the_short_class_names_the_usage_line_spells` |
| P0-4 | 测试事件数 4,065,141 应为 4,065,121（20 行被切）；train / val 是留出前人数；Unseen FPR 1.09%；裁决要写进文档 | 本文件 §1 / §3.1 / §10 / §12 / §13；`MVP_REPORT.md` §7；`HANDOVER_PHASE1_MVP.md` | 文档 |
| P1-1 | 种子驱动 resume 时给了 `--baselines` 而基线缺失不会补跑；`collect` 不汇总配对基线 | `run_seeds_cert.py`：resume / reuse 的种子缺 `baseline_comparison.json` 就补跑；`--reuse` 连同基线文件一起带过来；`collect` 输出配对基线表与 JSON | `test_seeds_driver.py`：断点续跑补基线且不重训；复用带回基线；汇总数值等于各种子文件里的值 |
| P1-2 | `poison_seen_insiders` 的攻击内容池应限于测试期 keyed 事件；`evade_cover` 应夹在测试期内；`evade_slow` 需要结束断言 | 三处都改（池 = `keyed_test_mask & 本人`；掩护行按 keyed 事件所在月与测试期夹取；slow 结束断言） | `test_adversarial.py`：载体内容 ⊆ 本人测试期 keyed 事件的内容；掩护行不越月 / 不越测试期 |
| P1-3 | bootstrap 的聚类键应为 `scores["insider"]` | `significance_report` 用 `insider` 列作重采样单元 | `test_report_resamples_insiders_not_accounts` |
| P1-4 | 剔除 S2 的双行表要从落盘分数算，覆盖全部基线 | `significance_cert.py --exclude-scenario` | 同 P0-1 |
| 附带 | 测试过程中发现的既有缺陷 | `run_baselines_cert.py` 在 `epochs` / `samples_per_epoch` 为空时 `int(None)` 崩溃 → 回退到基线自己的默认值 | `test_seeds_driver.py`（合成语料配置即空值） |
| 裁决 2 | 六个主指标要在表里排在最前 | `run_seeds_cert.PRIMARY`（`HEADLINE` 的前 6 项，单一定义）；敏感性表的 `TABLE` 直接引用它；两张表的抬头都注明 | `test_the_primary_metrics_are_the_six_preregistered_ones_and_come_first`；敏感性测试断言列顺序 |
| 裁决 8 | 配置一致性测试要跟上消融开关 | `test_r62_configs_differ_..._and_the_ablation_switch`：协议 B 的两个配置 `run_ablation_b: false`，协议 A 的日历配置保持 `true`（其训练期含 2010 年攻击标签，purge 对照有意义） | 同左 |

### 裁决 9 之后的补充（v2.1，只记录、不改行为）

审核员复核 v2..v2.1 的结论：「纯观测记录与文档补充，未改动任何算子行为」。

| 项 | 改动 | 验证 |
| --- | --- | --- |
| 慢速规避的会话关联统计 | `evade_slow` 的记录逐内鬼与合计给出「重置窗口内的相邻 keyed 对：前 / 后」（窗口取 `session_risk.reset_gap_sec`）；`collect` 新增一节「Slow evasion: in-month steps and session linkage」。算子的操纵逻辑一字未动 | `test_slow_evasion_counts_the_pairs_the_session_accumulator_can_still_bridge`（钟点回绕留下一对、窗口取自配置）、突发 → 0、月内压缩 → 0、端到端结果表 |

### P2

| # | 意见 | 改动 |
| --- | --- | --- |
| P2-1 | 网格注释应写明总树数 = `n_raw_trees + 32`（80 / 128 / 224） | `configs/sensitivity_grid.yaml` 注释 |
| P2-2 | 敏感性的三步写同一个日志（`'w'` 互相覆盖） | Notebook 改为 `sensitivity_{plan,run,collect}_r62.log` |
| P2-3 | 拼写 `positivitives` | 已改 |
| P2-4 | 审核包 §1 的 Unseen FPR 0.98% → 1.09% | 本文件 §1 |

---

## 14. 全量实跑验收清单（合并 `main` 的前提；在任何全量数字出现之前预登记）

> 裁决 11：先在分支 `p1-cert-r62` 上跑全量（运行的代码状态 = 标签 `p1-r62-review-v2.1`，`bed0a9c`；此后分支上只有文档改动），回归门通过 + 本清单逐项通过后，一次性合并进 `main`（同时把三份 notebook 的 `BRANCH` 改回 `'main'`）。
> 口径：本清单只验**有效性与完整性**——协议、切分、计数、产物齐全、无泄露标志；**不以成绩好坏作为通过条件**。H1 成立与否由主表与显著性表回答，照实写进报告；合并的是代码与流程，不是结论。

期望值由引擎自己的切分函数（`held_out_users` + `make_strict_temporal_split`）在真实 r6.2 canonical 流上算出（seed 42；只读数据、不训练）。

### A. 回归门（E7，先于一切）

| 检查 | 通过条件 |
| --- | --- |
| `outputs/regress_r52_v20/` | `compare_metrics.py` 退出码 0（封板 r5.2 检查点重打分：实数差 ≤ 1e-4、计数差 ≤ 2） |
| `[mem]` 探针 | prepare / 拟合 / 打分各阶段峰值都记录下来；Colab 上打分阶段 < 12,000 MB 才继续（服务器 80 GB 不设限） |

### B. 主运行（E1：`outputs/colab_t4_full_r62_v20/mvp_metrics.json`）

| 键 | 期望值 |
| --- | --- |
| `splits.dropped_after_test_window` | 20 |
| `splits.train.events` / `users` | **1,959,220** / 3,600 |
| `splits.val.events` / `users` / `val_positives` | **789,248** / 3,518 / **0** |
| `splits.test.events` / `users` | **4,065,121** / 3,867 |
| `splits.unseen_users` | 400（角色分层：tier 0–5 分别 10 / 18 / 196 / 41 / 42 / 93） |
| `test.malicious_event.positives` | **161** |
| `splits.test_insiders` | seen = 全部 4 名（代码 `64` = S1 `ACM2278`、`815` = S2 `CMP2946`、`2987` = S3 `PLJ1771`、`676` = S4 `CDE1846`），unseen = []；`unseen_insiders` = 0 |
| `per_scenario` 的事件数 | S1 15 / S2 70 / S3 12 / S4 64（S1+S3+S4 = 91；S3 的 2 条记在借用账号 `HIS1706` 下） |
| `hard_gates` | `enabled` 清单与每条门的 `benign_val_rate`（≤ 0.05%）已记录；被禁的门连同其良性验证率在 `disabled_benign_val_rate` 里 |
| `thresholds` | 全部为有限数 |
| 消融 | 有 A / U2 / C；**没有** `ablation_b_purge_train_malicious`（协议 B 关闭，裁决 8） |
| 内存 | `peak_memory_mb` 与 `memory_timeline` 完整 |

### C. 基线（`baseline_comparison.json`）

- `baselines` 含 5 个：`isolation_forest / gids_lite / deeplog / isfl_ae / lan_unsup`（另有两行参照 `t01_full`、`m3_causal_clean`）。
- `meta.test_events == 4,065,121`、`meta.test_positives == 161`、`meta.seed == 42`、`meta.unseen_users == 400`。
- 每个基线：`threshold_at_val_1pct_fpr` 有限；`test.roc_auc / pr_auc / recall_at_fpr_0.001 / 0.005 / 0.01 / 0.05` 有限；`per_scenario` 有 S1–S4。
- `test_scores_<baseline>.parquet` 5 个 + `test_scores_t01.parquet`，行数一致（`significance_cert.py` 会校验是同一套测试事件）。

### D. 显著性（E2：`significance.{json,md}`）

- 主块：`events == 4,065,121`、`positives == 161`；`holm.p_gap` 有 30 个键（5 基线 × 6 指标），`holm.delong` 5 个键。
- 剔除块 `excluding_scenario_2`：`positives == 91`、`events == 4,065,051`、`scenario == 2`，同样两个 Holm 族。
- `significance.md`：`p_DeLong raw / Holm` 列只出现在两处 ROC 表；★ 只出现在校正后 p < 0.05 的格子里。

### E. 可选套件（跑了就验，没跑不算失败）

| 套件 | 通过条件 |
| --- | --- |
| 多种子（E3） | `seeds_r62_v20/seed{42,2025,3407}/` 各有 `mvp_metrics.json`（seed 42 带 `REUSED_FROM.txt`，指向主运行）；每个种子 `splits.test.events == 4,065,121`、positives 161、`unseen_users == 400`；每个种子有 `baseline_comparison.json` 且含 `isolation_forest` 与 `isfl_ae`；`seed_statistics.json` 的 `seeds == [42, 2025, 3407]`、`paired_baselines` 含两者；逐种子 `test_insiders` 记录完整 |
| 对抗（E4 / E5） | `adversarial_r62_v20/`：`clean` 存在且 `clean/` 下四个拟合产物齐全；每个 `evade:*` 的 `model_fit` 为复用 `clean`、三个方法的 `fit_seconds` 为空；`evade:slow` 的 `pairs_within_session_reset == {total 157, before 141, after 3}`；每个 `poison:*` 的 `insiders` 为 4 名已见测试内鬼（seed 42 下 4 名全部已见），各条件的 `positives` 仍为 161 |
| 敏感性（E6） | `sens_r62_v20/sensitivity.json`：所跑类别的 `pending == []`，每个点的 `positives == 161` |

### F. 验收之后

结果回写 MVP_REPORT 第 7 节与论文表格 → 合并 `main`（`--no-ff`）→ 三份 notebook 的 `BRANCH` 改回 `'main'` → 打封板标签。
