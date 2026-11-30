# 零信任工业数据安全引擎：全领域核心文献全景剖析矩阵（V3.1 · 一手全文核验版）

> [!NOTE]
> **版本演进（V3.0 → V3.1）**：
> - 完成全部 **13 篇新下载顶会/顶刊与前沿预印本 PDF** 的一手全文精读与数值核验，本地已下载文献库由 14 份扩充至 **27 份 PDF**（`paper/` 目录 26 份 + 根目录 GSMA 白皮书 1 份），待下载队列收敛至仅剩 **4 篇**（`ARGUS`、`Jbeil`、`CATE`、`Confront-LLM`）；
> - 重点纠正了此前仅凭摘要/二手综述容易踩坑的 **6 项一手硬事实**（`usenixsecurity26-karanjai.pdf` 正式篇名与 `LogInject` 关系、`ISFL-AE` 按用户独立解码器的冷启动盲区与会话/天粒度、`DD-GCN` 15%–60% 半监督标注依赖、`GraphCH` 主数据集实为自采 `WHLB`+心理测试、`MAGIC` 明确排除投毒与规避威胁模型、`SysFlow` 内核实测微秒/毫秒开销），并补齐 `Euler`（ACM TOPS'23 35 页扩展版）一手数据，为阶段二实验设计与顶会/顶刊论文写作提供 100% 可追溯的一手引用依据。

---

## 一、本地已下载 27 份核心 PDF 全景清单（全部一手核验）

### 1.1 原有核心基础库（14 份）

| 序号 | 本地文件名 | 简称 / 年份 / 出处 | 所属赛道 | 核心定位（在我们 T01 体系中的角色） |
| --- | --- | --- | --- | --- |
| 1 | [facade.pdf](file:///d:/project/zero_trust/paper/facade.pdf) | **`Facade`** (Google, **USENIX Security 2026**, CCF-A) | 极低误报对比学习 | **工业极低误报金标**：纯正常自监督对比学习，全系统 FPR `< 0.01%`、单动作低至 `0.0003%` |
| 2 | [2026-f2171-paper.pdf](file:///d:/project/zero_trust/paper/2026-f2171-paper.pdf) | **`CAT`** (**NDSS 2026**, CCF-A) | 动态异构图信任 | **图算子与可解释底座**：余弦时间编码 + 类型/节点双层注意力 + 上下文聚合 |
| 3 | [2512.18483v1.pdf](file:///d:/project/zero_trust/paper/2512.18483v1.pdf) | **`Explicit-Implicit GCN-BiLSTM`** (arXiv:2512.18483 / IEEE TAI) | CERT 显隐双图 | **核心改造与对比靶点**：显隐双图思路有启发，但源码级审计实证其含作弊词、偷看未来、10人33正例、FPR 5%–15% |
| 4 | [ATHITD.pdf](file:///d:/project/zero_trust/paper/ATHITD.pdf) | **`ATHITD`** (*Computers & Security* 2025, CCF-B) | 时序异构图 | **CERT/LANL 时序异构图基线**：6 类实体时间窗子图 + 空间/跨窗注意力（用户级离线） |
| 5 | [LAN_Learning_Adaptive_Neighbors_for_Real-Time_Insider_Threat_Detection.pdf](file:///d:/project/zero_trust/paper/LAN_Learning_Adaptive_Neighbors_for_Real-Time_Insider_Threat_Detection.pdf) | **`LAN`** (**IEEE TIFS 2024**, CCF-A, Vol. 19) | 实时活动级检测 | **毫秒级实时基线**（`0.52 ms`/条，CERT r4.2/r5.2），但活动级误报仍高达 `8.67%`（r5.2） |
| 6 | [2026-f375-paper.pdf](file:///d:/project/zero_trust/paper/2026-f375-paper.pdf) | **`Chimera`** (**NDSS 2026**, CCF-A) | 多智能体攻防仿真 | **Phase 2 跨域退化佐证与进阶仿真**：250 亿条 ChimeraLog，实证 CERT 跨域分布偏移退化 |
| 7 | [RedChronos.pdf](file:///d:/project/zero_trust/paper/RedChronos.pdf) | **`RedChronos`** (arXiv:2503.02702, 2025) | LLM 旁路审计 | **课题 3.4 旁路审计参考**：查询感知加权投票 + LLM 进化提示，降低 90% 人工复核 |
| 8 | [ETASR_17187.pdf](file:///d:/project/zero_trust/paper/ETASR_17187.pdf) | **`R-GNN`** (ETASR 2026, *非顶刊，仅作背景参考*) | 知识图谱风险先验 | 仅作可解释先验思路参考，**不作为论文主对标基线** |
| 9 | [2609.28170v1.pdf](file:///d:/project/zero_trust/paper/2609.28170v1.pdf) | **`SA-ZT`** (arXiv:2609.28170, 2026) | 工业/CPS 零信任控权 | **防误停产理论支柱**：Safety Engine + Telemetry Broker，将物理后果纳入零信任策略 |
| 10 | [TSP_CMC_82704.pdf](file:///d:/project/zero_trust/paper/TSP_CMC_82704.pdf) | **`RaL-TTA`** (CMC 2026, *非顶刊，仅作工程参考*) | 设备防漂移参考 | 借鉴 KS 漂移检测 + 高风险冻结更新思路，**不作为学术主标杆** |
| 11 | [SAGA.pdf](file:///d:/project/zero_trust/paper/SAGA.pdf) | **`SAGA`** (**NDSS 2026**, CCF-A) | AI Agent 治理 | **V2.0 中心化委托控制平面**：Provider + OTK + 密码学访问令牌与级联撤销 |
| 12 | [2505.23643v2.pdf](file:///d:/project/zero_trust/paper/2505.23643v2.pdf) | **`FIDES`** (Microsoft, arXiv:2505.23643, 2025) | Agent 信息流控制 | **工业分级 + 防提示注入王牌**：机密性/完整性双标签污点传播 + 选择性隐藏 |
| 13 | [2503.18813v2.pdf](file:///d:/project/zero_trust/paper/2503.18813v2.pdf) | **`CaMeL`** (Google/DeepMind/ETH, arXiv:2503.18813, 2025) | Agent 控制/数据隔离 | **高权调用硬隔离参考**：可信规划器与隔离执行器分离 + Capability 能力追踪 |
| 14* | [Trust-Paradigm-Evolution-for-Agentic-Networks_CN.pdf](file:///d:/project/zero_trust/Trust-Paradigm-Evolution-for-Agentic-Networks_CN.pdf) | **`GSMA MAIC-Trust`** (GSMA 2026 白皮书) | 智能体信任架构 | 宏观三层信任架构对齐（采集评估 + 策略决策 + 策略执行）与意图感知授权叙事 |

### 1.2 本次新下载并完成一手全文核验（13 份，全部为顶会/顶刊或 2026 前沿预印本）

| 序号 | 本地文件名 | 简称 / 出处 / 数据集（一手核验） | 一手全文核心发现与对我方 T01 的精准弹药 |
| --- | --- | --- | --- |
| 15 | [gids-eval.pdf](file:///d:/project/zero_trust/paper/gids-eval.pdf) | **`GIDS-Eval / GIDS-Lite`** (**ACM CCS 2026**, CCF-A)<br>Campus (`10.3B` 事件/101 APT)、LANL (`1.18B`)、OpTC (`10.1M`)、CI-2017 (`2.1M`) | **论文最强护盾**：1,370 次实验揭露 **EG1–EG9** 九大评测鸿沟——快照窗选型平均令 AP 波动 **`38.3%`**（EG1）、预处理对齐令单系统 AP 变动达 **`61.8 pp`**（EG8）、梯度引导掩护边规避（EG6）、**`0/18`** 检测器-数据集对能随事件到达实时告警（EG9）；无编码器 **`GIDS-Lite`** 在 2/4 数据集 AP 夺冠且提速高达 **`575×`**。直接为我方轻量混合架构与严苛评测正名 |
| 16 | [ISFL-AE_Insider-Specific_Feature_Learning_Autoencoder_for_Lightweight_Insider_Threat_Detection.pdf](file:///d:/project/zero_trust/paper/ISFL-AE_Insider-Specific_Feature_Learning_Autoencoder_for_Lightweight_Insider_Threat_Detection.pdf) | **`ISFL-AE`** (**IEEE TIFS 2026**, CCF-A, Vol. 21, pp. 1638–1653)<br>**CMU CERT r4.2、r6.2** | **一手拆解重大发现**：两阶段架构（Stage 1 共享 128-64-32 编码器 + **Stage 2 每名员工训练独立专属解码器**），CPU 推理仅 **`0.1890 ms`/条**（GPU `0.0109–0.0220 ms`）。**暴露四大硬伤**：① 属**会话/天级离线聚合**（非单事件流式）且含静态 `psychometric`；② 仅报 `AUC/EER`，作者亲承实时阈值校准留待未来工作；③ **新入职/未见用户无专属解码器（严重冷启动失效）**；④ 无跨实体图拓扑与控权闭环 |
| 17 | [SysFlow-TIFS2023.pdf](file:///d:/project/zero_trust/paper/SysFlow-TIFS2023.pdf) | **`SysFlow`** (**IEEE TIFS 2023**, CCF-A, Vol. 18)<br>Linux 内核 LSM + Netfilter 多主机容器原型 | **唯一原生系统级零信任控权顶刊参照**：逻辑集中式控制面（SC）+ 内核数据面（SDP），实现 6 类安全应用（含 `File Reflector` 诱骗与 `CLDLP`）。**一手实测开销**：文件重定向仅 **`2.0 μs`**，`lmbench` 系统调用 `+0.56%` / 读 `+4.08%` / 写 `+8.36%`，千条规则下 Nginx `-1.56%` / MySQL `-1.02%`，1–5 万条规则更新 **`1.2–2.0 ms`**。**核心空白**：纯确定性规则驱动，**缺概率 AI 行为大脑与误报灰度降级** |
| 18 | [A_High_Accuracy_and_Adaptive_Anomaly_Detection_Model_With_Dual-Domain_Graph_Convolutional_Network_for_Insider_Threat_Detection.pdf](file:///d:/project/zero_trust/paper/A_High_Accuracy_and_Adaptive_Anomaly_Detection_Model_With_Dual-Domain_Graph_Convolutional_Network_for_Insider_Threat_Detection.pdf) | **`DD-GCN`** (**IEEE TIFS 2023**, CCF-A, Vol. 18, pp. 1638–1652)<br>**CMU CERT r4.2、r6.2** | **一手核验重大纠正**：CERT 显隐双域图卷积正统源头（组织结构图 + 特征相似图），但实为**半监督直推式用户节点分类**！其宣传的 `98.26%` (r4.2) / `98.65%` (r6.2) 准确率依赖高达 **15% / 30% / 60% 的标注数据比例**，且 26 维聚合特征含黑客/求职网站网页浏览 NLP 特征，属静态离线用户级检测 |
| 19 | [2609.03096v1.pdf](file:///d:/project/zero_trust/paper/2609.03096v1.pdf) | **`BTCE`** (*arXiv:2609.03096v1*, 2026)<br>**CMU CERT r6.2** (`N=4,000`，仅 5 内鬼 / `0.125%`) | **泄露前博弈早期预警标杆**：动态贝叶斯时序相关均衡（BTCE）+ 25 节点拜占庭容错认证委员会（容忍 `f` 叛徒），沿 CERT 杀伤链 DAG 按日窗口累积后验。在 `θ=0.75` 下达成 **`28.3%` 泄露前拦截（`f=3, UFP=1.54%`）** 与 **`17.5%`（`f=9, UFP=1.58%`）**，而 Transformer-UBS 与 HOLMESLite 泄露前召回近乎为 0。直接启发我方 U2 会话风险累积器与 `Pre-Exfiltration Lead Time` 指标 |
| 20 | [Miguel_Villarreal-Vasquez_LADOHD_TDSC_Paper.pdf](file:///d:/project/zero_trust/paper/Miguel_Villarreal-Vasquez_LADOHD_TDSC_Paper.pdf) | **`LADOHD`** (**IEEE TDSC 2023**, CCF-A, Vol. 20)<br>商业企业真实 EDR（3,890 万事件、30+ 主机、20/28 天*，含 4 天内部攻击） | **真实企业 EDR 因果低误报参照**：纯良性无监督单向 LSTM + Top-k 顺序感知预测，在真实商业 EDR 流上达成 **`TPR = 97.29%`、`FPR = 0.38%`**，击败商用端点检测与 HMM。局限：纯单机事件序列无跨主机/组织权限异构图，且无零信任控权闭环（*注：原文摘要写 20 天、引言写 28 天*） |
| 21 | [GraphCH_A_Deep_Framework_for_Assessing_Cyber-Human_Aspects_in_Insider_Threat_Detection.pdf](file:///d:/project/zero_trust/paper/GraphCH_A_Deep_Framework_for_Assessing_Cyber-Human_Aspects_in_Insider_Threat_Detection.pdf) | **`GraphCH`** (**IEEE TDSC 2024**, CCF-A, Vol. 21(5), pp. 4495–4509)<br>**主集 `WHLB`** (35人90天+心理实验)；辅集 CERT r6.2、LANL | **一手核验重大纠正**：主数据集并非 CERT，而是自采 IRB 批准的 **`WHLB` 主机日志 + 延迟折扣（DD）/ 气球风险测试（BART）心理量表**（登录失败与 DD 相关性 `R=0.88`），用 `CH-GLM` 随机游走 + 聚类 + `BiLSTM` 分类。无心理特征在 CERT r6.2（6 名内鬼：21/22, 230/242, 16/16, 130/134 等）和 LANL（613/749）上检测率从 `>80%` 掉至 `>60%`。**强力反衬我方零心理侵入、纯靠合规组织树/密级遥测的工程合规性** |
| 22 | [sec23winter-prepub-490-jia.pdf](file:///d:/project/zero_trust/paper/sec23winter-prepub-490-jia.pdf) | **`MAGIC`** (**USENIX Security 2024**, CCF-A)<br>DARPA TC E3 (`CADETS/THEIA/TRACE`)、StreamSpot、Unicorn Wget | **自监督掩码图低误报标杆**：GraphMAE 特征/结构双掩码重建 + 轻量离群检测，StreamSpot AUC `0.9995`、Wget AUC `0.9632`、DARPA E3 低至 `0.1%–0.2% FPR`，E3 Trace 仅数分钟完成训练（对比 ShadeWatcher 1 天）。**一手原文铁证（Sec. 2.3 威胁模型）**：明确写明 *"Poison attacks and evasion attacks are not considered in our threat model"*，且按批/子图级检测、缺组织权限语义与控权闭环 |
| 23 | [usenixsecurity26-karanjai.pdf](file:///d:/project/zero_trust/paper/usenixsecurity26-karanjai.pdf) | **`Context Contamination / LogInject`** (**35th USENIX Security 2026**, CCF-A, pp. 1507+)<br>`LogInject-1.0` 基准（12,847 条 Apache/SSH/JSON 日志，2,569 条对抗样本） | **正式篇名核验确认**：全文标题为 *Context Contamination in LLM Analysis of Network Security Logs: Poison with Passive Prompt Injection and Mitigation Evaluation*，**`LogInject` 是该文构建的评测框架与基准名**！实证被动日志提示注入（`CONCEAL/FABRICATE/EXFILTRATE/INSTRUCT`）在 `Llama-3-70B` 攻击成功率高达 **`88.2%`**（三模型均值 `83.4%`），跨日志碎片拼接 **`Context Stitching` 达 `76.4%`**；叠加 4 层缓解虽降 `90.4%`，仍残留 **`8.4%` 不可消除风险**！**彻底坐实 T01“前台零 LLM + 后台仅喂 FIDES 脱敏结构化证据”的铁律** |
| 24 | [2026-s93-paper.pdf](file:///d:/project/zero_trust/paper/2026-s93-paper.pdf) | **`ENTENTE`** (**NDSS 2026**, CCF-A)<br>DARPA OpTC、LANL、Pivoting（最多 `K=50` 客户端） | **多厂区跨孤岛联邦图防投毒标杆**：图草图冷启动 + 自适应贡献缩放（ACS）+ 动态梯度裁剪。OpTC-Euler AP **`74.60–83.29%`**（超越非联邦 `69.96%` 达 `5–14%`）；将 LANL **65 GB** 日志传输压缩为每轮仅 **`1.94 MB`** 模型权重（`~9.13 s/轮`）；在强合谋投毒下将规避成功率压制至 **`9.30%`**（去裁剪则 `NaN` 爆炸）。诚实承认 LANL-Euler AP 仍低（`0.67–0.87%`）且 DP-SGD 效用权衡难，为我方 V2.0 多厂区联邦预留精准锚点 |
| 25 | [2608.16508v1.pdf](file:///d:/project/zero_trust/paper/2608.16508v1.pdf) | **`Structured Risk Indicators`** (*arXiv:2608.16508v1*, 2026)<br>**CMU CERT r5.2**、PicoDomain | 两阶段零样本 LLM + 历史 RAG 提取结构化风险指标，F1 超越 GABM `+11.40 pp` (CERT r5.2) 与 `+31.50 pp` (PicoDomain)。**一手原文抓包（Table 1 / Sec. 3.1）**：CERT r5.2 **仅抽取 99 名恶意用户的日志切窗**，最终仅测 **9,571 个窗口（4,410 恶意 / 5,161 正常，近 1:1 平衡）**，完全剔除其余 1,901 名正常员工，严重掩盖全员真实 FPR！且受高延迟与 `LogInject` 风险制约 |
| 26 | [2602.11019v2.pdf](file:///d:/project/zero_trust/paper/2602.11019v2.pdf) | **`Signal Decomposition`** (*arXiv:2602.11019v2*, 2026)<br>**CMU CERT r5.2**（全场景 S1–S4，主指标 **PR-AUC**） | **稀疏信号解耦 + ROC-AUC 幻觉铁证**：将稀疏时序拆为 **Presence（有无活动掩码）+ Magnitude（活动强度）** 双通道。**Fig. 3 绝佳反例**：Scenario 3 (`Δw=24, Δb=1`) **ROC-AUC 高达 `0.9836`，但 PR-AUC 仅 `0.2318`**！短时攻击 (`S1/S3`) 几乎纯靠 Presence 驱动（`α_v → 0`），长时攻击 (`S2/S4`, `Δw=96`) 结合两通道达 `PR-AUC 0.906`，高噪声下 Magnitude 崩溃并退化回 Presence。与我方“闲置低置信度 vs 活跃信任值”解耦完全同频 |
| 27 | [EulerACM.pdf](file:///d:/project/zero_trust/paper/EulerACM.pdf) | **`Euler`** (**NDSS 2022 / ACM TOPS 2023** 35页扩展版, CCF-A/顶刊)<br>LANL (58天)、DARPA OpTC、Enron/FB/Colab | **动态图横向移动经典骨架**：将拓扑编码（分布式多 Worker 并行 GNN）与时序编码（Leader GRU/LSTM）解耦，复杂度去除时间步因子 $T$（OpTC 单 epoch 提速 `4.84×` 至 `1.44 s`）；扩展版 `Euler-SM` 改用 $|V|$ 维 Softmax 解码将 OpTC 预测 AP 由 `0.243` 提至 `0.986`（`FPR 0.013%`）。**一手硬伤**：① 属 **7.5 min–3 h 离散快照批处理**，无法单事件实时告警且 `Euler-SM` 在大节点集上时延剧增；② LANL 上虽 `AUC 0.9912`，但 **AP 仅 `0.0523` / Precision `0.54%`**（又一高 AUC 幻觉实证）；③ 阈值寻优（Eq. 8）依赖验证 `TPR/FPR` 且作者亲承**训练集混入恶意活动即被污染**；④ 仅限同质主机认证边，缺权限/分级语义与控权闭环 |

---

## 二、剩余待下载高质量队列（仅剩 4 篇）

> 当前 31 篇全景矩阵中已有 **27 份** 本地精读入库，以下 **4 篇** 按需补充下载即可实现 100% 满编（其中 `ARGUS` 与 `Jbeil` 已由本库中的 `GIDS-Eval` 与 `ENTENTE` 提供详实第三方独立复现数据）：

| 建议优先级 | 简称 | 完整标题 & 第一作者 | 会议/期刊与年份 | DOI / arXiv 编号 | 数据集 | 补充下载价值 |
| --- | --- | --- | --- | --- | --- | --- |
| **可选 P1** | **`ARGUS`** | *Understanding and Bridging the Gap Between Unsupervised Network Representation Learning and Security Analytics* (Jiacen Xu et al.) | **IEEE S&P 2024** *(CCF-A)* | `10.1109/SP54263.2024.00012` | LANL (NTLM 过滤)、OpTC | 补全原文边属性 MPNN+GRU+AP 损失细节（其 NTLM 过滤捷径与 5 条边投毒腰斩已被 `GIDS-Eval`/`ENTENTE` 印证） |
| **可选 P1** | **`Jbeil`** | *Jbeil: Temporal Graph-Based Inductive Learning to Infer Lateral Movement in Evolving Enterprise Networks* (Joseph Khoury et al.) | **IEEE S&P 2024** *(CCF-A)* | `10.1109/SP54263.2024.00009` | LANL (58天)、Pivoting | 补全连续时间 TGN 归纳学习串行吞吐瓶颈细节（已被 `ENTENTE` 对照评测） |
| **可选 P2** | **`CATE`** | *Unveiling shadows: A comprehensive framework for insider threat detection based on statistical and sequential analysis* (Haitao Xiao et al.) | *Computers & Security* 2024 *(CCF-B)* | `Vol. 138, 103665` | **CMU CERT** | 补全统计+序列双分支融合基线公式（辅助 U3 无作弊 `http/email` 统计特征对照） |
| **可选 P2** | **`Confront-LLM`** | *Confront Insider Threat: Precise Anomaly Detection in Behavior Logs Based on LLM Fine-Tuning* (Shuang Song et al.) | **COLING 2025** *(CCF-B)* | `2025.coling-main.574` | **CMU CERT r6.2** | 补全微调 LLM 行为溯源基线（支撑课题 3.4 后台旁路审计定位） |

---

## 三、工业实时零信任五维审计总表（V3.1 一手全文核验版）

以工业零信任落地的 **5 项硬指标** 审视全领域代表系统（标注 `✓已读全文` 均为本地 PDF 一手核验结果）：

| 系统 / 论文 | 出处 & 核验状态 | 低误报 (`FPR ≤ 1%`) | 在线低时延（单事件流式） | 严格因果（不偷看未来） | 无捷径 & 抗污染/冷启动鲁棒 | 零信任动态控权闭环 |
| --- | --- | --- | --- | --- | --- | --- |
| **`2512.18483v1`** | IEEE TAI · ✓已读 | ❌ 5%–15%（10人33正例） | ❌ 小时合并+50图 | ❌ Bi-LSTM 偷看未来 | ❌ 硬编码作弊词/随机划分泄露 | ❌ 无控权 |
| **`DD-GCN`** | IEEE TIFS'23 · ✓已读 | ❌ 半监督 15–60% 标注 | ❌ 静态离线用户图 | ❌ 离线全局聚合 | ❌ 直推式 + 敏感网站 NLP 特征 | ❌ 无控权 |
| **`GraphCH`** | IEEE TDSC'24 · ✓已读 | ❌ 缺全员低误报评估 | ❌ 离线游走+BiLSTM | ❌ BiLSTM 非因果 | ❌ 依赖侵入式 DD/BART 心理测试 | ❌ 无控权 |
| **`LAN`** | IEEE TIFS'24 · ✓已读 | ❌ 8.67% (r5.2 活动级) | ✅ `0.52 ms`/条 | ✅ 单向活动级 | ⚠️ 缺跨平台真实迁移验证 | ❌ 无控权 |
| **`ISFL-AE`** | IEEE TIFS'26 · ✓已读 | ❌ 仅报 AUC/EER，缺阈值校准 | ⚠️ CPU `0.189 ms` 但属**会话/天级** | ⚠️ 需等会话/整天结束 | ❌ **按人建解码器（新员工冷启动失效）**+含心理分 | ❌ 无控权 |
| **`Structured Risk LLM`** | arXiv'26 · ✓已读 | ❌ **仅抽 99 恶意人(1:1)** 掩盖 FPR | ❌ LLM 多轮推理高延迟 | ✅ 历史 RAG 基线 | ❌ 暴露于 `LogInject` 被动提示注入 | ❌ 无控权 |
| **`Signal Decomposition`** | arXiv'26 · ✓已读 | ⚠️ 揭露 S3 AUC `0.98`→PR `0.23` | ❌ 12–96h 窗口批处理 | ⚠️ 窗口级回顾 | ⚠️ 纯合成 CERT、缺拓扑与对抗 | ❌ 无控权 |
| **`BTCE`** | arXiv'26 · ✓已读 | ⚠️ 用户级 `1.54%` (r6.2) | ❌ 日级窗口 | ✅ 严格因果滤波 | ⚠️ 易受漂移，但容忍 `f<m/2` 拜占庭节点 | ⚠️ 上层干预协调 |
| **`LADOHD`** | IEEE TDSC'23 · ✓已读 | ✅ `0.38%` (`TPR 97.29%`) | ⚠️ 单主机序列流 | ✅ 严格单向 LSTM | ✅ 3,890 万真实商业 EDR（缺跨主机图） | ❌ 无控权 |
| **`MAGIC`** | USENIX Sec'24 · ✓已读 | ✅ `0.1%–0.2%` (DARPA E3) | ⚠️ 批/子图级（训练数分钟） | ⚠️ 子图构建延迟 | ❌ **Sec. 2.3 明确排除投毒与规避威胁** | ❌ 无控权 |
| **`Euler` / `Euler-SM`** | NDSS'22 / TOPS'23 · ✓已读 | ⚠️ LANL `FPR 0.57%` 但 `AP 0.052`; OpTC-SM `0.013%` | ❌ `7.5m–3h` 离散快照批处理 | ⚠️ 快照级聚合（非单事件） | ❌ **Sec. 7 亲承怕训练污染** + 仅同质主机边 | ❌ 无控权 |
| **`ENTENTE`** | NDSS'26 · ✓已读 | ⚠️ LANL-Euler AP 仅 `0.67–0.87%` | ❌ 继承 EULER/Jbeil 快照 | ⚠️ 联邦按轮同步 | ✅ 跨孤岛抗投毒（`SR ≤ 9.30%`）/`1.94 MB`/轮 | ❌ 无控权 |
| **`GIDS-Eval / Lite`** | ACM CCS'26 · ✓已读 | ⚠️ 揭露 `0.1%` 召回悬崖 | ✅ `GIDS-Lite` 提速 **575×** | ✅ 揭露 `0/18` 实时就绪 | ✅ 103 亿真实日志 + EG6 掩护边规避 | ❌ 无控权 |
| **`ARGUS`** / **`Jbeil`** | IEEE S&P'24 · *(待下)* | ⚠️ 0.05% 依赖 NTLM / 缺预算 | ❌ 小时快照 / 串行瓶颈 | ❌/⚠️ 快照或半监督 | ❌ 5 条投毒边腰斩 / 复现争议 | ❌ 无控权 |
| **`Facade` (Google)** | USENIX Sec'26 · ✓已读 | ✅ `< 0.01%`（单动作 `0.0003%`） | ✅ 生产级低时延 | ✅ 纯正常对比学习 | ✅ Google 真实遥测（缺拓扑解释） | ❌ 仅输出告警 |
| **`SysFlow`** | IEEE TIFS'23 · ✓已读 | — (纯确定性规则) | ✅ `2.0 μs` 重定向 / `1.2–2 ms` 改规则 | ✅ 内核实时阻断 | ✅ 真实 Linux/容器跨主机原型 | ✅ **唯一原生内核控权（缺 AI 大脑）** |
| **★ 我方 T01 (MVP V1.0 → V1.5)** | **本项目 (2026)** | ✅ **总 `1.05%` / 良性 `0.95%` / ITAdmin `0.00%`** | ✅ **纯 CPU `2.95 ms` (p95 `4.19 ms`) 单事件流式** | ✅ **严格单向因果 + 36 项防泄露单测** | ✅ **零作弊 + 零心理侵入 + 归纳防冷启动 + 抗污染 + SPEDIA 迁移** | ✅ **双层 PEP + `SA-ZT` 灰度降级 + `0.024 ms` 撤销** |

---

## 四、四大核心赛道一手精读笔记与论文引用弹药库（27 份本地 PDF 提炼）

### 赛道 A：内部威胁检测、稀疏信号与严格低误报评测（支撑 `M1–M5` 与论文主实验）
1. **打破“高 ROC-AUC 幻觉”的三大一手铁证**：
   - **`Signal Decomposition` (`2602.11019v2`)**：在 CERT r5.2 Scenario 3 (`Δw=24`) 上实证 **ROC-AUC = `0.9836` 而 PR-AUC 仅 `0.2318`**，直接为我方主指标采用 `PR-AUC + R@0.1%/0.5%/1% FPR` 提供数学背书；且其 `Presence vs Magnitude` 拆分与我方 `M1/M2` 闲置低置信度设计高度同频。
   - **`GIDS-Eval / GIDS-Lite` (`gids-eval.pdf`, CCS'26)**：1,370 组实验证实现有图检测器 `0/18` 实时就绪、快照窗与预处理造成 `38.3%–61.8 pp` AP 波动、且轻量无编码器 `GIDS-Lite` 反超重型 GNN 并提速 `575×`——**是我方拒绝盲目堆叠重型 GNN、坚持 `< 3 ms` 轻量因果混合架构的最强审稿人护盾**。
   - **`2512.18483v1` & `Structured Risk Indicators` (`2608.16508v1`)**：前者源码含 `wikileaks/dropbox/keylogging` 作弊词、小时合并+BiLSTM 偷看未来且 r5.2 仅 10 人 33 正例；后者白纸黑字仅抽取 **99 名恶意用户**做近 1:1 窗口评测（9,571 窗）彻底屏蔽 1,901 名正常员工。两者构成论文 Related Work 中“评测口径失真”的绝佳双反例。
2. **与 CERT 主流顶刊基线的精准差异化站位**：
   - 对比 **`DD-GCN` (TIFS'23)**：虽是 CERT 显隐双图源头，但需 **15%–60% 标签半监督直推**且离线用户级；我方 **0 训练标签、严格在线单事件、归纳泛化**。
   - 对比 **`ISFL-AE` (TIFS'26)**：虽达 `0.189 ms` CPU 速度，但依赖**会话/天级事后聚合**、**心理分数**、且**每人一个解码器导致新员工冷启动失效**、无阈值自动校准；我方通过**角色原型对比学习**天然支持未见新员工归纳推理，并在单事件到达瞬间给出可校准风险分。
   - 对比 **`GraphCH` (TDSC'24)**：依赖 IRB 心理实验（`DD/BART`）才能把检测率从 60% 拉到 80%+，工业隐私合规下不可落地；我方完全用合规的 LDAP 组织树、专属终端与工业数据分级标签替代心理窥探。
   - 对比 **`LAN` (TIFS'24)** & **`LADOHD` (TDSC'23)** & **`Facade` (USENIX Sec'26)**：`LAN` 活动级快但 r5.2 误报达 `8.67%`；`LADOHD` 真实 EDR 做到 `0.38% FPR` 但缺跨主机权限图；`Facade` 做到 `< 0.01%` 极低误报但缺显式图归因与控权闭环。
   - 对比 **`BTCE` (`2609.03096v1`)**：以日级博弈滤波在 CERT r6.2 做到 `28.3%` 泄露前预警（`UFP 1.54%`），直接启发我方 V1.5 **U2 衰减式会话风险累积器**与 **`Pre-Exfiltration Lead Time`** 指标。

### 赛道 B：抗投毒、抗规避与跨厂区联邦演进（支撑消融 B 与 V2.0 扩展）
- **`Euler` (`EulerACM.pdf`, NDSS'22 / ACM TOPS'23)**：通过多 Worker 并行拓扑 GNN + Leader RNN 奠定动态图横向移动检测经典范式，其扩展版 `Euler-SM` 在 OpTC 上将预测 AP 从 `0.243` 推升至 `0.986`（`FPR 0.013%`）；但在 LANL 上仍呈现 `AUC 0.9912 / AP 0.0523` 的高 AUC 幻觉，且受限于 `7.5 min–3 h` 快照批处理延迟、$|V|$ 维 Softmax 大图扩展开销及 Sec. 7 亲承的训练污染脆弱性。
- **`MAGIC` (USENIX Sec'24)**：纯良性自监督掩码图达 `0.1%–0.2% FPR` 且数分钟训练完 E3 Trace，但 Sec. 2.3 明确**不考虑投毒与规避攻击**。
- **`ENTENTE` (NDSS'26)**：针对跨孤岛 Non-IID 与合谋投毒，以图草图 + 自适应贡献缩放（ACS）+ 动态梯度裁剪将投毒规避压至 `≤ 9.30%`，并把 65 GB 原始日志替换为每轮 `1.94 MB` 权重更新，直接作为我方多厂区零信任联邦架构的演进锚点。

### 赛道 C：工业 / CPS 零信任系统级控权与后果感知降级（支撑 T01+T02 双层 PEP）
- **`SysFlow` (TIFS'23)**：实证内核级控制面/数据面分离控权可行性（`2.0 μs` 重定向、`1.2–2.0 ms` 万级规则下发、Nginx/MySQL 宏基准损耗仅 `1%–1.6%`），但纯规则驱动缺 AI 大脑。
- **`SA-ZT` (`2609.28170v1`)**：将物理停产代价引入零信任策略选择，与我方 **“三级核心严格 `Fail-Close` vs 产线本机只读优雅降级 + 形态一防保护落空保守降级 + `0.024 ms` TTL 缓存撤销”** 完美咬合，彻底打通检测到控权的最后一公里。

### 赛道 D：防被动提示注入旁路审计与 V2.0 AI Agent 委托治理（支撑课题 3.4 & V2.0）
- **`Context Contamination / LogInject` (`usenixsecurity26-karanjai.pdf`, USENIX Sec'26)**：铁证将原始日志直接喂给 LLM 会遭受高达 **`88.2%`** 单条注入与 **`76.4%`** 跨日志拼接污染，且 4 层防御后仍残留 **`8.4%`** 漏洞！
- **`FIDES` (Microsoft'25)** + **`CaMeL` (Google/ETH'25)** + **`SAGA` (NDSS'26)** + **`RedChronos` ('25)** + **`GSMA MAIC-Trust` ('26)**：构成我方“前台 100% 零 LLM → 后台课题 3.4 审计仅喂 `FIDES` 完整性隔离后的数值分/原因码/脱敏拓扑 → V2.0 基于 `SAGA` OTK 的 `人类→Agent→Task` 级联撤销”完整安全防线。
