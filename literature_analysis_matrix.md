# 零信任工业数据安全引擎：本地 14 份核心文献全景剖析矩阵（V2.1）

> [!NOTE]
> **关于“是否需要把 PDF 转为 Markdown”的建议**：  
> **不需要**把每篇 10–125 页的 PDF 单独转成完整 `.md` 文件（既占空间、公式表格容易转乱，又造成上下文冗余）。直接对原始 PDF 做结构化拆解，将核心机制、数据集、局限与课题落点沉淀到本**统一论文矩阵**中维护即可；后续精读某篇具体公式/实验细节时，再按页码直接核对原文。

---

## 一、工作区已下载 14 份 PDF 全景清单与赛道归位

| 序号 | 本地文件名 | 简称 / 年份 / 出处 | 所属赛道 | 核心定位（在我们 T01 体系中干什么用？） |
| --- | --- | --- | --- | --- |
| 1 | [facade.pdf](file:///d:/project/zero_trust/paper/facade.pdf) | **`Facade`** (2026, Google) | 行为与上下文异常检测 | **工业极低误报标杆**：纯正常样本自监督对比学习，覆盖文档/SQL/HTTP/RPC 上下文 |
| 2 | [2026-f2171-paper.pdf](file:///d:/project/zero_trust/paper/2026-f2171-paper.pdf) | **`CAT`** (NDSS 2026) | 动态异构图信任评估 | **图算子与可解释底座**：一跳时间编码 + 双层注意力 + 上下文感知（支持节点/群组评估） |
| 3 | [2512.18483v1.pdf](file:///d:/project/zero_trust/paper/2512.18483v1.pdf) | **`Explicit-Implicit GCN-BiLSTM`** (arXiv:2512.18483 / IEEE TAI) | 行为与图结构检测 | **模型③最强同构基线**：显式规则图 + Gumbel-Softmax 隐式图 + Bi-LSTM，跑在 CERT r5.2/r6.2 |
| 4 | [ATHITD.pdf](file:///d:/project/zero_trust/paper/ATHITD.pdf) | **`ATHITD`** (Computers & Security 2025.10) | 时序异构图检测 | **替代 LAN 的时序异构图基线**：6 类实体 + 时间窗子图 + 注意力（CERT r4.2 & LANL） |
| 5 | [LAN_Learning_Adaptive_Neighbors_for_Real-Time_Insider_Threat_Detection.pdf](file:///d:/project/zero_trust/paper/LAN_Learning_Adaptive_Neighbors_for_Real-Time_Insider_Threat_Detection.pdf) | **`LAN`** (IEEE TIFS 2024) | 实时活动级检测 | **毫秒级实时推理基线**（0.52 ms/条，CERT r4.2/r5.2），作低时延参照与代码起步参考 |
| 6 | [2026-f375-paper.pdf](file:///d:/project/zero_trust/paper/2026-f375-paper.pdf) | **`Chimera`** (NDSS 2026) | 多智能体攻防仿真 | **Phase 2 进阶仿真与社工剧本**：证明 CERT 跨域暴跌至 ~0.46，提供 15 类 ATT&CK 剧本 |
| 7 | [RedChronos.pdf](file:///d:/project/zero_trust/paper/RedChronos.pdf) | **`RedChronos`** (arXiv:2503.02702) | LLM 审计日志分析 | **课题 3.4 旁路审计参考**：查询感知加权投票 + LLM 进化提示，减少 90% 人工日志复核 |
| 8 | [ETASR_17187.pdf](file:///d:/project/zero_trust/paper/ETASR_17187.pdf) | **`R-GNN`** (ETASR 2026) | 知识图谱 + 风险先验 | **可解释风险先验参考**：`RiskScore` 注入图谱（CERT r4.2），仅作背景/解释思路参考 |
| 9 | [2609.28170v1.pdf](file:///d:/project/zero_trust/paper/2609.28170v1.pdf) | **`SA-ZT`** (arXiv:2609.28170) | 工业/CPS 零信任控权 | **防误阻断停产理论支柱**：Safety Engine + Telemetry Broker，将物理限制后果作为策略输入 |
| 10 | [TSP_CMC_82704.pdf](file:///d:/project/zero_trust/paper/TSP_CMC_82704.pdf) | **`RaL-TTA`** (CMC 2026, 中科院4区) | 工业设备动态信任（模型②） | **模型②设备防漂移工程参考**：KS 漂移检测 + SafeBrake 门控（`Edge-IIoTset` / `X-IIoTID`），期刊档次一般仅作技术参考 |
| 11 | [SAGA.pdf](file:///d:/project/zero_trust/paper/SAGA.pdf) | **`SAGA`** (NDSS 2026) | AI Agent 中心化治理 | **Agent 身份与委托链支柱**：中心化 Provider + 一次性密钥（OTK）+ 密码学访问令牌 |
| 12 | [2505.23643v2.pdf](file:///d:/project/zero_trust/paper/2505.23643v2.pdf) | **`FIDES`** (Microsoft, arXiv:2505.23643) | AI Agent 信息流控制 | **标签驱动+Agent 融合王牌**：确定性污点传播（机密性+完整性标签）+ 选择性信息隐藏 |
| 13 | [2503.18813v2.pdf](file:///d:/project/zero_trust/paper/2503.18813v2.pdf) | **`CaMeL`** (Google/DeepMind/ETH, arXiv:2503.18813) | AI Agent 防提示注入 | **控制流与数据流硬隔离参考**：可信规划器 + 能力（Capability）追踪，AgentDojo 77% 可证明安全 |
| 14* | [Trust-Paradigm-Evolution-for-Agentic-Networks_CN.pdf](file:///d:/project/zero_trust/Trust-Paradigm-Evolution-for-Agentic-Networks_CN.pdf) | **`GSMA MAIC-Trust`** (GSMA 2026 白皮书) | 智能体网络信任架构 | **顶层概念与架构对齐（非常适合写项目报告/开题）**：多方信任、意图感知信任、跨域信任闭环 |

*(注：前 13 篇位于 `paper/` 目录，第 14 份为根目录新增的 GSMA 中文白皮书，合计 14 份本地 PDF。)*

---

## 二、分赛道深度剖析矩阵

### 赛道 A：内部威胁检测、动态异构图与低误报评估（支撑 T01 模型①/③/④/⑤）

| 论文 | 核心技术路线（读原文提取） | 评测数据集与核心指标 | 存在的局限（Gap） | 对 T01 架构的具体改造/复用点 |
| --- | --- | --- | --- | --- |
| **`Facade`** (2026) | **纯正常行为对比学习**：将事件上下文（User, Action, Document/SQL/HTTP/RPC）投影到统一嵌入空间，计算上下文异常分；无需恶意样本训练 | Google 内部大规模多模态企业遥测（FPR `< 0.01%`） | 闭源内部数据；仅输出告警分，无分类分级脱敏与实时阻断闭环 | **立意拔高**：将模型③/④的训练目标从“强依赖少量恶意标签二分类”升级为“正常基线对比 + 极低误阻断率” |
| **`CAT`** (NDSS 2026) | **一跳动态异构图 + 双层注意力**：余弦时间编码 + 加法消息构造 + 类型/节点双层注意力 + 上下文平均聚合；第 VI 节明确支持**节点级与群组级**评估 | Epinions / Ciao / CiaoDVD（冷启动 MRR +50.79%，抗投毒低 MDR） | 面向去中心化社交网络；无组织权限树、管理员制衡与分级策略执行 | **图算子复用**：将其 `u-i-c-i-u` 改造为工业 `主体-数据资产-三级上下文` 元路径；用双层注意力输出 Top-K 可解释证据 |
| **`Explicit-Implicit GCN-BiLSTM`** (2026) | **显隐双图 + 时序**：预定义规则建**显式图** + Gumbel-Softmax 特征相似度学**隐式图** → 双路 GCN + 注意力融合 → Bi-LSTM 判别 | **CERT r5.2 & r6.2**（r5.2 AUC 98.62%） | 离线后验（post-hoc）窗口检测；未接入终端安全状态、数据分级标签与动态控权 | **最强同构基线**：与我们图 $\mathcal{G}_t$ 的“黑边显式权限树 + 紫边隐式横向合谋”高度对应，直接作 CERT r5.2 主实验对比 |
| **`ATHITD`** (2025.10) | **时序异构图注意力**：将日志按时间窗切分为 6 类实体子图（User/PC/File/USB/Website/Process），聚合空间异构邻居与跨窗时序邻居 + Transformer 长程自注意力 | **CERT r4.2 & LANL**（F1 达 0.96 / 0.97） | 仅做**用户级离线分类**，不满足单次请求毫秒级拦截；CERT r4.2 把文件按后缀挂在 PC 下，缺共享数据资产语义 | **升级替换 `LAN`**：作为时序异构图对比基线；借鉴其“时间窗子图 + 跨窗状态演化”做后台异步更新缓存 |
| **`LAN`** (2024) | **活动级实时检测**：序列编码 + 自适应图结构学习（无先验边找跨序列邻居）+ 混合损失抗不平衡 | **CERT r4.2 & r5.2**（单条推理 **0.52 ms**） | 同构活动图，缺乏主体角色树、资产分级上下文与策略联动 | **保留做实时性基线**：证明单条请求毫秒级推理可行性，支撑 T01 双速架构前台推理预算 |
| **`Chimera`** (NDSS 2026) | **多智能体 LLM 仿真**：CAMEL/OWL 框架模拟 20 人企业、角色/MBTI/会议与 15 类 MITRE ATT&CK 攻击 | **ChimeraLog**（~250 亿条，6 模态）；证明 CERT 跨域 F1 暴跌至 ~0.46 | 非工业制造（无三级标签与倒班制），全量体积过大 | **Phase 2 进阶用**：暂不进 MVP，后期复用其表 III 社工提权剧本与工业定制仿真 |
| **`RedChronos`** (2025) | **LLM 语义日志分析**：查询感知加权投票 + LLM 变异遗传算法优化提示词 | **CERT r4.2 & r5.2** + 小红书 SOC 实战（人工复核降 ~90%） | LLM 推理延迟高，不能放在在线拦截路径 | **课题 3.4 旁路审计**：放在 T01 审计与证据链中心后台，辅助安全管理员复核复杂告警 |
| **`R-GNN`** (2026) | **领域先验知识图谱**：手工定义行为风险指标算出 `RiskScore` 注入图节点，再过 GNN 传播 | **CERT r4.2** | 期刊档次一般，方法较直观 | **可解释参考**：借鉴显式风险指标与图嵌入结合，避免纯黑盒打分 |

---

### 赛道 B：工业 / CPS 零信任设备评估与后果感知控权（支撑 T01 模型② & 决策降级）

| 论文 | 核心技术路线（读原文提取） | 评测场景 | 存在的局限（Gap） | 对 T01 架构的具体改造/复用点 |
| --- | --- | --- | --- | --- |
| **`SA-ZT`** (`2609.28170v1.pdf`, 2026) | **后果感知零信任（Safety-Aware Zero Trust）**：在 NIST ZTA 上扩展 **Safety Engine（安全引擎）** 与 **Telemetry Broker（遥测代理）**，将“限制可疑组件可能引发的物理后果”作为策略输入，联合残余网络风险与物理代价选择响应动作 | IoT / CPS 物理耦合场景 | 聚焦底层设备/遥测控制，未涉及上层企业员工组织权限树、三级数据分类分级与数据脱敏 | **直接解决课题痛点 3 & 约束 3**：为我们的“三级核心数据 `Fail-Close` vs 产线操作员一级只读监控优雅降级”提供顶层理论模型与论文公式支撑 |
| **`RaL-TTA`** (`TSP_CMC_82704.pdf`, *CMC* 2026, 中科院4区) | **风险感知轻量测试时自适应**：针对工业边缘跨协议/跨工况分布漂移，构建源域正常熵基线，用 **KS 漂移检测 + SafeBrake 风险门控 + AdaBN**（低风险批仅更新 192 个 BN 参数，高风险冻结防污染） | **`Edge-IIoTset`**（F1 0.9544, FPR 0.0410）+ **`X-IIoTID`**（跨 Modbus/MQTT/WebSocket） | 期刊档次一般（中科院4区，非CCF）；只管网络/设备流，未结合 OS 安全基线配置、EDR 告警及上层数据权限 | **仅作模型②工程参考（不作学术主标杆）**：借鉴其“Edge-IIoTset / X-IIoTID 跨协议设备防漂移”与“高风险冻结更新”思路 |

---

### 赛道 C：AI Agent 零信任治理、委托授权与防提示注入（支撑 V2.0“智能体员工”拓展）

| 论文 | 核心技术路线（读原文提取） | 评测基准 | 存在的局限（Gap） | 对 T01 架构的具体改造/复用点 |
| --- | --- | --- | --- | --- |
| **`SAGA`** (NDSS 2026) | **中心化治理 + 密码学派生令牌**：由中心实体 `Provider` 统一注册用户、Agent 策略与一次性密钥（OTK），Agent 间通信基于 OTK 派生共享密钥与受控访问令牌（Over TLS），实现用户级全生命周期监管与撤销 | 多 Agent 委托通信原型（对比 Google A2A 无策略强制的缺陷） | 侧重通用 Agent 间通信认证，未结合工业数据三级敏感标签、多源设备/行为信任评估 | **V2.0 中心化控制平面模板**：T01 引擎天然扮演 SAGA 的 `Provider`，统一纳管被测系统内“人类发起人 + Agent + Task”的令牌签发与级联撤销 |
| **`FIDES`** (Microsoft, 2025) | **基于信息流控制（IFC）的确定性规划器**：为每份数据绑定**机密性（Confidentiality）与完整性（Integrity）标签**并沿工具调用动态污点追踪；提出**选择性隐藏/揭示**原语阻止不可信数据污染高权操作 | **AgentDojo** | 静态信息流标签，未与外部动态分类分级升级事件及主体实时信任分联动 | **课题 3.3+3.4 黄金融合点**：直接把工业**一/二/三级敏感标签**映射为 FIDES 机密性标签，把外部工单/日志标记为低完整性不可信源，确定性拦截提示注入越权查三级数据！ |
| **`CaMeL`** (Google/DeepMind/ETH, 2025) | **控制流与数据流硬隔离 + Capability**：可信规划 LLM 仅基于用户查询先生成受限 Python 执行流；隔离 LLM 处理不可信外部文本；自定义解释器按 Capability 拦截越权外泄 | **AgentDojo**（77% 任务可证明安全完成，无防御基线 84%） | 需重构 Agent 运行时解释器，对存量业务系统改造成本较高 | **高权用户调用 Agent 的隔离参考**：当被测系统管理员/工程师调用 Agent 时，借鉴其“读不可信日志”与“调高权数据库工具”隔离原则 |
| **`GSMA MAIC-Trust`** (2026 白皮书) | **智能体网络三元信任框架**：提出**多方信任、意图感知信任（Intent-Aware）、跨域信任**，架构上分为**信任采集与评估层 + 策略决策层 + 策略执行层**闭环 | 运营商/自智网络 AI 智能体白皮书（非实证论文） | 偏宏观标准框架，无具体算法实现与数据集实验 | **项目报告/开题与架构叙事利器**：其三层架构与我们 **T01（采集评估+策略决策）+ T02 双层 PEP（策略执行）** 完全同构；“意图感知授权”直接对齐课题 3.4 任务级授权 |

---

## 三、下一步读完摘要后的讨论切入点（为你提前对齐节奏）

等你把这批论文的摘要和核心图过一遍后，建议我们按以下顺序高效推进：

1. **第一站（巩固 T01 主线，不引入 Agent）**：利用 `Facade`（低误报对比）+ `Explicit-Implicit GCN` / `ATHITD`（显隐动态异构图）+ `SA-ZT`（物理后果感知降级），把 **T01 五模型融合与 `CERT r5.2 + SPEDIA` MVP 实验设计** 彻底定稿；
2. **第二站（拓展 V2.0 智能体员工）**：结合 `SAGA`（中心化委托令牌）+ `FIDES`（工业分级标签信息流）+ `GSMA MAIC-Trust`（意图感知），把 **AI Agent 节点与委托边** 正式画进我们的动态异构图 $\mathcal{G}_t$，完成工业零信任 + AI Agent 的统一架构。
