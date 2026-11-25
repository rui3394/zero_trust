# 基于真实数据底牌的科研叙事重构与跨数据集对齐方案（CERT r5.2 + SPEDIA）

> [!NOTE]
> **核心原则**：本方案所有统计口径、图边语义与特征字段均**100% 源自工作区实测落盘数据**（`CERT r5.2` 核心表 ~585 MB + 99 恶意人真值 + `SPEDIA` 72,250 条真实演练日志），**彻底剔除作弊词特征与虚构字段**，确保既能“讲好顶会级的跨场景泛化故事”，又能直接交给工程师按图施工并对齐 [T01-零信任工业数据安全课题.md](file:///d:/project/zero_trust/T01-零信任工业数据安全课题.md) 验收指标。

---

## 一、双数据集真实底牌体检：实测统计与两个“反直觉王牌发现”

通过对已下载的 [cert_r52_eda.txt](file:///d:/project/zero_trust/datasets/cert_r52_eda.txt) 与 [eda_summary.txt](file:///d:/project/zero_trust/datasets/eda_summary.txt) 进行全量分块统计，我们挖出了远超论文摘要的真实规律与数据边界：

### 1.1 `CERT r5.2` 真实组织与行为结构（2,000 人 / 18 个月 / 99 名恶意用户）

- **天然契合工业企业的 5 层树状组织（`LDAP/2009-12.csv` → `2011-05.csv`）**：
  - 初期 `2,000` 名员工，期末在职 `1,762` 名（离职 `238` 名）；`1,999` 名员工匹配到直属上级（1 名顶层根节点），组织树最大深度 **5 层**（`depth 5` 占 1,704 人）；共有 `48` 个细粒度角色，且业务域划分极其清晰：
    - `2 - ResearchAndEngineering`（**732 人**）：含 `ElectricalEngineer`(85)、`TestEngineer`(41)、`MechanicalEngineer`(38)、`SystemsEngineer`(34)、`HardwareEngineer`(34)、`SoftwareQualityEngineer`(28)、`SoftwareEngineer`(20)、`MaterialsEngineer`(18)、`ChiefEngineer`(14) 等。
    - `3 - Manufacturing`（**396 人**）：全部 `300` 名 **`ProductionLineWorker`（产线操作员）** 均在该域下，另有 `MechanicalEngineer`(8)、`IndustrialEngineer`(4)、`QualityEngineer`(2) 等。
    - `1 - Adminstration`（**162 人**，注：原始数据拼写如此）：全部 `80` 名 **`ITAdmin`（系统管理员）** 100% 归属于此域下的 `6 - Security` 部门。
    - `5 - SalesAndMarketing`（**640 人**）：含 `3 - FieldService` 部门下的 `298` 名 **`Technician`** 与 `10` 名 **`FieldServiceEngineer`**（现场服务/运维角色）。
- **99 名恶意用户（`answers/insiders.csv`）与真实场景分布**：
  - **Scenario 1（29 人 / 486 条恶意事件）**：非工时登录 + U 盘外泄（含 `R&D` 10 人、`Manufacturing` 7 人、`Sales` 10 人、`NA` 2 人）。
  - **Scenario 2（30 人 / 6,477 条恶意事件）**：跳槽窃密（涵盖 `ProductionLineWorker` 6 人、`Technician` 5 人、`ITAdmin` 2 人等）。
  - **Scenario 3（10 人 / 184 条恶意事件）**：**100%（10/10）全为 `ITAdmin`**，共发生 `25` 次登录其直属主管专属终端（`sup_pc`）植入键盘记录器与冒用发信的恶意行为。
  - **Scenario 4（30 人 / 3,181 条恶意事件）**：长期跨机盗窃敏感文档（含 `R&D` 10 人、`Manufacturing` 7 人、`Sales` 8 人、`Adminstration` 4 人、`Finance` 1 人，覆盖 `ProductionLineWorker` 6 人、`TestEngineer` 3 人、`Technician` 2 人、`ChiefEngineer/Director/Manager/Supervisor` 等）。

> [!IMPORTANT]
> **实测挖出的两个“反直觉王牌发现”（直接奠定我们论文立意！）**：
> 1. **“跨机登录 ≠ 恶意攻击”的现实困境**：从 `logon.csv`（1,810,070 行）推断全厂 `2,004` 台主机归属（非管理员占比 ≥ 60% 判定 `1,920` 台专属主机、`4` 台共享机、`80` 台管理员专用机）后实测发现——**正常 `ITAdmin` 合法产生的“登录他人专属 PC”高达 `69,786` 次（其中跨业务域 `66,766` 次）**；而普通正常员工在本人专属机登录 `816,783` 次，跨机登录仅 `1,984` 次（0.24%）。与此同时，`Scenario 3` 管理员恶意跨机精准打向直属主管 PC，`Scenario 4` 员工产生 `393` 次跨他人专属机登录（`272` 次跨业务域）。**结论：静态死规则一刀切拦截跨机登录会把正常运维彻底干瘫，必须用“角色权限上下文 + 行为序列 + 工时/目标关联”动态信任评估区分“正常运维巡检”与“恶意横向越权”！**
> 2. **“触碰敏感/诱饵文件 ≠ 恶意窃密”的误报黑洞**：在 `file.csv`（887,621 行）中，`Activity` 仅包含 `File Open`（483,655）和 `File Write`（403,966）。所有 `C:\` 路径操作（`81,819` 条，100% 为 `to_removable=False, from_removable=False`）**全数命中 `decoy_file.csv`（11,821 个诱饵文件）**——但其中 **正常员工误触/日常打开高达 `78,046` 次，恶意内部人命中仅 `3,773` 次**（S1: 69, S2: 1,616, S3: 137, S4: 1,951）！而另外 `805,802` 条操作全发生在可移动介质 `R:\` 上（读 `401,836` vs 写 `403,966`）。**结论：单靠“敏感/诱饵文件命中告警”误报率高达 95%+，必须结合操作类型（Open vs Write）、工时偏离、设备挂载与跨主体图结构做多源联合判定！**

### 1.2 `SPEDIA` 真实双模态结构与跨域互补性（72,250 行 × 22 列）

- **时间与主机分域**：涵盖 `2025-03-06` 至 `2025-03-30`，原生划分为三大网络信任域主机角色：内部敏感服务器 **`servidor-interno`**（19,435 条）、可访问普通业务主机 **`host-accesible`**（45,803 条）、攻击源节点 **`atacante`**（6,955 条）。
- **天然填补 CERT 终端/命令盲区**：`51,631` 条来自 `cert` 解码器（复刻 CERT 风格的 `email / http / file / device`）；另外 **`20,619` 条是真实 Linux 红蓝演练采集的 Wazuh 终端安全遥测**：
  - `auditd`（10,114 条）：真实进程命令行调用（如 `nc` 3,324 条、`head` 1,888、`cat` 1,309、`systemctl` 734、`find` 354、`chmod` 282、`john` 185、`ssh` 169、`ftp` 116）；
  - `pam`（5,399 条）：真实系统认证流（含 `Login` 3,031、`Logoff` 2,038、`Login Failed` 329、`Multiple failed logins` 1）；
  - `syscheck_*`（4,739 条）：文件完整性篡改监测（`File modified` 3,132、`File added` 895、`File deleted` 712），带真实敏感文件 `Path`（如 `/var/www/html/auth.db`、`/etc/vsftpd.conf`、`/etc/apache2/sites-available/000-default.conf`、`/home/*/flag.txt`）与前后字节数变化 `Size_before / Size_after`；
  - `Level`（3.0–12.0 Wazuh 告警等级，其中 `Level >= 7.0` 占 8,949 条）。

### 1.3 必须坦诚的数据诚实性边界（研究严谨性防线）

- **边界 1（`CERT r5.2` 缺失常规本地 `C:\` 只读与完整邮件图）**：因 `D:` 盘仅余 ~40 GB 且 `r5.2 file.csv` 本身只记录 `R:\` 移动存储读写与 `C:\` 诱饵文件访问（未下 `28.75 GB http.csv` 与 `8.98 GB email.csv`），故 `CERT` 阶段以 `logon + device + file(R:\ & decoy C:\) + LDAP` 为主干，正常本地读取特征与真实主机命令行/文件完整性遥测由 `SPEDIA` 补齐。
- **边界 2（`SPEDIA` 无现成 `label` 列）**：`logs_SPEDIA.csv` 按 `_simulation`（30,709 条仿真背景）与演练主机哈希 `<hash>`（41,541 条，含 `atacante` 与演练期间真实攻击者操作）及 Wazuh `Level` 区分风险。因此在 `SPEDIA` 验证中明确采用**双口径评测协议**（高确定性子集：`atacante` / `Level >= 7` 高危命令与篡改 vs `_simulation` 正常基线；以及全量演练窗口检测）。

---

## 二、讲好我们的核心科研故事：为什么必须“真升维 + 跨数据集泛化”？

对照我们精读的 [2512.18483v1.pdf](file:///d:/project/zero_trust/paper/2512.18483v1.pdf)（Explicit-Implicit GCN-BiLSTM）、[facade.pdf](file:///d:/project/zero_trust/paper/facade.pdf)（Google Facade）和 [2609.28170v1.pdf](file:///d:/project/zero_trust/paper/2609.28170v1.pdf)（SA-ZT），把**故事主线、论文定位与项目验收**凝练成一句话：

> **核心命题**：*如何摆脱传统内部威胁检测“靠作弊关键词、偷看未来离线完形、高误报阻断正常运维且无法跨域迁移”的困境，构建面向工业分级数据安全、具备跨域泛化能力的实时零信任动态评估与双层控权引擎？*

### 三大直击软肋的差异化立意（拒绝“假换皮”）

1. **去作弊词、去未来泄露的跨数据集统一表征与双层动态异构图**：
   - 现有方法（如 `2512.18483v1`）硬编码 `Wikileaks/Dropbox/key-logging` 且用 `<MASK> + Bi-LSTM` 偷看未来动作，既不能用于在线网关拦截，离开 CERT 就失效；
   - 我们彻底剥离数据集专属作弊词，设计**跨平台通用零信任语义 Schema**，并构建**“宏观主体-专属终端-分级资产上下文动态异构图 $\mathcal{G}_t$ + 微观因果活动双图”**，使同一套模型无需重改结构即可在 `CERT r5.2` 与 `SPEDIA` 之间迁移。
2. **面向工业极低误报（Low-FPR）的正常基线对比与角色上下文感知**：
   - 正如实测发现：正常 `ITAdmin` 跨机 69,786 次、正常员工误触诱饵 78,046 次，`2512.18483v1` 自身 `5%–9%` 的高误报率在工业现场完全不可用；
   - 借鉴 `Facade` 纯正常对比思想与 `CAT` 一跳上下文注意力，将评估视角从“单点动作异常”升级为“**角色基线（如管理员 vs 产线操作员）× 资产分级上下文 × 多源行为序列**”，重点拉高 **`FPR ≤ 0.5% / 1%` 极低误报区间下的恶意检出率（Recall）**。
3. **分级标签驱动 + `SA-ZT` 物理后果感知的双层 PEP 闭环**：
   - 将图与行为评估结果输出为五维独立可信度与置信度 $\langle S_m, C_m \rangle$，经硬门控防高分抵消后接入双层执行端：**外层 T02 硬件网关**保低时延转发与高危断链强踢，**内层数据代理**实施字段脱敏与防落空降级，并基于 `SA-ZT` 对产线核心监控做防误停产保护。

### 对标 `2512.18483v1` / `ATHITD` / `LAN` 的四维打靶实验规划

1. **实验 1（去作弊词 + 纯实时因果对比）**：剥离 `Wikileaks/Dropbox/key-logging` 并强制单向因果滑窗（禁看 $a_{t+1}$），与 `2512.18483v1`、`ATHITD`、`LAN` 在 `CERT r5.2` 全场景（2010 训 / 2011 测）公平对决。
2. **实验 2（工业低误报极限对比）**：对比 `Recall @ FPR = 0.1% / 0.5% / 1%` 以及 **正常 `ITAdmin` 跨机与误触诱饵文件上的误阻断率**。
3. **实验 3（跨数据集泛化与冷启动验证）**：验证在 `CERT r5.2` 上学到的通用零信任评估器直接迁移（Zero-shot / Few-shot）到 `SPEDIA` 上的检测保持率，以及针对训练期未见过的新员工（Unseen Users）的冷启动表现。
4. **实验 4（端到端零信任闭环与 `SA-ZT` 降级验证）**：测试单次请求推理时延（ms）、外部标签由 $c_2 \to c_1$ 动态升级后的缓存失效撤销时延，以及仅外层网关（形态一）vs 双层 PEP（形态二）下的防保护落空与误停产指标。

---

## 三、跨数据集统一 Schema 对齐规范（`CERT r5.2` ↔ `SPEDIA` 零作弊词映射）

为了让工程师**只需编写一套统一的图构建与特征提取代码**就能同时吃进 `CERT r5.2` 和 `SPEDIA`，将两者的异构原始表统一映射为如下 **12 个通用规范事件字段 + 6 个图派生上下文特征**：

| 统一规范字段（Canonical Field） | 数据类型 | `CERT r5.2` 真实映射口径 | `SPEDIA (logs_SPEDIA.csv)` 真实映射口径 |
| --- | --- | --- | --- |
| `timestamp` | datetime | `date`（`MM/DD/YYYY HH:MM:SS`） | `Timestamp`（ISO 时间戳） |
| `subject_id` | str | `user`（如 `ACA1126`） | `User`（空值按进程归属或 `agent_uid` 补齐） |
| `subject_role_tier` | enum | 由 `LDAP role` 映射：`ITAdmin`/`Sup`/`Engineer`/`LineWorker`/`FieldOps` | 由 `User` & 主机上下文映射：`root(Admin)`/`ubuntu(Ops)`/业务员工（`irene`/`camilo`/`olaya`/`humberto`） |
| `subject_domain` | enum | `LDAP functional_unit`（研发/生产/运维/管理/销售） | 由主机业务分区推断（内部服务器域/可访问应用域/外部源） |
| `host_id` | str | `pc`（如 `PC-1737`） | 剥离泄露标签后的规范主机拓扑标识（仅区分主机实例，**严禁喂入 `atacante` 字样**） |
| `is_own_host` | bool | `pc == dedicated_owner_pc[user]`（由历史主登录推断） | 当前用户在该主机历史常规活跃占比是否为主属主 |
| `asset_id` | str | 由 `(所属域 + 文件后缀 + decoy_flag)` 聚类的共享逻辑资产 $d_1 \sim d_K$ | 由 `(Path 目录前缀 / Url 站点域 / 邮件目标域)` 聚类的逻辑资产 $d_j$ |
| `asset_sensitivity` | enum(1–3) | $c_1$（三级：`R&D` 核心文档 + `decoy_file`）/ $c_2$（二级：`Manufacturing`）/ $c_3$（一级：运维公共） | $c_1$（三级：`/etc/*` 关键配置、`/var/www/html/auth.db`、`/home/*/flag.txt`）/ $c_2$（二级：业务文档与内部应用）/ $c_3$（一级：普通外部浏览与系统常规态） |
| `action_canonical` | enum(8类) | 统一 8 类契约（见 `schema.py::ActionCanonical`）：`Logon` / `Logoff` / `Login_Fail` / `File_Read` (`File Open`) / `File_Write` (`File Write`) / `Cmd_Exec` / `Net_Access` / `Device_Event`（`Device_Conn`/`Device_Disc` 归入 `Device_Event`，挂载态由派生列 `usb_mounted` 跟踪） | 同左 8 类契约：`Logon`/`Logoff`/`Login_Fail`、`File_Read` (`File accessed`)、`File_Write` (`File modified/added/deleted`)、`Cmd_Exec`、`Net_Access` (`URL/Email`)、`Device_Event` |
| `exfil_channel_flag` | bool | `to_removable_media == True` | `Command in {nc, scp, ftp}` 或 `Email` 外部收件人/`Attachments > 0` |
| `device_alert_level` | float(0–1) | 基础特征由 `device.csv` USB 状态 + 异常 `.exe` 映射（模型②独立用 `TON_IoT`） | **原生支持**：由 Wazuh `Level`（3.0–12.0）与 `Login Failed` 频率平滑归一化 |
| `cross_domain_flag` | bool | `subject_domain != target_host_or_asset_domain` | 外部/普通主机用户访问 `servidor-interno` 或敏感系统目录 |

> [!CAUTION]
> **必须严格剔除的“作弊特征与标签泄露红线”**：
> 1. **禁止使用的作弊关键词**：`CERT` 中的 `Wikileaks.org`、`Dropbox.com`、`jobhuntersbible`、`Key-logging`、`key log`、`Jobs` 旗标词（仅在消融实验对照组中作为基线复现开关使用，主模型一律禁用）。
> 2. **禁止泄露的 `SPEDIA` 元数据**：`Agent_name` 里的 `atacante_*`、`_simulation` 后缀以及原生 `Wazuh Level >= 7` 告警结论本身**绝不可直接作为模型③行为预测的输入特征**——它们只能作为评测真值或独立设备/告警通道（模型②）的输入，防止“拿答案当特征”的 Data Leakage！

---

## 四、真实数据驱动的动态异构图与 T01 端到端数据流转施工图

### 4.1 实测对齐版被测系统动态异构图 $\mathcal{G}_t$（V1.1）

![实测对齐 CERT r5.2 与 SPEDIA 的被测工业系统动态异构图](industrial_zt_heterogeneous_graph.png)

### 4.2 真实数据驱动的 T01 端到端流水线施工图（零虚构字段）

```mermaid
flowchart LR
    subgraph RAW["真实数据源 (双数据集验证 + 独立基准)"]
        direction TB
        D_CERT["CERT r5.2 核心表 - LDAP/logon/device/file/decoy"]
        D_SPED["SPEDIA logs_SPEDIA.csv - cert流 + auditd/pam/syscheck"]
        D_DEV["TON_IoT & Amazon/ABAC - 模型2/模型4独立单测基准"]
    end

    subgraph ADAPT["统一去作弊词适配层 (Python Streaming Pipeline)"]
        direction TB
        CAN["规范事件适配器 - 对齐12个通用字段 (禁用Wikileaks/atacante泄露)"]
        TAG["资产聚类与动态分级台账 - c1三级/c2二级/c3一级 + 注入动态升级事件"]
        CAN --> TAG
    end

    subgraph GRAPH["双速图更新引擎 (T01 核心底座)"]
        direction TB
        MAC["宏观异构图缓存 (分钟级) - LDAP树/1920专属机/共享资产/跨机关联"]
        MIC["微观因果双图滑窗 (毫秒级) - 单向时序显式图 + Gumbel-Softmax隐式图"]
    end

    subgraph MODELS["T01 五维独立评估模型群 (统一输出 S_m, C_m)"]
        direction TB
        M1["M1 主体身份: 认证失败 + 凭据声誉"]
        M2["M2 设备可信: USB/Wazuh Level/TON_IoT基线"]
        M3["M3 访问行为: 因果DualGCN + Facade正常对比"]
        M4["M4 敏感匹配: CAT元路径 + 角色x分级矩阵"]
        M5["M5 环境上下文: 角色分班时序熵 + 跨机异常"]
    end

    subgraph CTRL["融合决策 + SA-ZT 双层Mock PEP闭环"]
        direction TB
        FUS["硬门控(禁管理员越权/凭据失效) + 时效置信度融合"]
        POL["SA-ZT 后果感知OPA策略: 三级Fail-Close / 产线低风险防停产"]
        PEP["Mock双层PEP: 外层T02强踢/TTL + 内层数据代理脱敏/限导出 + 回执"]
        FUS --> POL --> PEP
    end

    D_CERT & D_SPED --> CAN
    D_DEV --> M2 & M4
    TAG --> MAC & MIC
    MAC & MIC --> M1 & M2 & M3 & M4 & M5
    M1 & M2 & M3 & M4 & M5 --> FUS
    PEP -.->|"执行回执 + 标签升级缓存主动失效"| TAG
```

---

## 五、给工程师的落地执行与防泄露红线清单

1. **严禁随机打乱切分（Strict Temporal & Cold-Start Split）**：
   - `CERT r5.2` 训练与验证集严格取 **2010 年全年事件**，测试集取 **2011 年 1–5 月事件**（避免未来行为泄露到历史窗口）；同时单独划出 10% 未在训练期出现过的员工，构造 `Unseen Users` 冷启动评测集。
   - **专属主机归属表只用训练集（2010 年）统计**：`dedicated_owner[pc]` 必须只根据 2010 年正常登录频次推断，绝不能偷用 2011 年测试集统计！
2. **明确分离 `CERT` 与 `SPEDIA` 的对比实验边界**：
   - **主实验（`CERT r5.2`）**：复现 `2512.18483v1` 原版、去作弊词因果版 `2512.18483v1`、`ATHITD`、`LAN` 与我们的方法，重点报告 **`AUC`、`F1`、`Recall @ FPR ∈ {0.1%, 0.5%, 1%}`** 以及 **正常 `ITAdmin` 跨机/误触诱饵的误阻断率**。
   - **跨域迁移实验（`CERT r5.2 → SPEDIA`）**：在 `CERT r5.2`（通用 12 字段）上训练行为与图评估器，直接迁移至 `SPEDIA` 评测高危命令（`nc/john/ssh/ftp`）与关键文件篡改（`/etc/*`, `auth.db`）的识别能力与误报控制；再做少量目标域微调（Few-shot）观察适应提升。
3. **下一步衔接（V2.0 AI Agent 拓展预留）**：
   - 待工程师基于上述规范跑通 V1.0 最小闭环与双数据集验证后，即可在已对齐的 $\mathcal{G}_t$ 图谱中引入 `AI Agent` 节点与 `SAGA / FIDES` 信息流委托边，升级至 V2.0。
