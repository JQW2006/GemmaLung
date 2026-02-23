# GemmaLung 开源发布指南（Kaggle 合规 + 隐私安全）

本指南用于把当前项目整理成可公开仓库，同时满足 MedGemma Impact Challenge 的提交要求，并确保患者隐私数据不被公开。

## 1. 先锁定竞赛硬约束（提交前最终核对）

以下是你当前项目中已对齐的竞赛硬要求（请在 Kaggle 页面再核对一次）：

- 必须使用至少一个 HAI-DEF 模型（你已使用 `google/medgemma-1.5-4b-it`）
- 必须提交：
  - Kaggle Writeup（主入口）
  - 视频（<= 3 分钟）
  - 可复现代码仓库链接（公开）
- Writeup 建议 <= 3 页
- 只能提交一个主赛道条目，可再选一个特别奖赛道
- 截止时间（按你项目文档）：`2026-02-24 23:59 UTC`
  - 北京时间对应：`2026-02-25 07:59 (UTC+8)`

## 2. 开源时“绝不公开”的内容

以下内容必须保持私有，不能进入公开仓库：

- `data/` 下任何真实影像、mask、衍生特征、manifest（即使无姓名）
- `logs/` 下任何运行日志、聊天记录、评估输出
- 任何可回溯到内网/服务器的信息：
  - 绝对路径（如 `/staff/jiaqiwei/...`）
  - 内网地址、端口、主机名
- 任何密钥或凭证：
  - `HF_TOKEN`、API Key、Bearer Token、Cookie、临时凭证
- 内部协作文档（例如运维信息、私有计划、内部架构纪要）

## 3. 推荐公开仓库最小结构

```text
GemmaLung/
  backend/
  frontend/
  preprocess_pipeline/
  scripts/
  tests/
  docs/
    KAGGLE_WRITEUP.md
    VIDEO_GUIDE.md
    OPEN_SOURCE_RELEASE_GUIDE_ZH.md
  README.md
  requirements.txt
  LICENSE
```

## 4. 一键预检（发布前必须跑）

在仓库根目录执行：

```bash
bash scripts/oss_preflight_check.sh
```

该脚本会检查：

- 是否误跟踪 `data/`、`logs/`、内部文档、调试图片
- 是否误跟踪医学影像格式（`*.nii.gz` / `*.dcm` / `*.nrrd` 等）
- 是否出现疑似密钥
- 是否仍有本机绝对路径
- Kaggle 文档中的占位符链接是否已替换

## 5. 从 Git 跟踪中移除内部文件（保留本地）

如果你看到以下文件已被跟踪，执行：

```bash
git rm --cached AGENTS.md GEMMALUNG_CORE_DEV_PLAN_LOG.md GEMMALUNG_SYSTEM_DESIGN.md
```

说明：`--cached` 只从版本控制移除，不会删除你本地文件。

## 6. Kaggle 评分项对齐（写作与演示）

你的材料应显式映射 5 个评分维度：

- Effective use of HAI-DEF models（20%）：
  - 说明 MedGemma 在哪一环不可替代（多模态 + tool calling）
- Problem domain（15%）：
  - 明确用户是谁、痛点是什么、为什么 AI 合理
- Impact potential（15%）：
  - 给出量化收益估算（节省时间、吞吐、可及性）
- Product feasibility（20%）：
  - 系统架构、部署门槛、性能、失败模式与缓解策略
- Execution and communication（30%）：
  - 代码组织、可复现性、视频叙事完整性

## 7. 提交前 24 小时执行顺序（建议）

1. 跑 `scripts/oss_preflight_check.sh`，清零 ERROR。  
2. 更新 `docs/KAGGLE_WRITEUP.md`：补齐公开仓库链接和视频链接。  
3. 录制并导出 3 分钟内视频，保证与 writeup 叙事一致。  
4. 在干净环境按 `README` 从零启动（至少一次）。  
5. 提交 Kaggle Writeup，并完成一次“提交-撤回-再提交”演练。  
6. 在截止前至少 2 小时完成最终提交，避免网络/平台波动风险。  

## 8. 合规声明模板（可放 README 或 Writeup）

```text
This open-source repository does not include patient-level raw data,
derived medical images, or private logs. All clinical data used in our
research workflow remains in a restricted on-premise environment.
Only code, documentation, and reproducibility instructions are released.
```
