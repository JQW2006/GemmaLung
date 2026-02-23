# GemmaLung Quick Question 7 场景演示脚本

适用日期：2026-02-22  
目标：用于 Kaggle Writeup 与 3 分钟视频演示的标准流程。

## 场景1：Slice Analysis
- 用户提问：`Retrieve axial slice 100 and analyze cyst findings on this slice.`
- 前端动作：点击 `Slice Analysis`。
- 期望工具调用：`get_slice(plane='axial', index=100, view_mode='overlay', overlay_targets=['cyst'])`
- 期望回答要点：
  - 明确这是单层面结果，不外推全肺。
  - 给出本层 cyst 是否可见、像素占比（如可得）。
  - 建议结合全容积继续评估。
- 旁白建议（视频）：
  - “这里演示单切片快速定位，模型先调工具再回答，不做空口结论。”

## 场景2：Patient Overview
- 用户提问：`Give me a comprehensive overview of this patient's lung condition.`
- 前端动作：点击 `Patient Overview`。
- 期望工具调用：`get_case_overview()`
- 期望回答要点：
  - lung / cyst / nodules / airway / vessels / effusion 的体积与占比。
  - 指出最主要异常负担（通常是 cyst）。
  - 保留“辅助决策、非最终诊断”措辞。

## 场景3：Multi-view Analysis
- 用户提问：`Perform a comprehensive analysis of cyst findings across all views.`
- 前端动作：点击 `Multi-view Analysis`。
- 期望工具调用链：
  - `get_max_burden_slices(target='cyst')`
  - 自动三平面 `get_slice(...overlay...)`
- 期望回答要点：
  - axial/coronal/sagittal 各自峰值切片 index。
  - 每个平面的 cyst 体素数/像素占比。
  - 跨平面一致性总结。
- 审核红线：
  - 不允许出现 `Insert ... Here` 这类模板占位符。

## 场景4：Risk Assessment
- 用户提问：`What are the most concerning findings for this patient? Please provide follow-up recommendations.`
- 前端动作：点击 `Risk Assessment`。
- 期望工具调用：至少 `get_case_overview()`。
- 期望回答要点：
  - 先给风险排序依据（量化）。
  - 再给可执行随访建议（复查周期/补充检查方向）。
  - 说明适用边界与不确定性。

## 场景5：L/R Laterality
- 用户提问：`Compare cyst distribution between left and right lungs. Is there laterality?`
- 前端动作：点击 `L/R Laterality`。
- 期望工具调用：`get_laterality(target='cyst', metric='burden')`
- 期望回答要点：
  - left/right burden、比值、dominant side。
  - 用一句话给出是否存在偏侧性结论。

## 场景6：Lesion Details
- 用户提问：`List the top 5 largest cysts with their volume and location.`
- 前端动作：点击 `Lesion Details`。
- 期望工具调用：`get_lesion_instances(target='cyst', top_k=5)`
- 期望回答要点：
  - 前5病灶逐条列出：`volume_mm3 + centroid_xyz + bbox_xyz`。
  - 明确坐标系是 voxel 空间。
- 审核红线：
  - 不能只报体积，不报位置。

## 场景7：Multi-target Overlay
- 用户提问：`Show axial slice 150 with all lesion types overlaid and analyze the findings.`
- 前端动作：点击 `Multi-target Overlay`。
- 期望工具调用：
  - `get_slice(plane='axial', index=150, view_mode='overlay', overlay_targets=['cyst','lung_nodules','airway','lung_vessels','pleural_effusion'])`
- 期望回答要点：
  - 按颜色图例逐项说明（RED/YELLOW/CYAN/PURPLE/TEAL/GREEN）。
  - 若某目标在该切片体素为 0，应明确“该层未见”而不是“全肺无”。

## 演示录制建议（3分钟版）
- 0:00-0:20：项目定位 + 模型（MedGemma）+ 案例准备完成。
- 0:20-1:20：连演场景 1/3/7（突出“切片-多平面-多靶点”）。
- 1:20-2:10：场景 2/4（突出“量化总览 + 风险建议”）。
- 2:10-2:40：场景 5/6（突出“laterality + lesion级细节”）。
- 2:40-3:00：总结工程亮点（可复现、工具可追踪、对临床流程友好）。

## 提交材料可直接引用的质量检查语句
- “All quick-question responses are generated after explicit tool calls; no free-form answer is accepted without evidence retrieval.”
- “The multi-view and lesion-detail scenarios are validated against numeric outputs from tool traces.”
- “The frontend chat loop was hardened against avatar/render exceptions to avoid silent hangs during live demos.”
