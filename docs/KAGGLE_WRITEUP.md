# GemmaLung: AI-Powered Interactive Lung CT Analysis Platform

### Project name
GemmaLung — An AI-Powered Interactive Lung CT Analysis Platform

### Your team
- **Qiwei Jia** (Kaggle: jiaqiweiJQW)
  Undergraduate student in Computer Science at the University of Science and Technology of China (USTC).

---

### Problem statement

A pulmonary CT scan contains 200–500 axial slices. For every case, the radiologist must mentally reconstruct 3D anatomy from 2D images, scroll back and forth to locate lesions, and manually measure each finding before writing a report. A single complex case — such as diffuse cystic lung disease, where hundreds of tiny cysts scatter across both lungs — can consume 15–30 minutes of focused attention. Multiply that by 50 cases per day, and over **8 hours** of specialist time goes to mechanical retrieval and measurement rather than clinical reasoning.

Today's tools force a painful trade-off. Desktop viewers like **ITK-SNAP** give rich 3D visualization and manual annotation, but every measurement and observation rests entirely on the clinician — there is no AI to help. Conversely, AI-based CAD systems generate automated detections, yet deliver results as static, take-it-or-leave-it reports. The clinician cannot explore, question, or drill into the AI's findings interactively. **No existing tool combines spatial 3D exploration with an AI that a clinician can converse with.**

GemmaLung closes this gap. Think of it as an **intelligent, conversational ITK-SNAP** — a web platform where the clinician sees the full 3D lesion landscape at a glance, clicks any region of interest to instantly get linked tri-planar slices, and asks an AI assistant to quantify, compare, or interpret findings in natural language. The AI does not replace judgment; it **eliminates tedious retrieval work**:

- *"Show me the slice with the highest cyst burden"* — the agent finds it in seconds, overlays color-coded masks, and describes what it sees.
- *"Compare left vs. right lung involvement"* — quantitative laterality analysis is returned instantly instead of manually counting on two sides.
- *"Give me a comprehensive multi-view analysis"* — the agent autonomously chains 3 tools to find the most-affected slice in each plane, retrieve overlay images, and synthesize a structured report.

**Who benefits:** Radiologists, pulmonologists, and thoracic surgeons — especially in under-resourced settings where specialist availability is limited.

**Impact potential:** Replacing manual slice scrolling with 3D click-to-locate, and manual measurement with AI-driven quantification, can reduce per-case review from 15–30 min to under 5 min. For a department handling 50 lung CTs/day, this recovers ~8 radiologist-hours daily — equivalent to hiring an additional specialist.

---

### Overall solution

**Input & Preprocessing.** GemmaLung accepts **3D volumetric CT scans** (NIfTI format) as input. Each scan is preprocessed through an automated segmentation pipeline that produces voxel-level masks for 6 structures: lung parenchyma, cysts, nodules, airways, lung vessels, and pleural effusion. The pipeline combines [**TotalSegmentator**](https://github.com/wasserth/TotalSegmentator) (Wasserthal et al., 2023) for general thoracic structures (lung lobes, trachea, vessels, pleural effusion) with a **custom-trained nnU-Net v2 model** for cystic lesion segmentation. Masks are merged into a unified multi-label volume that drives both visualization and quantitative analysis.

**Pillar 1 — Interactive 3D Visualization with Linked Slice Navigation.**
A browser-based WebGL viewer renders segmentation masks as interactive 3D meshes. Clinicians select rendering combos (e.g., "Lung + Cyst", "Overview (All)"), rotate/zoom/pan freely, and **double-click any point** on the 3D surface to generate linked tri-planar slices at that exact anatomical location. This replaces the traditional scroll-and-search workflow with a see-first-then-drill-in paradigm that matches how radiologists actually think.

**Pillar 2 — MedGemma-Powered AI Diagnostic Agent.**
Google **MedGemma 1.5 4B** serves as a conversational agent with 5 composable tools. The agent autonomously decides which tools to invoke and chains multi-step workflows — e.g., identifying the most-affected slice, retrieving tri-planar overlays, and synthesizing a structured analysis. Critically, MedGemma **directly views CT overlay images** with color-coded masks (not just metadata), producing image-grounded clinical analysis. Its combined medical text + image pre-training uniquely qualifies it: general VLMs lack medical knowledge; text-only medical LLMs cannot interpret images.

---

### Technical details

**System Architecture (multi-service, multi-GPU):**

| Service | Stack | Hardware |
|---------|-------|----------|
| Frontend | Streamlit (dual-panel: 3D WebGL + chat) | CPU |
| Backend | FastAPI (agent controller, tools, mesh engine) | CPU |
| MedGemma Server | vLLM, OpenAI-compatible API | 1× A100 80GB (~74 GB VRAM) |
| Segmentation Pipeline | TotalSegmentator + nnU-Net v2 | 1× A100 (offline preprocessing) |

The segmentation pipeline runs as an **offline preprocessing step** on a dedicated GPU, producing all masks before the interactive session. The three runtime services communicate via REST APIs and can be scaled independently (e.g., multiple frontends sharing one model server).

**Agent Design:**
- Tool-calling loop with auto-chaining — no hardcoded intent router; the model decides the plan
- 5 generic tools: `get_case_overview`, `get_slice`, `get_max_burden_slices`, `get_lesion_instances`, `get_laterality`
- Multimodal input: CT overlay images + color legend → image-grounded analysis
- 7 validated clinical scenarios: targeted slice analysis, patient overview, multi-view comprehensive analysis, risk assessment, left-right laterality, individual lesion details, multi-target overlay

**3D Visualization Pipeline:**
- Segmentation masks → marching cubes → 3D mesh → WebGL browser rendering
- Click-to-locate: ray-cast intersection → voxel coordinate → linked tri-planar slice extraction
- Zero client installation; runs in any modern browser

**Performance (tested on 217 cases, 2 clinical centers — USTC: 140, XiangYa: 77):**

| Metric | Value |
|--------|-------|
| Agent response (single tool) | 5–8 sec |
| Agent response (3-tool chain) | 15–20 sec |
| WebGL mesh generation | < 3 sec per combo |
| Click-to-locate slice extraction | < 1 sec |
| MedGemma VRAM usage | ~74 GB (bfloat16, A100 80GB) |
| Concurrent users | Supported (stateless REST API) |

**Deployment & Practical Considerations:**
- **Privacy-first**: All processing runs on-premise; no patient data leaves the facility.
- **Hardware requirement**: One A100 (or equivalent ≥ 80 GB) for model serving; segmentation preprocessing can reuse the same GPU offline or run on a separate card. The 4B model size is a deliberate choice — large enough for medical multimodal reasoning, small enough for single-GPU deployment in hospital research computing environments.
- **Clinical workflow integration**: Web-based access requires zero client installation. Cases are preprocessed once and cached, so interactive sessions start instantly. The system is designed for real clinical use — not benchmarking — with natural language interaction that adapts to each clinician's questions.

---

### Links
- **Code**: https://github.com/JQW2006/GemmaLung
- **Video Demo**: will be added before final Kaggle submission (<= 3 minutes)
