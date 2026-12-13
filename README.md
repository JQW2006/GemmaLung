# GemmaLung · Interactive lung CT explorer

**Double-click a point on a 3D lung model to locate it in three CT planes. Ask MedGemma to compare measurements, then inspect the slices behind its answer.**

[Project write-up](docs/KAGGLE_WRITEUP.md) · [Seven demo questions](docs/QUICK_QUESTION_DEMO_SCRIPT.md) · [Quick start](#quick-start) · [Tool reference](#tool-design)

[![MedGemma](https://img.shields.io/badge/Model-MedGemma%201.5%204B-blue)](https://huggingface.co/google/medgemma-1.5-4b-it)
[![License](https://img.shields.io/badge/License-Apache%202.0-green)](LICENSE)
[![Kaggle](https://img.shields.io/badge/Competition-MedGemma%20Impact%20Challenge-orange)](https://www.kaggle.com/competitions/med-gemma-impact-challenge)

This research prototype combines a WebGL viewer, a Streamlit interface and a FastAPI backend. The repository contains code and documentation only. Bring your own de-identified cases and segmentation masks. The outputs are for research and require independent review.

## Explore a case

| In the viewer | What to inspect |
| --- | --- |
| Select a structure | Show the lungs together with cysts, nodules, airways, vessels or pleural effusion. Rotate the mesh to inspect the spatial distribution. |
| Double-click the mesh | Compare axial, coronal and sagittal slices at the same location. |
| Ask “How does cyst burden differ between the left and right lungs?” | Inspect the measurements returned by `get_laterality` alongside the model’s summary. |
| Ask for the five largest cysts | Check volumes and coordinates returned by `get_lesion_instances`. |

The [WebGL viewer](frontend/ui_components/webgl_viewer.py) handles interaction. The [agent controller](backend/agent/controller.py) selects from five [imaging tools](backend/services/evidence_tool_service.py) and passes results back to MedGemma.

## Example questions and tasks

The [demo script](docs/QUICK_QUESTION_DEMO_SCRIPT.md) covers seven scenarios.

| # | Scenario | What It Does |
|---|----------|--------------|
| 1 | **Targeted Slice Analysis** | Retrieve a specific CT slice with overlay, analyze visible lesions |
| 2 | **Patient Overview** | Quantitative summary of all segmented structures with clinical impression |
| 3 | **Multi-view Comprehensive Analysis** | Auto-find max-burden slices, retrieve 3-plane overlay images, synthesize findings |
| 4 | **Risk Assessment** | Identify most concerning findings, provide follow-up recommendations |
| 5 | **Left-Right Laterality** | Quantitative comparison of lesion burden between left and right lungs |
| 6 | **Individual Lesion Details** | Top-K largest lesions with volume, centroid, and bounding box |
| 7 | **Multi-Target Overlay** | Simultaneously visualize multiple lesion types on a single slice |

## Architecture

```
┌──────────────────────────────────────────────────────────────┐
│  Streamlit Frontend                                          │
│  ┌────────────────────┐  ┌────────────────────────────────┐  │
│  │ Case_Viewer        │  │ Diagnosis Chat                 │  │   
│  │  - 3D WebGL Viewer │  │  - Natural language input      │  │
│  │  - Combo Selector  │  │  - Quick question buttons      │  │
│  │  - Key Slices      │  │  - Overlay image display       │  │
│  │  - Quant. Metrics  │  │  - Markdown-rendered answers   │  │
│  └────────────────────┘  └────────────────────────────────┘  │
└──────────────────────────────┬───────────────────────────────┘
                               │ REST API
┌──────────────────────────────▼───────────────────────────────┐
│  FastAPI Backend                                             │
│  ┌──────────────────────────────────────────────────────┐    │
│  │ AgentController (tool-calling loop, auto-chaining)    │    │
│  ├──────────────────────────────────────────────────────┤    │
│  │ EvidenceToolService                                   │    │
│  │  5 tools: overview, slice, max_burden, instances,     │    │
│  │           laterality                                  │    │
│  ├──────────────────────────────────────────────────────┤    │
│  │ WebGL Mesh Service (mask → 3D mesh → browser)         │    │
│  └──────────────────────────────────────────────────────┘    │
└──────────────────────────────┬───────────────────────────────┘
                               │ OpenAI-compatible API
┌──────────────────────────────▼───────────────────────────────┐
│  vLLM Server (GPU)                                           │
│  google/medgemma-1.5-4b-it  (multimodal: text + images)     │
└──────────────────────────────────────────────────────────────┘
```

## Quick Start

### Prerequisites

- Python 3.10+
- NVIDIA GPU with >=40GB VRAM (A100 80GB recommended)
- Hugging Face access token with MedGemma access

### 1. Install Dependencies

```bash
pip install -r requirements.txt
```

### 2. Deploy MedGemma via vLLM

```bash
export HF_TOKEN=your_huggingface_token
CUDA_VISIBLE_DEVICES=0 python -m vllm.entrypoints.openai.api_server \
    --model google/medgemma-1.5-4b-it \
    --dtype bfloat16 \
    --max-model-len 8192 \
    --port 8000 \
    --trust-remote-code
```

### 3. Start Backend

```bash
python -m uvicorn backend.main:app --host 0.0.0.0 --port 8100
```

### 4. Start Frontend

```bash
streamlit run frontend/app.py --server.port 8501 --server.headless true
```

### 5. Open Browser

Navigate to `http://localhost:8501`, select a case from Case Setup, and enter Diagnosis Chat.

## Project Structure

```
GemmaLung/
├── backend/
│   ├── agent/                     # MedGemma agent runtime
│   │   ├── controller.py          # Tool-calling loop + auto-chain + system prompt
│   │   ├── llm_client.py          # OpenAI-compatible multimodal LLM client
│   │   ├── tool_registry.py       # 5 tool definitions
│   │   └── tool_executor.py       # Tool execution + trace collection
│   ├── api/v1/routes/             # REST API endpoints
│   ├── services/
│   │   ├── evidence_tool_service.py  # Imaging tool implementations
│   │   ├── metrics_compute.py     # Quantitative metrics engine
│   │   └── webgl_mesh_service.py  # 3D mesh generation for WebGL
│   ├── core/config.py
│   └── schemas/
├── frontend/
│   ├── app.py                     # Streamlit entry point
│   ├── pages/
│   │   └── diagnosis_chat.py      # Main diagnosis interface
│   └── ui_components/
│       └── webgl_viewer.py        # 3D WebGL viewer component
├── preprocess_pipeline/           # CT segmentation pipeline
├── data/cases/                    # Case data (gitignored)
├── docs/                          # Writeup and video guide
├── requirements.txt
├── LICENSE
└── README.md
```

## Preparing a public release

- This public repository should contain **code + docs only**. Do **not** publish patient-level data, derived medical images, or runtime logs.
- Run the preflight check before publishing:

```bash
bash scripts/oss_preflight_check.sh
```

- [Detailed release checklist in Chinese](docs/OPEN_SOURCE_RELEASE_GUIDE_ZH.md)

## Tool Design

MedGemma can combine these five tools in a single conversation.

| Tool | Purpose |
|------|---------|
| `get_case_overview` | Patient metadata + quantitative metrics for all structures |
| `get_slice` | Extract CT slice — raw or with color-coded segmentation overlay |
| `get_max_burden_slices` | Find the most-affected slice index for each anatomical plane |
| `get_lesion_instances` | Connected-component analysis — individual lesion measurements |
| `get_laterality` | Left vs. right lung quantitative comparison |

## Model and deployment

[MedGemma 1.5 4B](https://huggingface.co/google/medgemma-1.5-4b-it) receives text and CT overlays through an OpenAI-compatible endpoint. The [tool registry](backend/agent/tool_registry.py) defines the available calls. The [executor](backend/agent/tool_executor.py) records their results so you can check the model’s response against the returned measurements.

For experiments on how a model chooses which CT slices to inspect next, see [GSP + MSVR](https://github.com/JQW2006/dcld-gsp-msvr).

## Citation

```bibtex
@misc{gemmalung2026,
  title={GemmaLung: AI-Powered Interactive Lung CT Analysis Platform},
  year={2026},
  url={https://github.com/JQW2006/GemmaLung}
}
```

## License

Apache License 2.0 — see [LICENSE](LICENSE) for details.
