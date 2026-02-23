# GemmaLung Demo Video — AI Voiceover Script & Production Plan

**Total Duration**: 3:00 (strict limit)  
**Demo Case**: case0001  
**Voice**: AI-generated voiceover (e.g., ElevenLabs / Azure TTS)  
**Resolution**: 1920×1080, Chrome full-screen, bookmark bar hidden

---

## Timeline Overview

| # | Section | Time | Duration | Key Content |
|---|---------|------|----------|-------------|
| 1 | Opening | 0:00–0:25 | 25 s | Problem + system intro (3D CT input, segmentation preprocessing) |
| 2 | 3D Visualization | 0:25–1:05 | 40 s | WebGL viewer + click-to-locate |
| 3 | AI Agent — Slice Analysis | 1:05–1:25 | 20 s | Targeted slice with overlay |
| 4 | AI Agent — Patient Overview | 1:25–1:50 | 25 s | Quantitative clinical summary |
| 5 | AI Agent — Multi-view Analysis | 1:50–2:15 | 25 s | Auto-chain 3 tools |
| 6 | AI Agent — L/R Laterality | 2:15–2:35 | 20 s | Left-right comparison |
| 7 | Closing | 2:35–3:00 | 25 s | Summary + impact |

---

## Complete AI Voiceover Script

> Below is the **full, continuous voiceover text**. Each paragraph maps to one section. Estimated reading speed: ~160 words/min. Total: ~450 words.

---

### Section 1: Opening (0:00–0:25)

**Screen**: Case Setup page → case0001 selected, status READY.

**Voiceover**:

> "A lung CT scan contains hundreds of slices. Radiologists must mentally reconstruct 3D anatomy from 2D images and manually measure every lesion — a single complex case takes 15 to 30 minutes.
>
> GemmaLung changes this. It takes a 3D CT volume as input, runs it through TotalSegmentator and a custom nnU-Net model to generate precise segmentation masks, and then provides two integrated capabilities: interactive 3D visualization and a MedGemma-powered AI assistant. Let me demonstrate."

**Actions**:
1. Show Case Setup page with case0001 already loaded (status: READY)
2. At ~0:22, click **"Diagnosis Chat"** to enter the main interface

---

### Section 2: 3D Visualization (0:25–1:05)

**Screen**: Diagnosis Chat page — focus on the left panel (3D viewer).

**Voiceover**:

> "The 3D viewer renders segmentation masks as interactive WebGL meshes — directly in the browser, no software installation required. Here we see the lung with cystic lesions highlighted in red. Clinicians can rotate, zoom, and pan freely to understand the spatial distribution at a glance."

**Actions (0:25–0:42)**:
1. Render Combo already set to "Lung + Cyst", 3D mesh visible (pre-generated)
2. Slowly **rotate** the model to show cyst distribution
3. **Zoom in** on a region with dense cysts

**Voiceover (continued)**:

> "The key feature is click-to-locate. Double-clicking any point on the 3D surface instantly generates linked axial, coronal, and sagittal slices at that exact anatomical position — replacing the traditional scroll-and-search workflow."

**Actions (0:42–1:05)**:
1. **Double-click** a cyst cluster on the 3D mesh
2. Wait for tri-planar slices to appear
3. Hover cursor over each slice view to highlight the cross-reference
4. **Double-click** a different region to show dynamic update

---

### Section 3: Slice Analysis (1:05–1:25)

**Screen**: Right chat panel.

**Voiceover**:

> "Now let's use the AI assistant. I click Slice Analysis. MedGemma retrieves the CT slice with a color-coded segmentation overlay and provides a grounded description of the visible lesions — cysts, their distribution, and morphological characteristics."

**Actions**:
1. Click Quick Question: **"Slice Analysis"**
2. Wait for response (~5–8 sec; speed up in post if needed)
3. Show the overlay image and scroll through the text analysis

---

### Section 4: Patient Overview (1:25–1:50)

**Screen**: Right chat panel (new chat).

**Voiceover**:

> "For a full picture, I ask for Patient Overview. The agent calls the overview tool and returns a structured clinical summary — total cyst volume, burden percentage, nodule count, and airway measurements. This replaces minutes of manual quantification with a single click."

**Actions**:
1. Click **"New Chat"**, then Quick Question: **"Patient Overview"**
2. Wait for response (~8 sec)
3. Scroll through the structured markdown — point cursor at key metrics (cyst burden %, nodule count)

---

### Section 5: Multi-view Comprehensive Analysis (1:50–2:15)

**Screen**: Right chat panel (new chat).

**Voiceover**:

> "For the most comprehensive analysis, Multi-view Analysis triggers an automatic tool chain: the agent first identifies the most-affected slice in each anatomical plane, then retrieves three overlay images, and finally synthesizes a structured multi-view report. This three-step reasoning happens fully autonomously."

**Actions**:
1. Click **"New Chat"**, then Quick Question: **"Multi-view Analysis"**
2. Wait for response (~15 sec; speed up waiting in post)
3. Show the 3 overlay images (axial, coronal, sagittal) as they appear
4. Scroll to the synthesized analysis text

---

### Section 6: L/R Laterality (2:15–2:35)

**Screen**: Right chat panel (new chat).

**Voiceover**:

> "Finally, a laterality comparison. The agent quantifies cyst distribution in each lung separately — returning volume, burden ratio, and dominant side. This left-right analysis is clinically important for differential diagnosis of diffuse cystic lung diseases."

**Actions**:
1. Click **"New Chat"**, then Quick Question: **"L/R Laterality"**
2. Wait for response (~5 sec)
3. Point cursor at left/right burden values and the dominant-side conclusion

---

### Section 7: Closing (2:35–3:00)

**Screen**: Zoom out to show the full Diagnosis Chat interface — 3D viewer + chat side by side.

**Voiceover**:

> "GemmaLung is an AI-powered, conversational ITK-SNAP. It combines interactive 3D visualization with MedGemma's multimodal intelligence — letting clinicians see the big picture first, then drill into details through natural language.
>
> The entire system runs on-premise with no cloud dependency, preserving patient data privacy. Built with Google's MedGemma 1.5 4B, it demonstrates how open medical AI models can power human-centered clinical tools. Thank you."

**Actions**:
1. No interaction — camera holds on the full dual-panel interface
2. Fade to black at 2:58

---

## Post-Production Notes

### Editing Workflow
1. **Screen-record** all sections separately (no live voiceover needed)
2. **Generate AI voiceover** from the script above (one section at a time for pacing control)
3. **Assemble** in video editor: align voiceover to screen recordings
4. **Speed up** waiting periods (agent response times) to 2–3× — add a subtle fast-forward indicator
5. **Add** a brief title card at 0:00 (project name + team) overlaid on the Case Setup screen

### Pacing Tips
- Each voiceover segment should **finish ~2 sec before** the next section starts, leaving a brief visual-only transition
- During agent response waiting, let the screen show the loading state briefly, then jump-cut to the result
- Keep mouse movements **slow and deliberate** — the viewer needs to follow

---

## Pre-Recording Checklist

- [ ] MedGemma vLLM server running (`tmux attach -t omo-vllm-medgemma`)
- [ ] Backend running on port 8100 (`tmux attach -t gemmalung-backend8100`)
- [ ] Frontend running on port 8501
- [ ] Browser at `http://localhost:8501`, Chrome full-screen, bookmarks hidden
- [ ] case0001 selected, status READY
- [ ] WebGL view for "Lung + Cyst" pre-generated (loads instantly on camera)
- [ ] All chat sessions cleared
- [ ] Screen recorder ready (OBS recommended, 1080p, 60fps)
- [ ] Test each of the 4 Quick Question buttons once to verify they work

## Backup Plan

If a scenario fails during recording:
- Re-record that section independently and splice in post
- Reliability order: Patient Overview > L/R Laterality > Slice Analysis > Multi-view Analysis
- Multi-view Analysis has the longest wait; if it times out, cut the wait and narrate over a pre-captured screenshot
