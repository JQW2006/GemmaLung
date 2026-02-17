"""Reusable WebGL/VTK.js viewer for Streamlit pages."""
from __future__ import annotations

import json
from typing import Any, Dict, List

import streamlit as st

from frontend import api_client
from frontend.ui_components.error_display import render_api_error

TARGET_LABELS = {
    "lung": "Lung",
    "cyst": "Cyst",
    "lung_nodules": "Nodules",
    "airway": "Airway",
    "lung_vessels": "Vessels",
    "pleural_effusion": "Pleural Effusion",
}

COMBO_TO_TARGETS = {
    "combo_lung_only": ["lung"],
    "combo_lung_cyst": ["lung", "cyst"],
    "combo_lung_nodule": ["lung", "lung_nodules"],
    "combo_lung_airway": ["lung", "airway"],
    "combo_lung_vessels": ["lung", "lung_vessels"],
    "combo_lung_pleural_effusion": ["lung", "pleural_effusion"],
    "combo_lung_overview": ["lung", "cyst", "lung_nodules", "airway", "lung_vessels", "pleural_effusion"],
}

def _resolve_targets_for_combo(combo_id: str | None) -> List[str]:
    if combo_id and combo_id in COMBO_TO_TARGETS:
        return list(COMBO_TO_TARGETS[combo_id])
    return ["lung", "cyst", "lung_nodules"]


def _fetch_webgl_payload(
    case_id: str,
    targets: List[str],
    max_faces: int,
    smooth_iters: int,
    force_rebuild: bool,
) -> Dict[str, Any]:
    return api_client.webgl_mesh(
        case_id=case_id,
        targets=targets,
        max_faces=max_faces,
        smooth_iters=smooth_iters,
        force_rebuild=force_rebuild,
    )


def _build_vtk_html(payload: Dict[str, Any], height_px: int) -> str:
    payload_json = json.dumps(payload, ensure_ascii=False).replace("</", "<\\/")
    return f"""
<!doctype html>
<html lang="en">
<head>
  <meta charset="utf-8" />
  <meta name="viewport" content="width=device-width, initial-scale=1" />
  <title>VTK.js WebGL</title>
  <style>
    html, body {{ margin: 0; padding: 0; background: #ffffff; }}
    #app {{ width: 100%; height: {int(height_px)}px; position: relative; overflow: hidden; }}
    #status {{
      position: absolute; left: 12px; top: 10px; z-index: 10;
      background: rgba(20, 20, 20, 0.65); color: #fff; border-radius: 8px;
      padding: 8px 10px; font: 12px/1.4 sans-serif;
    }}
    #pickinfo {{
      position: absolute; left: 12px; bottom: 12px; z-index: 10;
      background: rgba(255,255,255,0.94); color: #111; border-radius: 8px;
      border: 1px solid #e5e7eb; padding: 8px 10px; font: 11px/1.45 sans-serif;
      min-width: 260px; max-width: 460px;
    }}
    .row {{ display: flex; align-items: center; gap: 8px; margin: 3px 0; }}
    .dot {{ width: 10px; height: 10px; border-radius: 50%; display: inline-block; }}
    #linkedSlicesSection {{
      display: none;
      padding: 10px 4px 0 4px;
      font: 12px/1.45 sans-serif;
      color: #1f2937;
    }}
    #linkedSlicesHint {{
      margin: 0 0 8px 0;
      color: #4b5563;
      font-size: 12px;
    }}
    #linkedSlicesGrid {{
      display: flex;
      flex-direction: column;
      gap: 12px;
    }}
    .sliceCard {{
      border: 1px solid #e5e7eb;
      border-radius: 8px;
      background: #ffffff;
      overflow: hidden;
    }}
    .sliceTitle {{
      padding: 6px 8px;
      font-weight: 600;
      border-bottom: 1px solid #eef2f7;
      background: #f8fafc;
      display: flex;
      align-items: center;
      justify-content: space-between;
      gap: 8px;
    }}
    .sliceTitleText {{
      overflow: hidden;
      text-overflow: ellipsis;
      white-space: nowrap;
    }}
    .sliceTools {{
      display: inline-flex;
      gap: 6px;
    }}
    .sliceBtn {{
      border: 1px solid #d1d5db;
      background: #ffffff;
      color: #111827;
      border-radius: 6px;
      padding: 2px 8px;
      font-size: 11px;
      line-height: 1.3;
      cursor: pointer;
    }}
    .sliceBtn:hover {{ background: #f3f4f6; }}
    .sliceFrame {{
      background: #05070c;
      width: 100%;
      min-height: 120px;
      overflow: hidden;
      position: relative;
      line-height: 0;
      display: flex;
      align-items: center;
      justify-content: center;
    }}
    .sliceImg {{
      display: block;
      width: 100%;
      height: auto;
      object-fit: contain;
      image-rendering: auto;
      background: #111827;
      cursor: zoom-in;
    }}
    .sliceFrame:fullscreen,
    .sliceFrame:-webkit-full-screen {{
      width: 100vw;
      height: 100vh;
      max-width: 100vw;
      max-height: 100vh;
      padding: 0;
      margin: 0;
      background: #000000;
    }}
    .sliceFrame:fullscreen .sliceImg,
    .sliceFrame:-webkit-full-screen .sliceImg {{
      width: auto;
      height: auto;
      max-width: 100vw;
      max-height: 100vh;
      object-fit: contain;
      cursor: zoom-out;
    }}
  </style>
</head>
<body>
  <div id="app">
    <div id="status">Loading: initializing VTK.js...</div>
    <div id="pickinfo">Double-click left mouse button (fast double press) to pick a 3D point and compute sagittal/coronal/axial slice indices.</div>
  </div>
  <div id="linkedSlicesSection">
    <div id="linkedSlicesHint">After double-clicking the model, linked tri-planar CT slices for the picked point will be shown here.</div>
    <div id="linkedSlicesGrid"></div>
  </div>
  <script src="https://unpkg.com/vtk.js"></script>
  <script>
    const payload = {payload_json};
    const statusEl = document.getElementById("status");
    const pickEl = document.getElementById("pickinfo");
    const rootEl = document.getElementById("app");
    const linkedSectionEl = document.getElementById("linkedSlicesSection");
    const linkedHintEl = document.getElementById("linkedSlicesHint");
    const linkedGridEl = document.getElementById("linkedSlicesGrid");
    const DEFAULT_BACKEND_PORT = "8100";
    function sanitizeBackendBase(raw) {{
      const token = String(raw ?? "").trim();
      if (!token) return "";
      const lower = token.toLowerCase();
      if (lower === "null" || lower === "none" || lower === "undefined") return "";
      return token;
    }}
    function requestFrameHeight() {{
      // Streamlit html component runs in a static iframe here. Height is fixed by Python side,
      // and linked slices rely on iframe-internal scrolling instead of postMessage resizing.
    }}
    const vtkObj = window.vtk;
    if (!vtkObj) {{
      statusEl.textContent = "vtk.js failed to load. Please check network connectivity.";
      requestFrameHeight();
      throw new Error("vtk.js unavailable");
    }}

    const full = vtkObj.Rendering.Misc.vtkFullScreenRenderWindow.newInstance({{
      rootContainer: rootEl,
      containerStyle: {{ width: "100%", height: "{int(height_px)}px", position: "relative", overflow: "hidden" }},
      background: [1, 1, 1],
    }});
    const renderer = full.getRenderer();
    const renderWindow = full.getRenderWindow();
    const interactor = renderWindow.getInteractor();
    const style = vtkObj.Interaction.Style.vtkInteractorStyleTrackballCamera.newInstance();
    interactor.setInteractorStyle(style);

    renderer.setUseDepthPeeling(true);
    renderer.setMaximumNumberOfPeels(40);
    renderer.setOcclusionRatio(0.08);
    if (renderer.setUseFXAA) renderer.setUseFXAA(true);

    const apiWindow = full.getApiSpecificRenderWindow();
    if (apiWindow && apiWindow.setMultiSamples) apiWindow.setMultiSamples(4);

    const keyLight = vtkObj.Rendering.Core.vtkLight.newInstance();
    keyLight.setLightTypeToSceneLight();
    keyLight.setPosition(1.15, 1.35, 2.20);
    keyLight.setFocalPoint(0.0, 0.0, 0.0);
    keyLight.setIntensity(0.90);
    renderer.addLight(keyLight);

    const fillLight = vtkObj.Rendering.Core.vtkLight.newInstance();
    fillLight.setLightTypeToSceneLight();
    fillLight.setPosition(-1.30, 0.95, 1.45);
    fillLight.setFocalPoint(0.0, 0.0, 0.0);
    fillLight.setIntensity(0.42);
    renderer.addLight(fillLight);

    const headLight = vtkObj.Rendering.Core.vtkLight.newInstance();
    if (headLight.setLightTypeToHeadLight) headLight.setLightTypeToHeadLight();
    headLight.setIntensity(0.25);
    renderer.addLight(headLight);

    const axes = vtkObj.Rendering.Core.vtkAxesActor.newInstance();
    const orient = vtkObj.Interaction.Widgets.vtkOrientationMarkerWidget.newInstance({{
      actor: axes,
      interactor: renderWindow.getInteractor(),
    }});
    orient.setEnabled(true);
    orient.setViewportCorner(vtkObj.Interaction.Widgets.vtkOrientationMarkerWidget.Corners.BOTTOM_LEFT);
    orient.setViewportSize(0.14);
    orient.setMinPixelSize(54);
    orient.setMaxPixelSize(120);

    const pickTargets = [];
    const bounds = [Infinity, -Infinity, Infinity, -Infinity, Infinity, -Infinity];
    let pickSphereSource = null;
    const pickPlaneSources = [null, null, null];
    const pickPlaneActors = [null, null, null];

    function hexToRgb01(hex) {{
      const value = (hex || "#888888").replace("#", "");
      const n = Number.parseInt(value, 16);
      return [((n >> 16) & 255) / 255, ((n >> 8) & 255) / 255, (n & 255) / 255];
    }}
    function normalize(v) {{
      const n = Math.sqrt(v[0]*v[0] + v[1]*v[1] + v[2]*v[2]);
      if (n < 1e-8) return [0,0,0];
      return [v[0]/n, v[1]/n, v[2]/n];
    }}
    function dot(a, b) {{ return a[0]*b[0] + a[1]*b[1] + a[2]*b[2]; }}
    function add(a, b) {{ return [a[0] + b[0], a[1] + b[1], a[2] + b[2]]; }}
    function scale(v, s) {{ return [v[0] * s, v[1] * s, v[2] * s]; }}
    function boundsCorners(b) {{
      return [
        [b[0], b[2], b[4]], [b[0], b[2], b[5]], [b[0], b[3], b[4]], [b[0], b[3], b[5]],
        [b[1], b[2], b[4]], [b[1], b[2], b[5]], [b[1], b[3], b[4]], [b[1], b[3], b[5]],
      ];
    }}
    function axisSpan(corners, axisDir) {{
      const vals = corners.map((c) => dot(c, axisDir));
      let mn = Infinity; let mx = -Infinity;
      vals.forEach((v) => {{ mn = Math.min(mn, v); mx = Math.max(mx, v); }});
      return Math.max(1e-3, mx - mn);
    }}
    function clamp(v, lo, hi) {{ return Math.max(lo, Math.min(hi, v)); }}

    function mat4MulVec4(m, v) {{
      return [
        m[0]*v[0] + m[1]*v[1] + m[2]*v[2] + m[3]*v[3],
        m[4]*v[0] + m[5]*v[1] + m[6]*v[2] + m[7]*v[3],
        m[8]*v[0] + m[9]*v[1] + m[10]*v[2] + m[11]*v[3],
        m[12]*v[0] + m[13]*v[1] + m[14]*v[2] + m[15]*v[3],
      ];
    }}
    function worldToIJK(world) {{
      const inv = payload.inverse_affine || [];
      if (!Array.isArray(inv) || inv.length !== 16) return null;
      const o = mat4MulVec4(inv, [world[0], world[1], world[2], 1.0]);
      const w = Math.abs(o[3]) > 1e-8 ? o[3] : 1.0;
      return [o[0]/w, o[1]/w, o[2]/w];
    }}

    function updateBounds(b) {{
      if (!b) return;
      bounds[0] = Math.min(bounds[0], b[0]); bounds[1] = Math.max(bounds[1], b[1]);
      bounds[2] = Math.min(bounds[2], b[2]); bounds[3] = Math.max(bounds[3], b[3]);
      bounds[4] = Math.min(bounds[4], b[4]); bounds[5] = Math.max(bounds[5], b[5]);
    }}

    function addWorldAxis(anchor, axisDirs, axisCodes, axisLength) {{
      const colors = [[0.95, 0.20, 0.20], [0.20, 0.72, 0.20], [0.18, 0.42, 0.95]];
      const vtkLineSource = vtkObj.Filters.Sources.vtkLineSource;
      const vtkSphereSource = vtkObj.Filters.Sources.vtkSphereSource;
      for (let i = 0; i < 3; i++) {{
        const dir = normalize(axisDirs[i] || [0, 0, 0]);
        if (Math.abs(dir[0]) + Math.abs(dir[1]) + Math.abs(dir[2]) < 1e-8) continue;
        const end = [anchor[0] + dir[0] * axisLength, anchor[1] + dir[1] * axisLength, anchor[2] + dir[2] * axisLength];
        const line = vtkLineSource.newInstance({{ point1: anchor, point2: end }});
        const lineMapper = vtkObj.Rendering.Core.vtkMapper.newInstance();
        lineMapper.setInputConnection(line.getOutputPort());
        const lineActor = vtkObj.Rendering.Core.vtkActor.newInstance();
        lineActor.setMapper(lineMapper);
        if (lineActor.setPickable) lineActor.setPickable(false);
        const p = lineActor.getProperty();
        p.setColor(...colors[i]); p.setLineWidth(2.6); p.setOpacity(0.93);
        renderer.addActor(lineActor);

        const tip = vtkSphereSource.newInstance({{ center: end, radius: axisLength * 0.022, thetaResolution: 20, phiResolution: 20 }});
        const tipMapper = vtkObj.Rendering.Core.vtkMapper.newInstance();
        tipMapper.setInputConnection(tip.getOutputPort());
        const tipActor = vtkObj.Rendering.Core.vtkActor.newInstance();
        tipActor.setMapper(tipMapper);
        if (tipActor.setPickable) tipActor.setPickable(false);
        tipActor.getProperty().setColor(...colors[i]);
        tipActor.getProperty().setOpacity(0.95);
        renderer.addActor(tipActor);
      }}
      const names = ["i", "j", "k"];
      const codeText = (axisCodes && axisCodes.length === 3) ? axisCodes : names;
      return [
        {{ name: names[0], code: codeText[0], color: "#f44336" }},
        {{ name: names[1], code: codeText[1], color: "#4caf50" }},
        {{ name: names[2], code: codeText[2], color: "#3f51b5" }},
      ];
    }}

    function updatePickHighlight(world, axisDirs) {{
      if (!world || world.length < 3) return;
      if (!pickSphereSource) {{
        pickSphereSource = vtkObj.Filters.Sources.vtkSphereSource.newInstance({{ center: world, radius: 1.0, thetaResolution: 28, phiResolution: 28 }});
        const sphereMapper = vtkObj.Rendering.Core.vtkMapper.newInstance();
        sphereMapper.setInputConnection(pickSphereSource.getOutputPort());
        const sphereActor = vtkObj.Rendering.Core.vtkActor.newInstance();
        sphereActor.setMapper(sphereMapper);
        if (sphereActor.setPickable) sphereActor.setPickable(false);
        const sp = sphereActor.getProperty();
        sp.setColor(1.0, 0.82, 0.12); sp.setOpacity(1.0); sp.setAmbient(0.78); sp.setDiffuse(0.68);
        renderer.addActor(sphereActor);
      }}

      const dx = Math.max(1e-3, bounds[1] - bounds[0]);
      const dy = Math.max(1e-3, bounds[3] - bounds[2]);
      const dz = Math.max(1e-3, bounds[5] - bounds[4]);
      const diag = Math.sqrt(dx*dx + dy*dy + dz*dz);
      pickSphereSource.setCenter(...world);
      pickSphereSource.setRadius(Math.max(1.2, diag * 0.012));

      const iDir = normalize((axisDirs && axisDirs[0]) || [1, 0, 0]);
      const jDir = normalize((axisDirs && axisDirs[1]) || [0, 1, 0]);
      const kDir = normalize((axisDirs && axisDirs[2]) || [0, 0, 1]);
      const corners = boundsCorners(bounds);
      const spanI = axisSpan(corners, iDir);
      const spanJ = axisSpan(corners, jDir);
      const spanK = axisSpan(corners, kDir);
      const planeDefs = [
        {{ basisA: jDir, basisB: kDir, halfA: spanJ * 0.52, halfB: spanK * 0.52, color: [0.95, 0.22, 0.20], opacity: 0.15 }},
        {{ basisA: iDir, basisB: kDir, halfA: spanI * 0.52, halfB: spanK * 0.52, color: [0.20, 0.72, 0.26], opacity: 0.15 }},
        {{ basisA: iDir, basisB: jDir, halfA: spanI * 0.52, halfB: spanJ * 0.52, color: [0.20, 0.42, 0.95], opacity: 0.14 }},
      ];

      const vtkPlaneSource = vtkObj.Filters.Sources.vtkPlaneSource;
      for (let idx = 0; idx < planeDefs.length; idx++) {{
        const def = planeDefs[idx];
        if (!pickPlaneSources[idx]) {{
          pickPlaneSources[idx] = vtkPlaneSource.newInstance();
          const mapper = vtkObj.Rendering.Core.vtkMapper.newInstance();
          mapper.setInputConnection(pickPlaneSources[idx].getOutputPort());
          pickPlaneActors[idx] = vtkObj.Rendering.Core.vtkActor.newInstance();
          pickPlaneActors[idx].setMapper(mapper);
          if (pickPlaneActors[idx].setPickable) pickPlaneActors[idx].setPickable(false);
          const p = pickPlaneActors[idx].getProperty();
          p.setColor(...def.color); p.setOpacity(def.opacity); p.setAmbient(0.55); p.setDiffuse(0.55);
          if (p.setEdgeVisibility) p.setEdgeVisibility(true);
          if (p.setEdgeColor) p.setEdgeColor(...def.color);
          renderer.addActor(pickPlaneActors[idx]);
        }}
        const origin = add(add(world, scale(def.basisA, -def.halfA)), scale(def.basisB, -def.halfB));
        const point1 = add(add(world, scale(def.basisA, def.halfA)), scale(def.basisB, -def.halfB));
        const point2 = add(add(world, scale(def.basisA, -def.halfA)), scale(def.basisB, def.halfB));
        pickPlaneSources[idx].setOrigin(...origin);
        pickPlaneSources[idx].setPoint1(...point1);
        pickPlaneSources[idx].setPoint2(...point2);
      }}
    }}

    function renderPickInfo(world, ijkFloat, ijkInt) {{
      const axisCodes = (payload.axis_codes && payload.axis_codes.length === 3) ? payload.axis_codes : ["i","j","k"];
      pickEl.innerHTML = [
        `<div style="font-weight:600;margin-bottom:4px;">Picked 3D Point</div>`,
        `<div>World (x,y,z): [${{world[0].toFixed(2)}}, ${{world[1].toFixed(2)}}, ${{world[2].toFixed(2)}}]</div>`,
        `<div>Voxel (i,j,k): [${{ijkInt[0]}}, ${{ijkInt[1]}}, ${{ijkInt[2]}}] (${{axisCodes[0]}}/${{axisCodes[1]}}/${{axisCodes[2]}})</div>`,
        `<div style="margin-top:2px;">Linked slices: sagittal=${{ijkInt[0]}}, coronal=${{ijkInt[1]}}, axial=${{ijkInt[2]}}</div>`,
      ].join("");
    }}

    function renderLinkedLoading(ijkInt) {{
      linkedSectionEl.style.display = "block";
      linkedHintEl.textContent = `Loading linked slices: sagittal=${{ijkInt[0]}}, coronal=${{ijkInt[1]}}, axial=${{ijkInt[2]}}`;
      linkedGridEl.innerHTML = "";
      requestFrameHeight();
    }}
    function renderLinkedError(msg) {{
      linkedSectionEl.style.display = "block";
      linkedHintEl.textContent = `Failed to load linked slices: ${{msg || "unknown error"}}`;
      linkedGridEl.innerHTML = "";
      requestFrameHeight();
    }}
    function resolveBackendBaseUrl() {{
      const backendBaseRaw = sanitizeBackendBase(payload.backend_base_url);
      if (!backendBaseRaw) return window.location.origin;
      try {{
        const u = new URL(backendBaseRaw);
        const backendHost = String(u.hostname || "").toLowerCase();
        const pageHost = String(window.location.hostname || "").toLowerCase();
        const backendIsLoopback = backendHost === "127.0.0.1" || backendHost === "localhost" || backendHost === "0.0.0.0";
        const pageIsRemote = pageHost && pageHost !== "127.0.0.1" && pageHost !== "localhost";
        // Remote browser cannot reach server-side loopback address directly.
        if (backendIsLoopback && pageIsRemote) {{
          u.hostname = pageHost;
        }}
        return u.origin;
      }} catch (_err) {{
        return backendBaseRaw.endsWith("/") ? backendBaseRaw.slice(0, -1) : backendBaseRaw;
      }}
    }}
    function dedupeUrls(candidates) {{
      const seen = new Set();
      const out = [];
      (candidates || []).forEach((u) => {{
        const s = String(u || "").trim();
        if (!s || seen.has(s)) return;
        seen.add(s);
        out.push(s);
      }});
      return out;
    }}
    function detectProxyPrefix(pathname) {{
      const path = String(pathname || "");
      const marker = "/proxy/";
      const idx = path.lastIndexOf(marker);
      if (idx < 0) return "";
      const tail = path.slice(idx + marker.length);
      const slashIdx = tail.indexOf("/");
      if (slashIdx <= 0) return "";
      const portToken = tail.slice(0, slashIdx);
      if (!/^\\d+$/.test(portToken)) return "";
      return path.slice(0, idx + marker.length);
    }}
    function buildApiBaseCandidates() {{
      const candidates = [];
      const resolved = resolveBackendBaseUrl();
      const backendBaseRaw = sanitizeBackendBase(payload.backend_base_url);
      const proxyPrefix = detectProxyPrefix(window.location.pathname || "");
      const pageHost = String(window.location.hostname || "").trim();
      const pageProto = window.location.protocol || "http:";
      if (proxyPrefix) {{
        candidates.push(`${{window.location.origin}}${{proxyPrefix}}${{DEFAULT_BACKEND_PORT}}`);
      }}
      if (pageHost) {{
        candidates.push(`${{pageProto}}//${{pageHost}}:${{DEFAULT_BACKEND_PORT}}`);
      }}
      if (backendBaseRaw) {{
        try {{
          const direct = new URL(backendBaseRaw);
          if (proxyPrefix) {{
            const defaultPort = (direct.protocol === "https:") ? "443" : "80";
            const backendPort = direct.port || defaultPort;
            candidates.push(`${{window.location.origin}}${{proxyPrefix}}${{backendPort}}`);
          }}
          candidates.push(resolved);
          candidates.push(direct.origin);
        }} catch (_err) {{
          // Ignore malformed backend URL and continue with resolved/same-origin attempts.
          candidates.push(resolved);
        }}
      }} else {{
        candidates.push(resolved);
      }}
      candidates.push(window.location.origin);
      return dedupeUrls(candidates);
    }}
    function toggleFullscreenById(elId) {{
      const el = document.getElementById(elId);
      if (!el) return;
      const isCurrent = (document.fullscreenElement === el);
      if (isCurrent) {{
        if (document.exitFullscreen) document.exitFullscreen();
        return;
      }}
      if (el.requestFullscreen) {{
        el.requestFullscreen().catch(() => {{}});
      }}
    }}
    function renderLinkedSlices(data) {{
      const order = ["sagittal", "coronal", "axial"];
      linkedSectionEl.style.display = "block";
      linkedHintEl.textContent = `Linked slices: sagittal=${{data.i}}, coronal=${{data.j}}, axial=${{data.k}} (yellow marker = picked point)`;
      const html = [];
      order.forEach((plane) => {{
        const item = data?.views?.[plane];
        if (!item || !item.image_base64) return;
        const title = `${{plane}} | slice=${{item.slice_index}}`;
        const frameId = `sliceFrame-${{plane}}`;
        const imgW = Math.max(1, Number(item.width || 1));
        const imgH = Math.max(1, Number(item.height || 1));
        html.push(
          `<div class="sliceCard">
            <div class="sliceTitle">
              <span class="sliceTitleText">${{title}}</span>
              <span class="sliceTools">
                <button type="button" class="sliceBtn" data-frame-id="${{frameId}}">fullscreen</button>
              </span>
            </div>
            <div class="sliceFrame" id="${{frameId}}">
              <img class="sliceImg" width="${{imgW}}" height="${{imgH}}" src="data:image/png;base64,${{item.image_base64}}" alt="${{title}}" />
            </div>
          </div>`
        );
      }});
      linkedGridEl.innerHTML = html.join("");
      linkedGridEl.querySelectorAll(".sliceBtn").forEach((btn) => {{
        btn.addEventListener("click", () => {{
          const id = btn.getAttribute("data-frame-id");
          if (id) toggleFullscreenById(id);
        }});
      }});
      linkedGridEl.querySelectorAll(".sliceImg").forEach((img) => {{
        img.addEventListener("load", () => requestFrameHeight());
        img.addEventListener("dblclick", () => {{
          const frame = img.closest(".sliceFrame");
          if (!frame || !frame.id) return;
          toggleFullscreenById(frame.id);
        }});
      }});
      requestFrameHeight();
    }}
    async function updateLinkedSlices(ijkInt) {{
      if (!payload.case_id) {{
        renderLinkedError("missing case_id");
        return;
      }}
      renderLinkedLoading(ijkInt);
      try {{
        const params = new URLSearchParams({{
          i: String(ijkInt[0]),
          j: String(ijkInt[1]),
          k: String(ijkInt[2]),
        }});
        const apiBases = buildApiBaseCandidates();
        let lastError = "unknown error";
        for (const apiBase of apiBases) {{
          const url = `${{apiBase}}/api/v1/cases/${{encodeURIComponent(payload.case_id)}}/webgl/pick_slices?${{params.toString()}}`;
          try {{
            const resp = await fetch(url, {{
              method: "GET",
              mode: "cors",
              headers: {{ "Accept": "application/json" }},
            }});
            const contentType = String(resp.headers.get("content-type") || "").toLowerCase();
            const bodyText = await resp.text();
            if (!resp.ok) {{
              const shortText = bodyText ? bodyText.slice(0, 160) : `HTTP ${{resp.status}}`;
              lastError = `${{shortText}} | url=${{url}}`;
              continue;
            }}
            if (/^\\s*</.test(bodyText)) {{
              lastError = `non-JSON response from ${{url}} (content-type=${{contentType || "unknown"}})`;
              continue;
            }}
            let data = null;
            try {{
              data = JSON.parse(bodyText);
            }} catch (_err) {{
              lastError = `invalid JSON from ${{url}} (content-type=${{contentType || "unknown"}})`;
              continue;
            }}
            if (!data || typeof data !== "object" || !data.views) {{
              lastError = `invalid pick_slices payload from ${{url}}`;
              continue;
            }}
            renderLinkedSlices(data);
            return;
          }} catch (err) {{
            lastError = err?.message || String(err);
          }}
        }}
        throw new Error(lastError);
      }} catch (err) {{
        renderLinkedError(err?.message || String(err));
      }}
    }}

    payload.meshes.forEach((mesh) => {{
      const poly = vtkObj.Common.DataModel.vtkPolyData.newInstance();
      poly.getPoints().setData(Float32Array.from(mesh.points), 3);
      poly.getPolys().setData(Uint32Array.from(mesh.polys));
      if (mesh.normals && mesh.normals.length > 0) {{
        const nArray = vtkObj.Common.Core.vtkDataArray.newInstance({{ numberOfComponents: 3, values: Float32Array.from(mesh.normals), name: "Normals" }});
        poly.getPointData().setNormals(nArray);
      }}

      const mapper = vtkObj.Rendering.Core.vtkMapper.newInstance();
      mapper.setInputData(poly);
      const actor = vtkObj.Rendering.Core.vtkActor.newInstance();
      actor.setMapper(mapper);
      if (actor.setPickable) actor.setPickable(true);

      const color = hexToRgb01(mesh.color_hex);
      const prop = actor.getProperty();
      prop.setColor(...color);
      prop.setInterpolationToPhong();
      prop.setAmbient(0.24);
      prop.setDiffuse(0.72);
      prop.setSpecular(0.10);
      prop.setSpecularPower(14.0);
      prop.setOpacity(Number(mesh.opacity || 0.9));

      renderer.addActor(actor);
      pickTargets.push(actor);
      updateBounds(poly.getBounds());

      if (mesh.target === "lung") {{
        const edgeActor = vtkObj.Rendering.Core.vtkActor.newInstance();
        edgeActor.setMapper(mapper);
        if (edgeActor.setPickable) edgeActor.setPickable(false);
        const edgeProp = edgeActor.getProperty();
        edgeProp.setRepresentationToWireframe();
        edgeProp.setLineWidth(0.65);
        edgeProp.setColor(0.10, 0.42, 0.25);
        edgeProp.setOpacity(0.10);
        renderer.addActor(edgeActor);
      }}
    }});

    const axisDirs = (payload.axis_vectors && payload.axis_vectors.length === 3) ? payload.axis_vectors : [[1,0,0],[0,1,0],[0,0,1]];
    if (Number.isFinite(bounds[0]) && Number.isFinite(bounds[5])) {{
      const dx = Math.max(1e-6, bounds[1] - bounds[0]);
      const dy = Math.max(1e-6, bounds[3] - bounds[2]);
      const dz = Math.max(1e-6, bounds[5] - bounds[4]);
      const diag = Math.sqrt(dx*dx + dy*dy + dz*dz);
      const axisLength = Math.max(20.0, diag * 0.16);
      const axisAnchor = [bounds[0] + dx * 0.08, bounds[2] + dy * 0.08, bounds[4] + dz * 0.08];
      addWorldAxis(axisAnchor, axisDirs, payload.axis_codes || [], axisLength);
    }}

    renderer.resetCamera();
    renderer.resetCameraClippingRange();
    renderWindow.render();

    const pickerClass = vtkObj.Rendering.Core.vtkCellPicker || vtkObj.Rendering.Core.vtkPointPicker || vtkObj.Rendering.Core.vtkPicker;
    const picker = pickerClass ? pickerClass.newInstance() : null;
    if (picker && picker.setTolerance) picker.setTolerance(0.005);
    if (picker && picker.setPickFromList && picker.initializePickList && picker.addPickList) {{
      picker.initializePickList();
      pickTargets.forEach((actor) => picker.addPickList(actor));
      picker.setPickFromList(true);
    }}

    function pickAtDisplay(x, y) {{
      if (!picker) return null;
      picker.pick([x, y, 0], renderer);
      const pickedWorld = picker.getPickPosition ? picker.getPickPosition() : null;
      const pickedActors = picker.getActors ? picker.getActors() : null;
      if (!pickedWorld || pickedWorld.length < 3) return null;
      if (pickedActors && pickedActors.length === 0) return null;
      return pickedWorld;
    }}
    function eventToDisplayPos(callData) {{
      if (!callData || !callData.position) return null;
      const x = Number(callData.position.x);
      const y = Number(callData.position.y);
      if (!Number.isFinite(x) || !Number.isFinite(y)) return null;
      return [x, y];
    }}
    function distance2(a, b) {{
      const dx = a[0] - b[0]; const dy = a[1] - b[1];
      return Math.sqrt(dx * dx + dy * dy);
    }}

    function handlePick(x, y) {{
      const pickedWorld = pickAtDisplay(x, y);
      if (!pickedWorld) {{
        pickEl.innerHTML = "No surface hit detected. Click on the mesh body (not blank background).";
        return;
      }}
      const ijkFloat = worldToIJK(pickedWorld);
      if (!ijkFloat) return;

      let ijkInt = ijkFloat.map((v) => Math.round(v));
      const shape = payload.volume_shape || [];
      if (Array.isArray(shape) && shape.length === 3) {{
        ijkInt = [
          clamp(ijkInt[0], 0, Math.max(0, Number(shape[0]) - 1)),
          clamp(ijkInt[1], 0, Math.max(0, Number(shape[1]) - 1)),
          clamp(ijkInt[2], 0, Math.max(0, Number(shape[2]) - 1)),
        ];
      }}
      updatePickHighlight(pickedWorld, axisDirs);
      renderPickInfo(pickedWorld, ijkFloat, ijkInt);
      renderWindow.render();
      updateLinkedSlices(ijkInt);
    }}

    let lastPressTs = 0;
    let lastPressPos = null;
    const DBLCLICK_WINDOW_MS = 330;
    const DBLCLICK_DIST_PX = 8.0;
    interactor.onLeftButtonPress((callData) => {{
      const pos = eventToDisplayPos(callData);
      if (!pos) return;
      const now = performance.now();
      if (lastPressPos && (now - lastPressTs) <= DBLCLICK_WINDOW_MS && distance2(pos, lastPressPos) <= DBLCLICK_DIST_PX) {{
        handlePick(pos[0], pos[1]);
        lastPressTs = 0;
        lastPressPos = null;
        return;
      }}
      lastPressTs = now;
      lastPressPos = pos;
    }});

    statusEl.textContent = `Left drag: rotate / Right drag: pan / Wheel: zoom / Double-left-click: pick | Mesh=${{payload.meshes.length}} | Faces=${{payload.total_faces.toLocaleString()}}`;
    requestFrameHeight();
    setTimeout(requestFrameHeight, 120);
    setTimeout(requestFrameHeight, 420);
    window.addEventListener("resize", requestFrameHeight);
  </script>
</body>
</html>
"""


def render_webgl_viewer(
    case_id: str,
    combo_id: str | None,
    *,
    key_prefix: str,
    height_px: int = 560,
    show_controls: bool = True,
) -> None:
    st.markdown("**Interactive 3D Viewer (WebGL)**")

    default_targets = _resolve_targets_for_combo(combo_id)
    target_key = f"{key_prefix}_targets"
    if target_key not in st.session_state:
        st.session_state[target_key] = default_targets

    max_faces_key = f"{key_prefix}_max_faces"
    smooth_key = f"{key_prefix}_smooth_iters"
    auto_key = f"{key_prefix}_auto_sync"
    force_key = f"{key_prefix}_force_rebuild"

    st.session_state.setdefault(max_faces_key, 80000)
    st.session_state.setdefault(smooth_key, 8)
    st.session_state.setdefault(auto_key, True)
    st.session_state.setdefault(force_key, False)

    if show_controls:
        with st.expander("WebGL Settings", expanded=False):
            st.checkbox("Auto-sync targets with Render Combo", key=auto_key)
            if st.session_state[auto_key]:
                st.session_state[target_key] = _resolve_targets_for_combo(combo_id)

            st.multiselect(
                "Targets",
                options=list(TARGET_LABELS.keys()),
                format_func=lambda x: TARGET_LABELS.get(x, x),
                key=target_key,
            )

            c1, c2 = st.columns(2)
            with c1:
                st.slider("Max Faces/Target", 40000, 220000, key=max_faces_key, step=5000)
            with c2:
                st.slider("Smoothing Iters", 0, 30, key=smooth_key, step=1)
            st.checkbox("Force Rebuild Mesh", key=force_key)

    targets = list(st.session_state.get(target_key, []))
    if not targets:
        st.info("Please select at least one target.")
        return

    max_faces = int(st.session_state[max_faces_key])
    smooth_iters = int(st.session_state[smooth_key])
    force_rebuild = bool(st.session_state[force_key])

    payload_key = f"{key_prefix}_payload"
    query_key = f"{key_prefix}_query"
    error_key = f"{key_prefix}_error"
    current_query = (case_id, tuple(targets), max_faces, smooth_iters, force_rebuild)
    displayed_query = st.session_state.get(query_key)

    generate = st.button(
        "Generate/Update WebGL View",
        key=f"{key_prefix}_refresh",
        use_container_width=True,
        type="primary",
    )
    payload = st.session_state.get(payload_key)
    if generate:
        try:
            with st.spinner("Building WebGL scene..."):
                payload = _fetch_webgl_payload(
                    case_id,
                    targets,
                    max_faces,
                    smooth_iters,
                    force_rebuild,
                )
        except Exception as exc:  # pragma: no cover - UI path
            st.session_state[error_key] = exc
            st.session_state.pop(payload_key, None)
            payload = None
        else:
            st.session_state[payload_key] = payload
            st.session_state[query_key] = current_query
            st.session_state.pop(error_key, None)

    current_error = st.session_state.get(error_key)
    if current_error is not None:
        render_api_error(current_error, "build webgl mesh")
        st.session_state.pop(error_key, None)
        return

    if not payload:
        st.info("No WebGL scene has been generated yet. Adjust parameters and click 'Generate/Update WebGL View'.")
        return

    if displayed_query and displayed_query != current_query:
        st.caption("Currently showing the previous generated result. Click 'Generate/Update WebGL View' after parameter changes.")

    axis_codes = payload.get("axis_codes") or ["i", "j", "k"]
    axis_names = ["i-axis", "j-axis", "k-axis"]
    with st.expander("Legend and Axis Notes", expanded=False):
        for mesh in payload.get("meshes", []):
            target = mesh.get("target", "unknown")
            faces = mesh.get("n_faces", 0)
            color = mesh.get("color_hex", "#888888")
            st.markdown(f"<span style='color:{color}'>●</span> {target} | faces={faces:,}", unsafe_allow_html=True)
        st.markdown("**NIfTI Axes**")
        for idx, axis_name in enumerate(axis_names):
            code = axis_codes[idx] if idx < len(axis_codes) else "?"
            st.caption(f"{axis_name} ({code})")

    st.caption(
        f"Targets={payload.get('targets_served')} | Faces={payload.get('total_faces')} | cache={payload.get('from_cache')}"
    )
    payload_for_html = dict(payload)
    payload_for_html["backend_base_url"] = api_client.BACKEND_URL
    # Keep internal scroll enabled to avoid linked-slice clipping when iframe auto-resize is unavailable.
    st.components.v1.html(_build_vtk_html(payload_for_html, height_px=height_px), height=height_px + 260, scrolling=True)
