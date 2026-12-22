// Copyright 2026 OpenMold Contributors
// SPDX-License-Identifier: Apache-2.0

/**
 * OpenMold Studio Application Controller.
 *
 * Connects to server/daemon.py over REST + WebSocket to manage:
 * - Gate Placement & Gate Advisor heatmaps
 * - OPMS Material Selection
 * - Press Profile configuration & Simulation Job submission
 * - Live Telemetry Charts (Fill %, Injection Pressure, Clamp Force)
 * - Post-Processing Scalar Fields & Animated Warpage controls
 */

import type {
  CameraPreset,
  FieldName,
  GatePoint,
  JobResultsResponse,
  MaterialSummary,
  SimulationFields,
  SurfaceMeshData,
  TelemetryFrame,
  TelemetryPoint,
} from "./types";
import { WebGPUViewport } from "./webgpu_viewport";

const COLORMAP_GRADIENTS: Record<number, string> = {
  0: "linear-gradient(90deg, #30123b, #4145ab, #2ab7ca, #a2fc3c, #fb8022, #7a0403)",
  1: "linear-gradient(90deg, #440154, #3b528b, #21918c, #5ec962, #fde725)",
  2: "linear-gradient(90deg, #050514, #610f73, #d13d38, #fcad1f, #fcfac7)",
  3: "linear-gradient(90deg, #3b4cc0, #dddddd, #b40426)",
};

const FIELD_LABELS: Record<FieldName, string> = {
  fill_time_s: "Fill Time (s)",
  pressure_MPa: "Cavity Pressure (MPa)",
  temperature_K: "Melt Temperature (K)",
  frozen_layer_frac: "Frozen Layer Fraction",
  warpage_mag_mm: "Warpage Magnitude (mm)",
  gate_suitability: "Gate Suitability Score",
};

export class OpenMoldStudioApp {
  private viewport: WebGPUViewport;
  private daemonBaseUrl = "http://127.0.0.1:8765";
  private daemonOnline = false;
  private materials: MaterialSummary[] = [];
  private gates: GatePoint[] = [{ x: 0.06, y: 0.04, z: 0.0, diameter_mm: 2.2, valve_open_time_s: 0.0 }];
  private activeMesh: SurfaceMeshData | null = null;
  private activeFields: SimulationFields | null = null;
  private telemetryHistory: TelemetryPoint[] = [];
  private activeWs: WebSocket | null = null;
  private pickActive = false;

  constructor(canvas: HTMLCanvasElement) {
    this.viewport = new WebGPUViewport(canvas);
  }

  public async bootstrap(): Promise<void> {
    const backend = await this.viewport.init();
    this.setText("renderer-badge", `Renderer: ${backend}`);

    this.bindUI();
    this.loadLocalPreviewScene();
    this.renderGateList();
    await this.connectToDaemon();
  }

  private getEl<T extends HTMLElement>(id: string): T {
    const el = document.getElementById(id);
    if (!el) throw new Error(`Missing DOM element #${id}`);
    return el as T;
  }

  private setText(id: string, text: string): void {
    const el = document.getElementById(id);
    if (el) el.textContent = text;
  }

  private bindUI(): void {
    // Sidebar tab switcher
    document.querySelectorAll<HTMLButtonElement>(".tab-btn").forEach((btn) => {
      btn.addEventListener("click", () => {
        document.querySelectorAll(".tab-btn").forEach((b) => b.classList.remove("active"));
        btn.classList.add("active");
        const tab = btn.dataset.tab;
        ["gates", "materials", "press"].forEach((name) => {
          document.getElementById(`panel-${name}`)?.classList.toggle("active", name === tab);
        });
      });
    });

    // Camera presets
    document.querySelectorAll<HTMLButtonElement>(".camera-presets button").forEach((btn) => {
      btn.addEventListener("click", () => {
        const preset = (btn.dataset.cam ?? "iso") as CameraPreset;
        this.viewport.setCameraPreset(preset);
      });
    });

    this.getEl<HTMLButtonElement>("btn-connect").addEventListener("click", () => {
      this.daemonBaseUrl = this.getEl<HTMLInputElement>("daemon-url").value.trim().replace(/\/+$/, "");
      void this.connectToDaemon();
    });

    this.getEl<HTMLButtonElement>("btn-run-sim").addEventListener("click", () => {
      void this.submitSimulationJob();
    });

    this.getEl<HTMLButtonElement>("btn-toggle-pick").addEventListener("click", () => {
      this.pickActive = !this.pickActive;
      const btn = this.getEl<HTMLButtonElement>("btn-toggle-pick");
      btn.textContent = this.pickActive ? "Picking Active (Click Mesh)…" : "Click Mesh to Place Gate";
      this.viewport.setPickMode(this.pickActive, (pt) => {
        this.gates.push({
          x: Number(pt[0].toFixed(4)),
          y: Number(pt[1].toFixed(4)),
          z: Number(pt[2].toFixed(4)),
          diameter_mm: 2.0,
          valve_open_time_s: 0.0,
        });
        this.viewport.setGates(this.gates);
        this.renderGateList();
      });
    });

    this.getEl<HTMLButtonElement>("btn-clear-gates").addEventListener("click", () => {
      this.gates = [{ x: 0.06, y: 0.04, z: 0.0, diameter_mm: 2.2, valve_open_time_s: 0.0 }];
      this.viewport.setGates(this.gates);
      this.renderGateList();
    });

    this.getEl<HTMLButtonElement>("btn-gate-advisor").addEventListener("click", () => {
      void this.runGateAdvisor();
    });

    this.getEl<HTMLSelectElement>("geom-kind").addEventListener("change", () => {
      this.loadLocalPreviewScene();
    });

    this.getEl<HTMLSelectElement>("material-select").addEventListener("change", () => {
      this.renderSelectedMaterialCard();
    });

    const filterInput = document.getElementById("material-filter") as HTMLInputElement | null;
    if (filterInput) {
      filterInput.addEventListener("input", () => {
        this.populateMaterialSelect(filterInput.value);
      });
    }

    this.getEl<HTMLSelectElement>("field-select").addEventListener("change", () => {
      this.applyActiveFieldToViewport();
    });

    this.getEl<HTMLSelectElement>("colormap-select").addEventListener("change", (e) => {
      const cmap = Number((e.target as HTMLSelectElement).value);
      this.viewport.setDisplayOptions({ colormapId: cmap });
      this.getEl<HTMLDivElement>("colorbar-gradient").style.background =
        COLORMAP_GRADIENTS[cmap] ?? COLORMAP_GRADIENTS[0];
    });

    this.getEl<HTMLInputElement>("warp-scale").addEventListener("input", (e) => {
      const scale = Number((e.target as HTMLInputElement).value);
      this.setText("warp-scale-label", `${scale.toFixed(1)}x`);
      this.viewport.setDisplayOptions({ warpScale: scale });
    });

    this.getEl<HTMLInputElement>("toggle-warp-anim").addEventListener("change", (e) => {
      this.viewport.setDisplayOptions({ animateWarp: (e.target as HTMLInputElement).checked });
    });

    this.getEl<HTMLInputElement>("toggle-nominal-ghost").addEventListener("change", (e) => {
      this.viewport.setDisplayOptions({ showNominalGhost: (e.target as HTMLInputElement).checked });
    });
  }

  public async connectToDaemon(): Promise<void> {
    const pill = this.getEl<HTMLSpanElement>("daemon-status");
    try {
      const res = await fetch(`${this.daemonBaseUrl}/health`);
      if (!res.ok) throw new Error(`HTTP ${res.status}`);
      const health = (await res.json()) as {
        materials_loaded: number;
        version: string;
        openmold_core_available?: boolean;
        kokkos_backend?: string;
      };
      this.daemonOnline = true;
      const backendTag = health.openmold_core_available
        ? `Kokkos ${health.kokkos_backend ?? "Core"}`
        : "Python";
      pill.textContent = `Online v${health.version} (${backendTag}, ${health.materials_loaded} resins)`;
      pill.className = "status-pill status-online";
      await this.fetchMaterials();
    } catch {
      this.daemonOnline = false;
      pill.textContent = "Offline (Local Preview)";
      pill.className = "status-pill status-offline";
      this.loadFallbackMaterials();
    }
  }

  private async fetchMaterials(): Promise<void> {
    const res = await fetch(`${this.daemonBaseUrl}/api/materials`);
    const payload = (await res.json()) as { materials: MaterialSummary[] };
    this.materials = payload.materials;
    this.populateMaterialSelect();
  }

  private loadFallbackMaterials(): void {
    this.materials = [
      {
        id: "generic-abs-v1",
        name: "Generic Injection-Molding Grade ABS",
        family: "ABS",
        polymer_class: "amorphous",
        filler: null,
        validation_status: "verified",
        rheology_model: "cross_wlf",
        power_law_n: 0.28,
        processing_window: { melt_temp_K: [493.15, 533.15], mold_temp_K: [313.15, 353.15], eject_temp_K: 363.15 },
      },
      {
        id: "generic-pa66-gf30-v1",
        name: "Generic PA66 + 30% Short Glass Fiber",
        family: "PA66",
        polymer_class: "semi_crystalline",
        filler: { type: "short_glass_fiber", weight_fraction: 0.3, aspect_ratio: 25 },
        validation_status: "verified",
        rheology_model: "cross_wlf",
        power_law_n: 0.28,
        processing_window: { melt_temp_K: [553.15, 578.15], mold_temp_K: [353.15, 383.15], eject_temp_K: 463.15 },
      },
    ];
    this.populateMaterialSelect();
  }

  private populateMaterialSelect(query = ""): void {
    const select = this.getEl<HTMLSelectElement>("material-select");
    const prev = select.value;
    const q = query.trim().toLowerCase();
    const filtered = q
      ? this.materials.filter((m) =>
          `${m.id} ${m.family} ${m.name} ${m.polymer_class} ${m.filler?.type ?? ""}`.toLowerCase().includes(q)
        )
      : this.materials;
    select.innerHTML = "";
    for (const mat of filtered) {
      const opt = document.createElement("option");
      opt.value = mat.id;
      opt.textContent = `${mat.family} — ${mat.name}`;
      select.appendChild(opt);
    }
    if (prev && filtered.some((m) => m.id === prev)) {
      select.value = prev;
    }
    this.renderSelectedMaterialCard();
  }

  private renderSelectedMaterialCard(): void {
    const id = this.getEl<HTMLSelectElement>("material-select").value;
    const mat = this.materials.find((m) => m.id === id) ?? this.materials[0];
    if (!mat) return;
    const meltC = mat.processing_window.melt_temp_K
      ? `${(mat.processing_window.melt_temp_K[0] - 273.15).toFixed(0)}–${(mat.processing_window.melt_temp_K[1] - 273.15).toFixed(0)} °C`
      : "N/A";
    const moldC = mat.processing_window.mold_temp_K
      ? `${(mat.processing_window.mold_temp_K[0] - 273.15).toFixed(0)}–${(mat.processing_window.mold_temp_K[1] - 273.15).toFixed(0)} °C`
      : "N/A";
    const fillerTxt = mat.filler ? `${mat.filler.type} (${Math.round(mat.filler.weight_fraction * 100)} wt%)` : "Unfilled";

    const card = this.getEl<HTMLDivElement>("material-card");
    card.innerHTML = `
      <div><strong>ID:</strong> ${mat.id}</div>
      <div><strong>Class:</strong> ${mat.polymer_class}</div>
      <div><strong>Filler:</strong> ${fillerTxt}</div>
      <div><strong>Rheology:</strong> ${mat.rheology_model} (n = ${mat.power_law_n.toFixed(2)})</div>
      <div><strong>Melt Window:</strong> ${meltC}</div>
      <div><strong>Mold Window:</strong> ${moldC}</div>
    `;
  }

  private renderGateList(): void {
    const ul = this.getEl<HTMLUListElement>("gate-list");
    ul.innerHTML = "";
    this.gates.forEach((g, idx) => {
      const li = document.createElement("li");
      li.innerHTML = `
        <span>G${idx + 1} (${(g.x * 1000).toFixed(1)}, ${(g.y * 1000).toFixed(1)}, ${(g.z * 1000).toFixed(1)}) mm</span>
        <button class="btn-link" data-remove="${idx}">Remove</button>
      `;
      li.querySelector("button")?.addEventListener("click", () => {
        this.gates.splice(idx, 1);
        this.viewport.setGates(this.gates);
        this.renderGateList();
      });
      ul.appendChild(li);
    });
  }

  private buildGeometryPayload() {
    const kind = this.getEl<HTMLSelectElement>("geom-kind").value;
    const thickness = Number(this.getEl<HTMLInputElement>("geom-thickness").value) * 1e-3;
    return {
      kind,
      lx: kind === "box_shell" ? 0.1 : 0.12,
      ly: kind === "box_shell" ? 0.06 : 0.08,
      lz: 0.03,
      thickness,
      nx: 14,
      ny: 10,
      nz: 4,
    };
  }

  private async runGateAdvisor(): Promise<void> {
    if (!this.daemonOnline) {
      this.setText("job-progress-text", "Gate Advisor requires connected OpenMold daemon.");
      return;
    }
    this.setText("job-progress-text", "Running Gate Advisor…");
    const res = await fetch(`${this.daemonBaseUrl}/api/opt/gate-advisor`, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ geometry: this.buildGeometryPayload(), multi_gate_counts: [2] }),
    });
    if (!res.ok) return;
    const data = (await res.json()) as {
      best_single_gate: { position: number[]; score: number };
      node_scores: number[];
    };
    const pos = data.best_single_gate.position;
    this.gates = [{ x: pos[0], y: pos[1], z: pos[2], diameter_mm: 2.2, valve_open_time_s: 0.0 }];
    this.viewport.setGates(this.gates);
    this.renderGateList();
    if (this.activeFields) {
      this.activeFields.gate_suitability = data.node_scores;
      this.getEl<HTMLSelectElement>("field-select").value = "gate_suitability";
      this.applyActiveFieldToViewport();
    }
    this.setText("job-progress-text", `Optimal gate placed (score ${data.best_single_gate.score.toFixed(3)})`);
  }

  public async submitSimulationJob(): Promise<void> {
    if (!this.daemonOnline) {
      this.setText("job-progress-text", "Daemon offline — rendering local synthetic preview.");
      this.loadLocalPreviewScene();
      return;
    }

    const materialId = this.getEl<HTMLSelectElement>("material-select").value || "generic-abs-v1";
    const reqBody = {
      name: `Studio Job (${materialId})`,
      material_id: materialId,
      geometry: this.buildGeometryPayload(),
      gates: this.gates,
      process: {
        T_melt_K: Number(this.getEl<HTMLInputElement>("proc-tmelt").value) + 273.15,
        T_mold_K: Number(this.getEl<HTMLInputElement>("proc-tmold").value) + 273.15,
        t_fill_s: Number(this.getEl<HTMLInputElement>("proc-tfill").value),
        P_pack_MPa: Number(this.getEl<HTMLInputElement>("proc-ppack").value),
        t_pack_s: Number(this.getEl<HTMLInputElement>("proc-tpack").value),
        t_cool_s: Number(this.getEl<HTMLInputElement>("proc-tcool").value),
        vp_switch_pct: Number(this.getEl<HTMLInputElement>("proc-vp").value),
        max_clamp_kN: Number(this.getEl<HTMLInputElement>("proc-clamp").value),
        n_steps: 28,
        step_delay_s: 0.04,
      },
      run_warpage: true,
    };

    this.telemetryHistory = [];
    this.drawTelemetryChart();
    this.setText("job-progress-text", "Submitting simulation job…");

    const res = await fetch(`${this.daemonBaseUrl}/api/jobs`, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(reqBody),
    });
    if (!res.ok) {
      this.setText("job-progress-text", `Submission failed (HTTP ${res.status})`);
      return;
    }
    const created = (await res.json()) as { job_id: string; ws_url: string };
    this.streamJobTelemetry(created.job_id, created.ws_url);
  }

  private streamJobTelemetry(jobId: string, wsPath: string): void {
    this.activeWs?.close();
    const wsUrl = this.daemonBaseUrl.replace(/^http/, "ws") + wsPath;
    const ws = new WebSocket(wsUrl);
    this.activeWs = ws;

    ws.onmessage = (event) => {
      const msg = JSON.parse(String(event.data)) as TelemetryFrame;
      if (msg.type === "telemetry") {
        this.telemetryHistory.push(msg);
        this.setText("telemetry-stage", msg.stage);
        this.setText("live-fill", `${msg.fill_pct.toFixed(1)}%`);
        this.setText("live-pressure", `${msg.injection_pressure_MPa.toFixed(1)} MPa`);
        this.setText("live-clamp", `${msg.clamp_force_kN.toFixed(1)} kN`);
        this.setText("job-progress-text", `${msg.stage} ${msg.progress_pct.toFixed(0)}% (t=${msg.time_s.toFixed(2)}s)`);
        this.drawTelemetryChart();
        if (msg.surface_fields?.fill_fraction && this.activeMesh) {
          const range = this.viewport.updateScalarField(msg.surface_fields.fill_fraction);
          this.updateColorbar("Live Fill Fraction", range.min, range.max);
        }
      } else if (msg.type === "completed") {
        this.setText("telemetry-stage", "Completed");
        this.setText("job-progress-text", `Job ${jobId} completed`);
        void this.loadJobResults(jobId);
      }
    };
  }

  private async loadJobResults(jobId: string): Promise<void> {
    const res = await fetch(`${this.daemonBaseUrl}/api/jobs/${jobId}/results`);
    if (!res.ok) return;
    const results = (await res.json()) as JobResultsResponse;
    this.activeMesh = results.mesh;
    this.activeFields = results.fields;
    this.telemetryHistory = results.telemetry_history;
    this.drawTelemetryChart();

    this.setText("kpi-pressure", `${results.summary.peak_pressure_MPa.toFixed(1)} MPa`);
    this.setText("kpi-clamp", `${results.summary.peak_clamp_force_kN.toFixed(1)} kN`);
    this.setText("kpi-warp", `${results.summary.max_warpage_mm.toFixed(3)} mm`);
    this.setText("kpi-flatness", `${results.summary.flatness_mm.toFixed(3)} mm`);

    this.viewport.setMesh(results.mesh, results.fields.fill_time_s, results.fields.warpage_xyz_mm, false);
    this.applyActiveFieldToViewport();
  }

  private applyActiveFieldToViewport(): void {
    if (!this.activeFields) return;
    const fieldName = this.getEl<HTMLSelectElement>("field-select").value as FieldName;
    const values = this.activeFields[fieldName] ?? this.activeFields.fill_time_s;
    const range = this.viewport.updateScalarField(values, this.activeFields.warpage_xyz_mm);
    this.updateColorbar(FIELD_LABELS[fieldName], range.min, range.max);
  }

  private updateColorbar(title: string, minVal: number, maxVal: number): void {
    this.setText("colorbar-title", title);
    this.setText("colorbar-min", minVal.toFixed(2));
    this.setText("colorbar-max", maxVal.toFixed(2));
  }

  private drawTelemetryChart(): void {
    const canvas = this.getEl<HTMLCanvasElement>("telemetry-chart");
    const ctx = canvas.getContext("2d");
    if (!ctx) return;
    const w = canvas.width;
    const h = canvas.height;
    ctx.clearRect(0, 0, w, h);

    // Subtle engineering grid
    ctx.strokeStyle = "#1e293b";
    ctx.lineWidth = 1;
    for (let i = 1; i <= 4; i++) {
      const y = (h / 5) * i;
      ctx.beginPath();
      ctx.moveTo(0, y);
      ctx.lineTo(w, y);
      ctx.stroke();
    }

    if (this.telemetryHistory.length < 2) {
      ctx.fillStyle = "#64748b";
      ctx.font = "11px sans-serif";
      ctx.fillText("Run a simulation to stream Fill / Pressure / Clamp telemetry", 14, h * 0.5);
      return;
    }

    const pts = this.telemetryHistory;
    const maxT = Math.max(pts[pts.length - 1].time_s, 0.1);
    const maxP = Math.max(...pts.map((p) => p.injection_pressure_MPa), 20);
    const maxF = Math.max(...pts.map((p) => p.clamp_force_kN), 20);
    const pad = 12;

    const plotSeries = (color: string, getter: (p: TelemetryPoint) => number, maxVal: number) => {
      ctx.strokeStyle = color;
      ctx.lineWidth = 2;
      ctx.beginPath();
      pts.forEach((p, idx) => {
        const x = pad + (p.time_s / maxT) * (w - 2 * pad);
        const y = h - pad - (getter(p) / maxVal) * (h - 2 * pad);
        if (idx === 0) ctx.moveTo(x, y);
        else ctx.lineTo(x, y);
      });
      ctx.stroke();
    };

    plotSeries("#38bdf8", (p) => p.fill_pct, 100);
    plotSeries("#f59e0b", (p) => p.injection_pressure_MPa, maxP);
    plotSeries("#22c55e", (p) => p.clamp_force_kN, maxF);

    ctx.font = "10px monospace";
    ctx.fillStyle = "#38bdf8";
    ctx.fillText("Fill %", 10, 14);
    ctx.fillStyle = "#f59e0b";
    ctx.fillText("Pressure", 60, 14);
    ctx.fillStyle = "#22c55e";
    ctx.fillText("Clamp", 125, 14);
  }

  private loadLocalPreviewScene(): void {
    const nx = 14;
    const ny = 10;
    const lx = 0.12;
    const ly = 0.08;
    const verts: number[][] = [];
    const faces: number[][] = [];
    const fillTime: number[] = [];
    const pressure: number[] = [];
    const temp: number[] = [];
    const frozen: number[] = [];
    const warpXyz: number[][] = [];
    const warpMag: number[] = [];

    for (let i = 0; i <= nx; i++) {
      for (let j = 0; j <= ny; j++) {
        const x = (i / nx) * lx;
        const y = (j / ny) * ly;
        verts.push([x, y, 0.0]);
        const rx = (x - lx * 0.5) / (lx * 0.5);
        const ry = (y - ly * 0.5) / (ly * 0.5);
        const r = Math.min(1, Math.hypot(rx, ry) / Math.SQRT2);
        fillTime.push(r * 1.4);
        pressure.push(68 * (1 - 0.85 * r));
        temp.push(513 - 24 * r);
        frozen.push(0.18 + 0.35 * r);
        const wx = -0.35 * rx;
        const wy = -0.45 * ry;
        const wz = 1.15 * (rx * rx - 0.65 * ry * ry);
        warpXyz.push([wx, wy, wz]);
        warpMag.push(Math.hypot(wx, wy, wz));
      }
    }

    const stride = ny + 1;
    for (let i = 0; i < nx; i++) {
      for (let j = 0; j < ny; j++) {
        const a = i * stride + j;
        const b = (i + 1) * stride + j;
        const c = (i + 1) * stride + (j + 1);
        const d = i * stride + (j + 1);
        faces.push([a, b, c], [a, c, d]);
      }
    }

    this.activeMesh = { vertices: verts, faces };
    this.activeFields = {
      fill_time_s: fillTime,
      pressure_MPa: pressure,
      temperature_K: temp,
      frozen_layer_frac: frozen,
      warpage_xyz_mm: warpXyz,
      warpage_mag_mm: warpMag,
    };
    this.viewport.setMesh(this.activeMesh, fillTime, warpXyz, true);
    this.viewport.setGates(this.gates);
    this.applyActiveFieldToViewport();
  }
}
