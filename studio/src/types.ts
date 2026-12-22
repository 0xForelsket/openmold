// Copyright 2026 OpenMold Contributors
// SPDX-License-Identifier: Apache-2.0

/** Shared TypeScript interfaces matching server/daemon.py REST & WebSocket payloads. */

export interface MaterialSummary {
  id: string;
  name: string;
  family: string;
  polymer_class: string;
  filler: { type: string; weight_fraction: number; aspect_ratio?: number } | null;
  validation_status: string;
  rheology_model: string;
  power_law_n: number;
  processing_window: {
    melt_temp_K?: [number, number];
    mold_temp_K?: [number, number];
    eject_temp_K?: number;
  };
}

export interface GatePoint {
  x: number;
  y: number;
  z: number;
  diameter_mm: number;
  valve_open_time_s: number;
}

export interface SurfaceMeshData {
  vertices: number[][];
  faces: number[][];
  normals?: number[][];
}

export interface SimulationFields {
  fill_time_s: number[];
  pressure_MPa: number[];
  temperature_K: number[];
  frozen_layer_frac: number[];
  warpage_xyz_mm: number[][];
  warpage_mag_mm: number[];
  gate_suitability?: number[];
}

export interface TelemetryPoint {
  step: number;
  stage: string;
  time_s: number;
  fill_pct: number;
  injection_pressure_MPa: number;
  clamp_force_kN: number;
  max_temp_K: number;
}

export interface TelemetryFrame extends TelemetryPoint {
  type: "telemetry" | "completed" | "error" | "cancelled";
  job_id: string;
  solver_backend?: string;
  total_steps: number;
  progress_pct: number;
  surface_fields?: {
    stride: number;
    fill_fraction: number[];
    pressure_MPa: number[];
    temperature_K: number[];
    warpage_mag_mm: number[];
  };
  summary?: JobSummary;
  error?: string;
}

export interface JobSummary {
  solver_backend?: string;
  fill_time_s: number;
  cycle_time_s: number;
  peak_pressure_MPa: number;
  peak_clamp_force_kN: number;
  max_warpage_mm: number;
  rms_warpage_mm: number;
  flatness_mm: number;
  weld_line_edges: number;
  short_shot: boolean;
  clamp_limit_exceeded: boolean;
}

export interface JobResultsResponse {
  job_id: string;
  name: string;
  material_id: string;
  solver_backend?: string;
  cpp_solver_metrics?: Record<string, unknown>;
  gate_nodes: number[];
  gate_positions: number[][];
  mesh: SurfaceMeshData;
  fields: SimulationFields;
  telemetry_history: TelemetryPoint[];
  summary: JobSummary;
}

export type FieldName =
  | "fill_time_s"
  | "pressure_MPa"
  | "temperature_K"
  | "frozen_layer_frac"
  | "warpage_mag_mm"
  | "gate_suitability";

export type CameraPreset = "iso" | "top" | "front" | "right" | "reset";
