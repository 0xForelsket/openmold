// Copyright 2026 OpenMold Contributors
// SPDX-License-Identifier: Apache-2.0

/**
 * OpenMold WebGPU 3D Scientific Viewport.
 *
 * Features:
 * - Native WGSL vertex & fragment shaders for 3D lit surface meshes
 * - Four scientific colormaps (Turbo, Viridis, Thermal Inferno, Coolwarm) in WGSL
 * - GPU-accelerated animated exaggerated warpage displacement
 * - Optional nominal CAD wireframe ghost overlay
 * - Interactive Orbit / Pan / Zoom spherical camera & preset views
 * - Möller-Trumbore ray-triangle picking for click-to-place injection gates
 * - Graceful Canvas2D projection fallback when WebGPU is unavailable
 */

import type { CameraPreset, GatePoint, SurfaceMeshData } from "./types";

export const SURFACE_WGSL = /* wgsl */ `
struct Uniforms {
  viewProj : mat4x4<f32>,
  model : mat4x4<f32>,
  cameraPos : vec4<f32>,
  // x = warpScale, y = warpPhase [0..1], z = fieldMin, w = fieldMax
  fieldParams : vec4<f32>,
  // x = colormapId (0..3), y = ambientStrength, z = isGhostOverlay, w = timeSec
  renderFlags : vec4<f32>,
};

@group(0) @binding(0) var<uniform> u : Uniforms;

struct VertexIn {
  @location(0) position : vec3<f32>,
  @location(1) normal : vec3<f32>,
  @location(2) displacement : vec3<f32>,
  @location(3) scalarValue : f32,
};

struct VertexOut {
  @builtin(position) clipPos : vec4<f32>,
  @location(0) worldPos : vec3<f32>,
  @location(1) worldNormal : vec3<f32>,
  @location(2) scalarNorm : f32,
};

fn colormapTurbo(tIn : f32) -> vec3<f32> {
  let t = clamp(tIn, 0.0, 1.0);
  let r = clamp(0.1357 + t * (4.6154 + t * (-42.6603 + t * (132.1311 + t * (-152.9424 + t * 59.2864)))), 0.0, 1.0);
  let g = clamp(0.0914 + t * (2.1942 + t * (4.8430 + t * (-14.1850 + t * (4.2773 + t * 2.8296)))), 0.0, 1.0);
  let b = clamp(0.1067 + t * (12.6419 + t * (-60.5820 + t * (110.3628 + t * (-89.9031 + t * 27.3482)))), 0.0, 1.0);
  return vec3<f32>(r, g, b);
}

fn colormapViridis(tIn : f32) -> vec3<f32> {
  let t = clamp(tIn, 0.0, 1.0);
  let c0 = vec3<f32>(0.267, 0.005, 0.329);
  let c1 = vec3<f32>(0.229, 0.322, 0.545);
  let c2 = vec3<f32>(0.128, 0.566, 0.551);
  let c3 = vec3<f32>(0.369, 0.789, 0.383);
  let c4 = vec3<f32>(0.993, 0.906, 0.144);
  if (t < 0.25) { return mix(c0, c1, t * 4.0); }
  if (t < 0.50) { return mix(c1, c2, (t - 0.25) * 4.0); }
  if (t < 0.75) { return mix(c2, c3, (t - 0.50) * 4.0); }
  return mix(c3, c4, (t - 0.75) * 4.0);
}

fn colormapThermal(tIn : f32) -> vec3<f32> {
  let t = clamp(tIn, 0.0, 1.0);
  let c0 = vec3<f32>(0.02, 0.02, 0.08);
  let c1 = vec3<f32>(0.38, 0.06, 0.45);
  let c2 = vec3<f32>(0.82, 0.24, 0.22);
  let c3 = vec3<f32>(0.99, 0.68, 0.12);
  let c4 = vec3<f32>(0.99, 0.98, 0.78);
  if (t < 0.25) { return mix(c0, c1, t * 4.0); }
  if (t < 0.50) { return mix(c1, c2, (t - 0.25) * 4.0); }
  if (t < 0.75) { return mix(c2, c3, (t - 0.50) * 4.0); }
  return mix(c3, c4, (t - 0.75) * 4.0);
}

fn colormapCoolwarm(tIn : f32) -> vec3<f32> {
  let t = clamp(tIn, 0.0, 1.0);
  let lo = vec3<f32>(0.230, 0.299, 0.754);
  let mid = vec3<f32>(0.865, 0.865, 0.865);
  let hi = vec3<f32>(0.706, 0.016, 0.150);
  if (t < 0.5) { return mix(lo, mid, t * 2.0); }
  return mix(mid, hi, (t - 0.5) * 2.0);
}

@vertex
fn vs_main(v : VertexIn) -> VertexOut {
  var out : VertexOut;
  let dispFactor = select(u.fieldParams.x * u.fieldParams.y, 0.0, u.renderFlags.z > 0.5);
  let displacedLocal = v.position + v.displacement * dispFactor;
  let worldPos4 = u.model * vec4<f32>(displacedLocal, 1.0);
  out.clipPos = u.viewProj * worldPos4;
  out.worldPos = worldPos4.xyz;
  out.worldNormal = normalize((u.model * vec4<f32>(v.normal, 0.0)).xyz);

  let span = max(u.fieldParams.w - u.fieldParams.z, 1e-6);
  out.scalarNorm = clamp((v.scalarValue - u.fieldParams.z) / span, 0.0, 1.0);
  return out;
}

@fragment
fn fs_main(inFrag : VertexOut) -> @location(0) vec4<f32> {
  if (u.renderFlags.z > 0.5) {
    // Nominal CAD ghost wireframe overlay
    return vec4<f32>(0.45, 0.78, 1.0, 0.42);
  }

  let cmap = i32(round(u.renderFlags.x));
  var baseColor = colormapTurbo(inFrag.scalarNorm);
  if (cmap == 1) {
    baseColor = colormapViridis(inFrag.scalarNorm);
  } else if (cmap == 2) {
    baseColor = colormapThermal(inFrag.scalarNorm);
  } else if (cmap == 3) {
    baseColor = colormapCoolwarm(inFrag.scalarNorm);
  }

  let V = normalize(u.cameraPos.xyz - inFrag.worldPos);
  var N = normalize(inFrag.worldNormal);
  // Two-sided CAD shading for thin-wall open shells
  if (dot(N, V) < 0.0) {
    N = -N;
  }

  let keyDir = normalize(vec3<f32>(0.55, 0.35, 0.85));
  let fillDir = normalize(vec3<f32>(-0.70, -0.45, 0.55));
  let H = normalize(keyDir + V);

  let diffKey = max(dot(N, keyDir), 0.0);
  let diffFill = max(dot(N, fillDir), 0.0) * 0.32;
  let spec = pow(max(dot(N, H), 0.0), 42.0) * 0.24;
  let rim = pow(1.0 - max(dot(N, V), 0.0), 3.0) * 0.14;

  let ambient = u.renderFlags.y;
  let lit = baseColor * (ambient + 0.72 * diffKey + diffFill) + vec3<f32>(spec + rim * 0.6);
  return vec4<f32>(clamp(lit, vec3<f32>(0.0), vec3<f32>(1.0)), 1.0);
}
`;

type Vec3 = [number, number, number];

function sub3(a: Vec3, b: Vec3): Vec3 {
  return [a[0] - b[0], a[1] - b[1], a[2] - b[2]];
}
function add3(a: Vec3, b: Vec3): Vec3 {
  return [a[0] + b[0], a[1] + b[1], a[2] + b[2]];
}
function scale3(a: Vec3, s: number): Vec3 {
  return [a[0] * s, a[1] * s, a[2] * s];
}
function dot3(a: Vec3, b: Vec3): number {
  return a[0] * b[0] + a[1] * b[1] + a[2] * b[2];
}
function cross3(a: Vec3, b: Vec3): Vec3 {
  return [
    a[1] * b[2] - a[2] * b[1],
    a[2] * b[0] - a[0] * b[2],
    a[0] * b[1] - a[1] * b[0],
  ];
}
function norm3(a: Vec3): Vec3 {
  const len = Math.hypot(a[0], a[1], a[2]) || 1.0;
  return [a[0] / len, a[1] / len, a[2] / len];
}

function mat4Identity(): Float32Array {
  const m = new Float32Array(16);
  m[0] = 1;
  m[5] = 1;
  m[10] = 1;
  m[15] = 1;
  return m;
}

function mat4Multiply(a: Float32Array, b: Float32Array): Float32Array {
  const out = new Float32Array(16);
  for (let c = 0; c < 4; c++) {
    for (let r = 0; r < 4; r++) {
      out[c * 4 + r] =
        a[0 * 4 + r] * b[c * 4 + 0] +
        a[1 * 4 + r] * b[c * 4 + 1] +
        a[2 * 4 + r] * b[c * 4 + 2] +
        a[3 * 4 + r] * b[c * 4 + 3];
    }
  }
  return out;
}

function mat4PerspectiveZO(fovYRad: number, aspect: number, near: number, far: number): Float32Array {
  const f = 1.0 / Math.tan(fovYRad * 0.5);
  const out = new Float32Array(16);
  out[0] = f / Math.max(aspect, 1e-4);
  out[5] = f;
  out[10] = far / (near - far);
  out[11] = -1;
  out[14] = (near * far) / (near - far);
  return out;
}

function mat4LookAt(eye: Vec3, target: Vec3, up: Vec3): Float32Array {
  const z = norm3(sub3(eye, target));
  const x = norm3(cross3(up, z));
  const y = cross3(z, x);
  const out = new Float32Array(16);
  out[0] = x[0];
  out[4] = x[1];
  out[8] = x[2];
  out[12] = -dot3(x, eye);
  out[1] = y[0];
  out[5] = y[1];
  out[9] = y[2];
  out[13] = -dot3(y, eye);
  out[2] = z[0];
  out[6] = z[1];
  out[10] = z[2];
  out[14] = -dot3(z, eye);
  out[15] = 1;
  return out;
}

export class WebGPUViewport {
  private canvas: HTMLCanvasElement;
  private device: GPUDevice | null = null;
  private context: GPUCanvasContext | null = null;
  private ctx2d: CanvasRenderingContext2D | null = null;
  private format: GPUTextureFormat = "bgra8unorm";
  private surfacePipeline: GPURenderPipeline | null = null;
  private ghostPipeline: GPURenderPipeline | null = null;
  private uniformBuffer: GPUBuffer | null = null;
  private ghostUniformBuffer: GPUBuffer | null = null;
  private bindGroup: GPUBindGroup | null = null;
  private ghostBindGroup: GPUBindGroup | null = null;
  private vertexBuffer: GPUBuffer | null = null;
  private indexBuffer: GPUBuffer | null = null;
  private wireframeIndexBuffer: GPUBuffer | null = null;
  private depthTexture: GPUTexture | null = null;

  private vertices: number[][] = [];
  private faces: number[][] = [];
  private normals: number[][] = [];
  private displacements: number[][] = [];
  private scalars: number[] = [];
  private indexCount = 0;
  private wireframeCount = 0;

  // Interactive camera (spherical around target)
  private target: Vec3 = [0.06, 0.04, 0.0];
  private yaw = 0.72;
  private pitch = 0.62;
  private distance = 0.22;
  private isDragging = false;
  private dragMode: "orbit" | "pan" = "orbit";
  private lastPointer = { x: 0, y: 0 };

  // Display state
  private warpScale = 8.0;
  private animateWarp = true;
  private showNominalGhost = true;
  private colormapId = 0;
  private fieldMin = 0.0;
  private fieldMax = 1.0;
  private gates: GatePoint[] = [];
  private pickMode = false;
  private onPickCallback: ((pt: Vec3) => void) | null = null;
  private animFrameId = 0;
  private startTimeMs = performance.now();
  public backendName = "Initializing";

  constructor(canvas: HTMLCanvasElement) {
    this.canvas = canvas;
    this.bindInputEvents();
  }

  public async init(): Promise<string> {
    this.resizeCanvas();
    const ro = new ResizeObserver(() => this.resizeCanvas());
    ro.observe(this.canvas);

    if (navigator.gpu) {
      try {
        const adapter = await navigator.gpu.requestAdapter({ powerPreference: "high-performance" });
        if (adapter) {
          this.device = await adapter.requestDevice();
          this.context = this.canvas.getContext("webgpu") as unknown as GPUCanvasContext | null;
          if (this.context) {
            this.format = navigator.gpu.getPreferredCanvasFormat();
            this.context.configure({
              device: this.device,
              format: this.format,
              alphaMode: "premultiplied",
            });
            this.initPipelines();
            this.backendName = "WebGPU Hardware";
            this.startLoop();
            return this.backendName;
          }
        }
      } catch {
        this.device = null;
      }
    }

    // Fallback to Canvas2D projection renderer so non-WebGPU browsers still work cleanly
    this.ctx2d = this.canvas.getContext("2d");
    this.backendName = "Canvas2D Software Fallback";
    this.startLoop();
    return this.backendName;
  }

  private initPipelines(): void {
    if (!this.device) return;
    const shaderModule = this.device.createShaderModule({
      label: "openmold-surface-wgsl",
      code: SURFACE_WGSL,
    });

    const vertexBufferLayout = {
      arrayStride: 10 * 4, // pos(3) + normal(3) + disp(3) + scalar(1)
      attributes: [
        { shaderLocation: 0, offset: 0, format: "float32x3" },
        { shaderLocation: 1, offset: 12, format: "float32x3" },
        { shaderLocation: 2, offset: 24, format: "float32x3" },
        { shaderLocation: 3, offset: 36, format: "float32" },
      ],
    };

    this.surfacePipeline = this.device.createRenderPipeline({
      label: "openmold-lit-surface",
      layout: "auto",
      vertex: { module: shaderModule, entryPoint: "vs_main", buffers: [vertexBufferLayout] },
      fragment: {
        module: shaderModule,
        entryPoint: "fs_main",
        targets: [{ format: this.format }],
      },
      primitive: { topology: "triangle-list", cullMode: "none" },
      depthStencil: { format: "depth24plus", depthWriteEnabled: true, depthCompare: "less" },
    });

    this.ghostPipeline = this.device.createRenderPipeline({
      label: "openmold-nominal-ghost",
      layout: "auto",
      vertex: { module: shaderModule, entryPoint: "vs_main", buffers: [vertexBufferLayout] },
      fragment: {
        module: shaderModule,
        entryPoint: "fs_main",
        targets: [
          {
            format: this.format,
            blend: {
              color: { srcFactor: "src-alpha", dstFactor: "one-minus-src-alpha", operation: "add" },
              alpha: { srcFactor: "one", dstFactor: "one-minus-src-alpha", operation: "add" },
            },
          },
        ],
      },
      primitive: { topology: "line-list" },
      depthStencil: { format: "depth24plus", depthWriteEnabled: false, depthCompare: "less-equal" },
    });

    // Uniform struct size: 2 * 64 + 3 * 16 = 176 bytes
    this.uniformBuffer = this.device.createBuffer({
      size: 176,
      usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST,
    });
    this.ghostUniformBuffer = this.device.createBuffer({
      size: 176,
      usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST,
    });

    this.bindGroup = this.device.createBindGroup({
      layout: this.surfacePipeline.getBindGroupLayout(0),
      entries: [{ binding: 0, resource: { buffer: this.uniformBuffer } }],
    });
    this.ghostBindGroup = this.device.createBindGroup({
      layout: this.ghostPipeline.getBindGroupLayout(0),
      entries: [{ binding: 0, resource: { buffer: this.ghostUniformBuffer } }],
    });
  }

  public setMesh(
    mesh: SurfaceMeshData,
    scalars?: number[],
    warpageMm?: number[][],
    recenter = true
  ): void {
    this.vertices = mesh.vertices;
    this.faces = mesh.faces;
    this.normals = mesh.normals ?? this.computeVertexNormals(mesh.vertices, mesh.faces);
    this.scalars = scalars ?? new Array(mesh.vertices.length).fill(0.5);
    this.displacements =
      warpageMm?.map((d) => [d[0] * 1e-3, d[1] * 1e-3, d[2] * 1e-3]) ??
      mesh.vertices.map(() => [0, 0, 0]);

    this.updateScalarRange();
    if (recenter && this.vertices.length > 0) {
      this.fitCameraToMesh();
    }
    this.uploadGpuBuffers();
  }

  public updateScalarField(scalars: number[], warpageMm?: number[][]): { min: number; max: number } {
    if (scalars.length === this.vertices.length) {
      this.scalars = scalars;
    }
    if (warpageMm && warpageMm.length === this.vertices.length) {
      this.displacements = warpageMm.map((d) => [d[0] * 1e-3, d[1] * 1e-3, d[2] * 1e-3]);
    }
    this.updateScalarRange();
    this.uploadVertexData();
    return { min: this.fieldMin, max: this.fieldMax };
  }

  public setDisplayOptions(opts: {
    warpScale?: number;
    animateWarp?: boolean;
    showNominalGhost?: boolean;
    colormapId?: number;
  }): void {
    if (opts.warpScale !== undefined) this.warpScale = opts.warpScale;
    if (opts.animateWarp !== undefined) this.animateWarp = opts.animateWarp;
    if (opts.showNominalGhost !== undefined) this.showNominalGhost = opts.showNominalGhost;
    if (opts.colormapId !== undefined) this.colormapId = opts.colormapId;
  }

  public setGates(gates: GatePoint[]): void {
    this.gates = gates;
  }

  public setPickMode(enabled: boolean, onPick?: (pt: Vec3) => void): void {
    this.pickMode = enabled;
    if (onPick) this.onPickCallback = onPick;
    this.canvas.classList.toggle("picking", enabled);
  }

  public setCameraPreset(preset: CameraPreset): void {
    switch (preset) {
      case "iso":
      case "reset":
        this.yaw = 0.72;
        this.pitch = 0.62;
        this.fitCameraToMesh();
        break;
      case "top":
        this.yaw = 0.0;
        this.pitch = 1.52;
        break;
      case "front":
        this.yaw = 0.0;
        this.pitch = 0.05;
        break;
      case "right":
        this.yaw = Math.PI * 0.5;
        this.pitch = 0.05;
        break;
    }
  }

  private fitCameraToMesh(): void {
    if (this.vertices.length === 0) return;
    let minX = Infinity, minY = Infinity, minZ = Infinity;
    let maxX = -Infinity, maxY = -Infinity, maxZ = -Infinity;
    for (const v of this.vertices) {
      if (v[0] < minX) minX = v[0];
      if (v[1] < minY) minY = v[1];
      if (v[2] < minZ) minZ = v[2];
      if (v[0] > maxX) maxX = v[0];
      if (v[1] > maxY) maxY = v[1];
      if (v[2] > maxZ) maxZ = v[2];
    }
    this.target = [(minX + maxX) * 0.5, (minY + maxY) * 0.5, (minZ + maxZ) * 0.5];
    const diag = Math.hypot(maxX - minX, maxY - minY, maxZ - minZ);
    this.distance = Math.max(diag * 1.65, 0.05);
  }

  private updateScalarRange(): void {
    let lo = Infinity;
    let hi = -Infinity;
    for (const v of this.scalars) {
      if (Number.isFinite(v)) {
        if (v < lo) lo = v;
        if (v > hi) hi = v;
      }
    }
    if (!Number.isFinite(lo) || !Number.isFinite(hi)) {
      this.fieldMin = 0;
      this.fieldMax = 1;
    } else if (Math.abs(hi - lo) < 1e-9) {
      this.fieldMin = lo;
      this.fieldMax = lo + 1e-3;
    } else {
      this.fieldMin = lo;
      this.fieldMax = hi;
    }
  }

  private computeVertexNormals(verts: number[][], faces: number[][]): number[][] {
    const acc = verts.map(() => [0, 0, 0]);
    for (const f of faces) {
      const p0 = verts[f[0]] as Vec3;
      const p1 = verts[f[1]] as Vec3;
      const p2 = verts[f[2]] as Vec3;
      const n = cross3(sub3(p1, p0), sub3(p2, p0));
      for (const idx of f) {
        acc[idx][0] += n[0];
        acc[idx][1] += n[1];
        acc[idx][2] += n[2];
      }
    }
    return acc.map((n) => norm3(n as Vec3));
  }

  private uploadGpuBuffers(): void {
    if (!this.device || this.vertices.length === 0 || this.faces.length === 0) return;

    this.vertexBuffer?.destroy();
    this.indexBuffer?.destroy();
    this.wireframeIndexBuffer?.destroy();

    const nVerts = this.vertices.length;
    this.vertexBuffer = this.device.createBuffer({
      size: nVerts * 10 * 4,
      usage: GPUBufferUsage.VERTEX | GPUBufferUsage.COPY_DST,
    });
    this.uploadVertexData();

    const triIndices = new Uint32Array(this.faces.length * 3);
    const wireIndices = new Uint32Array(this.faces.length * 6);
    let ti = 0;
    let wi = 0;
    for (const f of this.faces) {
      triIndices[ti++] = f[0];
      triIndices[ti++] = f[1];
      triIndices[ti++] = f[2];
      wireIndices[wi++] = f[0];
      wireIndices[wi++] = f[1];
      wireIndices[wi++] = f[1];
      wireIndices[wi++] = f[2];
      wireIndices[wi++] = f[2];
      wireIndices[wi++] = f[0];
    }
    this.indexCount = triIndices.length;
    this.wireframeCount = wireIndices.length;

    this.indexBuffer = this.device.createBuffer({
      size: triIndices.byteLength,
      usage: GPUBufferUsage.INDEX | GPUBufferUsage.COPY_DST,
    });
    this.device.queue.writeBuffer(this.indexBuffer, 0, triIndices);

    this.wireframeIndexBuffer = this.device.createBuffer({
      size: wireIndices.byteLength,
      usage: GPUBufferUsage.INDEX | GPUBufferUsage.COPY_DST,
    });
    this.device.queue.writeBuffer(this.wireframeIndexBuffer, 0, wireIndices);
  }

  private uploadVertexData(): void {
    if (!this.device || !this.vertexBuffer || this.vertices.length === 0) return;
    const nVerts = this.vertices.length;
    const data = new Float32Array(nVerts * 10);
    for (let i = 0; i < nVerts; i++) {
      const off = i * 10;
      const p = this.vertices[i];
      const n = this.normals[i] ?? [0, 0, 1];
      const d = this.displacements[i] ?? [0, 0, 0];
      data[off + 0] = p[0];
      data[off + 1] = p[1];
      data[off + 2] = p[2];
      data[off + 3] = n[0];
      data[off + 4] = n[1];
      data[off + 5] = n[2];
      data[off + 6] = d[0];
      data[off + 7] = d[1];
      data[off + 8] = d[2];
      data[off + 9] = this.scalars[i] ?? 0;
    }
    this.device.queue.writeBuffer(this.vertexBuffer, 0, data);
  }

  private resizeCanvas(): void {
    const dpr = Math.min(window.devicePixelRatio || 1, 2);
    const w = Math.max(1, Math.floor(this.canvas.clientWidth * dpr));
    const h = Math.max(1, Math.floor(this.canvas.clientHeight * dpr));
    if (this.canvas.width !== w || this.canvas.height !== h) {
      this.canvas.width = w;
      this.canvas.height = h;
      if (this.device) {
        this.depthTexture?.destroy();
        this.depthTexture = this.device.createTexture({
          size: [w, h],
          format: "depth24plus",
          usage: GPUTextureUsage.RENDER_ATTACHMENT,
        });
      }
    }
  }

  private cameraEye(): Vec3 {
    const cp = Math.cos(this.pitch);
    return [
      this.target[0] + this.distance * cp * Math.sin(this.yaw),
      this.target[1] - this.distance * cp * Math.cos(this.yaw),
      this.target[2] + this.distance * Math.sin(this.pitch),
    ];
  }

  private buildCameraMatrices(): { eye: Vec3; viewProj: Float32Array } {
    const eye = this.cameraEye();
    const aspect = this.canvas.width / Math.max(1, this.canvas.height);
    const proj = mat4PerspectiveZO((42 * Math.PI) / 180, aspect, 0.001, 20.0);
    const view = mat4LookAt(eye, this.target, [0, 0, 1]);
    return { eye, viewProj: mat4Multiply(proj, view) };
  }

  private startLoop(): void {
    const render = () => {
      this.animFrameId = requestAnimationFrame(render);
      const elapsed = (performance.now() - this.startTimeMs) * 0.001;
      const warpPhase = this.animateWarp ? 0.5 - 0.5 * Math.cos(elapsed * 2.1) : 1.0;

      if (this.device && this.context && this.surfacePipeline) {
        this.renderWebGPU(elapsed, warpPhase);
      } else if (this.ctx2d) {
        this.renderCanvas2DFallback(warpPhase);
      }
    };
    render();
  }

  private renderWebGPU(elapsedSec: number, warpPhase: number): void {
    if (
      !this.device ||
      !this.context ||
      !this.surfacePipeline ||
      !this.ghostPipeline ||
      !this.uniformBuffer ||
      !this.ghostUniformBuffer ||
      !this.bindGroup ||
      !this.ghostBindGroup ||
      !this.vertexBuffer ||
      !this.indexBuffer
    ) {
      return;
    }

    if (!this.depthTexture) {
      this.depthTexture = this.device.createTexture({
        size: [Math.max(1, this.canvas.width), Math.max(1, this.canvas.height)],
        format: "depth24plus",
        usage: GPUTextureUsage.RENDER_ATTACHMENT,
      });
    }

    const { eye, viewProj } = this.buildCameraMatrices();
    const model = mat4Identity();

    const writeUniforms = (buf: GPUBuffer, isGhost: boolean) => {
      const u = new Float32Array(44);
      u.set(viewProj, 0);
      u.set(model, 16);
      u.set([eye[0], eye[1], eye[2], 1.0], 32);
      u.set([this.warpScale, warpPhase, this.fieldMin, this.fieldMax], 36);
      u.set([this.colormapId, 0.22, isGhost ? 1.0 : 0.0, elapsedSec], 40);
      this.device!.queue.writeBuffer(buf, 0, u);
    };

    writeUniforms(this.uniformBuffer, false);
    writeUniforms(this.ghostUniformBuffer, true);

    const encoder = this.device.createCommandEncoder();
    const pass = encoder.beginRenderPass({
      colorAttachments: [
        {
          view: this.context.getCurrentTexture().createView(),
          clearValue: { r: 0.045, g: 0.062, b: 0.095, a: 1.0 },
          loadOp: "clear",
          storeOp: "store",
        },
      ],
      depthStencilAttachment: {
        view: this.depthTexture.createView(),
        depthClearValue: 1.0,
        depthLoadOp: "clear",
        depthStoreOp: "store",
      },
    });

    pass.setPipeline(this.surfacePipeline);
    pass.setBindGroup(0, this.bindGroup);
    pass.setVertexBuffer(0, this.vertexBuffer);
    pass.setIndexBuffer(this.indexBuffer, "uint32");
    pass.drawIndexed(this.indexCount);

    if (this.showNominalGhost && this.wireframeIndexBuffer && this.wireframeCount > 0) {
      pass.setPipeline(this.ghostPipeline);
      pass.setBindGroup(0, this.ghostBindGroup);
      pass.setVertexBuffer(0, this.vertexBuffer);
      pass.setIndexBuffer(this.wireframeIndexBuffer, "uint32");
      pass.drawIndexed(this.wireframeCount);
    }

    pass.end();
    this.device.queue.submit([encoder.finish()]);
  }

  private renderCanvas2DFallback(warpPhase: number): void {
    const ctx = this.ctx2d;
    if (!ctx) return;
    const w = this.canvas.width;
    const h = this.canvas.height;
    ctx.clearRect(0, 0, w, h);
    if (this.vertices.length === 0) return;

    const { viewProj } = this.buildCameraMatrices();
    const dispFactor = this.warpScale * warpPhase;
    const span = Math.max(this.fieldMax - this.fieldMin, 1e-6);

    const project = (p: Vec3): [number, number, number] => {
      const cx = viewProj[0] * p[0] + viewProj[4] * p[1] + viewProj[8] * p[2] + viewProj[12];
      const cy = viewProj[1] * p[0] + viewProj[5] * p[1] + viewProj[9] * p[2] + viewProj[13];
      const cz = viewProj[2] * p[0] + viewProj[6] * p[1] + viewProj[10] * p[2] + viewProj[14];
      const cw = viewProj[3] * p[0] + viewProj[7] * p[1] + viewProj[11] * p[2] + viewProj[15];
      const invW = 1.0 / (Math.abs(cw) > 1e-6 ? cw : 1e-6);
      return [(cx * invW * 0.5 + 0.5) * w, (0.5 - cy * invW * 0.5) * h, cz * invW];
    };

    const projected = this.vertices.map((v, i) => {
      const d = this.displacements[i] ?? [0, 0, 0];
      return project([v[0] + d[0] * dispFactor, v[1] + d[1] * dispFactor, v[2] + d[2] * dispFactor]);
    });

    const tris = this.faces
      .map((f) => {
        const a = projected[f[0]];
        const b = projected[f[1]];
        const c = projected[f[2]];
        const depth = (a[2] + b[2] + c[2]) / 3;
        const val = ((this.scalars[f[0]] + this.scalars[f[1]] + this.scalars[f[2]]) / 3 - this.fieldMin) / span;
        return { a, b, c, depth, val };
      })
      .sort((p, q) => q.depth - p.depth);

    for (const tri of tris) {
      const t = Math.max(0, Math.min(1, tri.val));
      const hue = 240 - t * 235;
      ctx.fillStyle = `hsl(${hue}, 82%, 52%)`;
      ctx.beginPath();
      ctx.moveTo(tri.a[0], tri.a[1]);
      ctx.lineTo(tri.b[0], tri.b[1]);
      ctx.lineTo(tri.c[0], tri.c[1]);
      ctx.closePath();
      ctx.fill();
    }

    // Draw gate markers
    ctx.fillStyle = "#facc15";
    ctx.strokeStyle = "#090d16";
    ctx.lineWidth = 2;
    for (const g of this.gates) {
      const gp = project([g.x, g.y, g.z]);
      ctx.beginPath();
      ctx.arc(gp[0], gp[1], 6, 0, Math.PI * 2);
      ctx.fill();
      ctx.stroke();
    }
  }

  private pickSurfacePoint(clientX: number, clientY: number): Vec3 | null {
    if (this.vertices.length === 0 || this.faces.length === 0) return null;
    const rect = this.canvas.getBoundingClientRect();
    const ndcX = ((clientX - rect.left) / rect.width) * 2 - 1;
    const ndcY = 1 - ((clientY - rect.top) / rect.height) * 2;

    const eye = this.cameraEye();
    const forward = norm3(sub3(this.target, eye));
    const right = norm3(cross3(forward, [0, 0, 1]));
    const up = cross3(right, forward);
    const fovY = (42 * Math.PI) / 180;
    const halfH = Math.tan(fovY * 0.5);
    const halfW = halfH * (rect.width / Math.max(1, rect.height));
    const rayDir = norm3(add3(add3(forward, scale3(right, ndcX * halfW)), scale3(up, ndcY * halfH)));

    let bestT = Infinity;
    let hitPt: Vec3 | null = null;
    const eps = 1e-7;

    for (const f of this.faces) {
      const v0 = this.vertices[f[0]] as Vec3;
      const v1 = this.vertices[f[1]] as Vec3;
      const v2 = this.vertices[f[2]] as Vec3;
      const e1 = sub3(v1, v0);
      const e2 = sub3(v2, v0);
      const hVec = cross3(rayDir, e2);
      const det = dot3(e1, hVec);
      if (Math.abs(det) < eps) continue;
      const invDet = 1.0 / det;
      const s = sub3(eye, v0);
      const u = invDet * dot3(s, hVec);
      if (u < 0 || u > 1) continue;
      const q = cross3(s, e1);
      const v = invDet * dot3(rayDir, q);
      if (v < 0 || u + v > 1) continue;
      const t = invDet * dot3(e2, q);
      if (t > eps && t < bestT) {
        bestT = t;
        hitPt = add3(eye, scale3(rayDir, t));
      }
    }
    return hitPt;
  }

  private bindInputEvents(): void {
    this.canvas.addEventListener("contextmenu", (e) => e.preventDefault());

    this.canvas.addEventListener("pointerdown", (e) => {
      if (this.pickMode && e.button === 0 && !e.shiftKey) {
        const hit = this.pickSurfacePoint(e.clientX, e.clientY);
        if (hit && this.onPickCallback) {
          this.onPickCallback(hit);
          return;
        }
      }
      this.isDragging = true;
      this.dragMode = e.button === 2 || e.button === 1 || e.shiftKey ? "pan" : "orbit";
      this.lastPointer = { x: e.clientX, y: e.clientY };
      this.canvas.setPointerCapture(e.pointerId);
    });

    this.canvas.addEventListener("pointermove", (e) => {
      if (!this.isDragging) return;
      const dx = e.clientX - this.lastPointer.x;
      const dy = e.clientY - this.lastPointer.y;
      this.lastPointer = { x: e.clientX, y: e.clientY };

      if (this.dragMode === "orbit") {
        this.yaw -= dx * 0.007;
        this.pitch = Math.max(-1.45, Math.min(1.52, this.pitch + dy * 0.007));
      } else {
        const eye = this.cameraEye();
        const forward = norm3(sub3(this.target, eye));
        const right = norm3(cross3(forward, [0, 0, 1]));
        const up = cross3(right, forward);
        const panScale = this.distance * 0.0014;
        this.target = add3(
          this.target,
          add3(scale3(right, -dx * panScale), scale3(up, dy * panScale))
        );
      }
    });

    const endDrag = () => {
      this.isDragging = false;
    };
    this.canvas.addEventListener("pointerup", endDrag);
    this.canvas.addEventListener("pointercancel", endDrag);

    this.canvas.addEventListener(
      "wheel",
      (e) => {
        e.preventDefault();
        const factor = Math.exp(e.deltaY * 0.0012);
        this.distance = Math.max(0.02, Math.min(4.0, this.distance * factor));
      },
      { passive: false }
    );
  }

  public dispose(): void {
    cancelAnimationFrame(this.animFrameId);
    this.vertexBuffer?.destroy();
    this.indexBuffer?.destroy();
    this.wireframeIndexBuffer?.destroy();
    this.uniformBuffer?.destroy();
    this.ghostUniformBuffer?.destroy();
    this.depthTexture?.destroy();
  }
}
