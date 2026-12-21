// Copyright 2026 OpenMold Contributors
// SPDX-License-Identifier: Apache-2.0

// Minimal ambient WebGPU DOM types so TypeScript compiles cleanly with or
// without external @webgpu/types installed.

interface Navigator {
  readonly gpu?: GPU;
}

interface GPU {
  requestAdapter(options?: { powerPreference?: "low-power" | "high-performance" }): Promise<GPUAdapter | null>;
  getPreferredCanvasFormat(): GPUTextureFormat;
}

interface GPUAdapter {
  requestDevice(): Promise<GPUDevice>;
}

type GPUTextureFormat = "bgra8unorm" | "rgba8unorm" | "depth24plus" | string;

interface GPUDevice {
  readonly queue: GPUQueue;
  createShaderModule(descriptor: { label?: string; code: string }): GPUShaderModule;
  createBuffer(descriptor: { label?: string; size: number; usage: number; mappedAtCreation?: boolean }): GPUBuffer;
  createTexture(descriptor: {
    size: [number, number] | { width: number; height: number };
    format: GPUTextureFormat;
    usage: number;
  }): GPUTexture;
  createRenderPipeline(descriptor: Record<string, unknown>): GPURenderPipeline;
  createBindGroup(descriptor: Record<string, unknown>): GPUBindGroup;
  createCommandEncoder(): GPUCommandEncoder;
}

interface GPUQueue {
  writeBuffer(buffer: GPUBuffer, bufferOffset: number, data: ArrayBufferView | ArrayBuffer): void;
  submit(commandBuffers: GPUCommandBuffer[]): void;
}

interface GPUCanvasContext {
  configure(config: { device: GPUDevice; format: GPUTextureFormat; alphaMode?: "opaque" | "premultiplied" }): void;
  getCurrentTexture(): GPUTexture;
}

interface GPUTexture {
  createView(): GPUTextureView;
  destroy(): void;
}

interface GPUTextureView {}
interface GPUShaderModule {}
interface GPUBuffer {
  destroy(): void;
}
interface GPURenderPipeline {
  getBindGroupLayout(index: number): unknown;
}
interface GPUBindGroup {}
interface GPUCommandBuffer {}

interface GPUCommandEncoder {
  beginRenderPass(descriptor: Record<string, unknown>): GPURenderPassEncoder;
  finish(): GPUCommandBuffer;
}

interface GPURenderPassEncoder {
  setPipeline(pipeline: GPURenderPipeline): void;
  setBindGroup(index: number, bindGroup: GPUBindGroup): void;
  setVertexBuffer(slot: number, buffer: GPUBuffer): void;
  setIndexBuffer(buffer: GPUBuffer, format: "uint16" | "uint32"): void;
  drawIndexed(indexCount: number): void;
  end(): void;
}

declare const GPUBufferUsage: {
  readonly VERTEX: number;
  readonly INDEX: number;
  readonly UNIFORM: number;
  readonly COPY_DST: number;
};

declare const GPUTextureUsage: {
  readonly RENDER_ATTACHMENT: number;
};
