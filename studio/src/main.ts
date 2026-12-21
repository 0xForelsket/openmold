// Copyright 2026 OpenMold Contributors
// SPDX-License-Identifier: Apache-2.0

/** OpenMold WebGPU Studio entry point. */

import { OpenMoldStudioApp } from "./studio_app";

async function main(): Promise<void> {
  const canvas = document.getElementById("webgpu-canvas") as HTMLCanvasElement | null;
  if (!canvas) {
    throw new Error("OpenMold Studio requires #webgpu-canvas element");
  }
  const app = new OpenMoldStudioApp(canvas);
  await app.bootstrap();
}

window.addEventListener("DOMContentLoaded", () => {
  void main();
});
