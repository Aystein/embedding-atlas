// Copyright (c) 2025 Apple Inc. Licensed under MIT License.

import type { Dataflow, Node } from "../dataflow.js";
import type { BindGroups } from "./bind_groups.js";
import type { AuxiliaryResources } from "./renderer.js";

/** Shared implementation behind {@link makeDrawDensityMapCommand} and
 *  {@link makeDrawDensityMapContinuousCommand}: the two differ only in the fragment
 *  shader entry point (per-category compositing vs. density-weighted mean color). The
 *  vertex shader (`draw_density_map_vs`, a plain fullscreen quad with no category/color
 *  dependency), pipeline layout, and render pass are shared. */
function makeDrawDensityMapCommandImpl(
  df: Dataflow,
  device: Node<GPUDevice>,
  module: Node<GPUShaderModule>,
  bindGroups: BindGroups,
  auxiliaryResources: AuxiliaryResources,
  fragmentEntryPoint: string,
): Node<(encoder: GPUCommandEncoder) => void> {
  const pipeline = df.derive([device, module, bindGroups.layouts], (device, module, layouts) =>
    device.createRenderPipeline({
      layout: device.createPipelineLayout({
        bindGroupLayouts: [layouts.group0, layouts.group1, layouts.group2B],
      }),
      vertex: { entryPoint: "draw_density_map_vs", module: module },
      fragment: {
        entryPoint: fragmentEntryPoint,
        module: module,
        targets: [
          {
            format: auxiliaryResources.colorTextureFormat,
            blend: { color: { srcFactor: "one", dstFactor: "one" }, alpha: { srcFactor: "one", dstFactor: "one" } },
          },
          {
            format: auxiliaryResources.alphaTextureFormat,
            blend: { color: { srcFactor: "one", dstFactor: "one" }, alpha: { srcFactor: "one", dstFactor: "one" } },
          },
        ],
      },
      primitive: { topology: "triangle-strip" },
    }),
  );

  return df.derive(
    [
      pipeline,
      bindGroups.group0,
      bindGroups.group1,
      bindGroups.group2B,
      auxiliaryResources.colorTexture,
      auxiliaryResources.alphaTexture,
    ],
    (pipeline, group0, group1, group2B, colorTexture, alphaTexture) => (encoder) => {
      let pass = encoder.beginRenderPass({
        colorAttachments: [
          { loadOp: "load", storeOp: "store", view: colorTexture.createView() },
          { loadOp: "load", storeOp: "store", view: alphaTexture.createView() },
        ],
      });
      pass.setPipeline(pipeline);
      pass.setBindGroup(0, group0);
      pass.setBindGroup(1, group1);
      pass.setBindGroup(2, group2B);
      pass.draw(4);
      pass.end();
    },
  );
}

export function makeDrawDensityMapCommand(
  df: Dataflow,
  device: Node<GPUDevice>,
  module: Node<GPUShaderModule>,
  bindGroups: BindGroups,
  auxiliaryResources: AuxiliaryResources,
): Node<(encoder: GPUCommandEncoder) => void> {
  return makeDrawDensityMapCommandImpl(df, device, module, bindGroups, auxiliaryResources, "draw_density_map_fs");
}

/** Continuous-color counterpart of {@link makeDrawDensityMapCommand}: composites the
 *  density-weighted mean color (`draw_density_map_continuous_fs`) instead of per-category
 *  colors. */
export function makeDrawDensityMapContinuousCommand(
  df: Dataflow,
  device: Node<GPUDevice>,
  module: Node<GPUShaderModule>,
  bindGroups: BindGroups,
  auxiliaryResources: AuxiliaryResources,
): Node<(encoder: GPUCommandEncoder) => void> {
  return makeDrawDensityMapCommandImpl(
    df,
    device,
    module,
    bindGroups,
    auxiliaryResources,
    "draw_density_map_continuous_fs",
  );
}
