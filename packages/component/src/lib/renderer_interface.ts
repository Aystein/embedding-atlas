// Copyright (c) 2025 Apple Inc. Licensed under MIT License.

import type { Point, ViewportState } from "./utils.js";

export type RenderMode = "points" | "density";

export interface EmbeddingRendererProps {
  mode: RenderMode;
  colorScheme: "light" | "dark";

  x: Float32Array<ArrayBuffer>;
  y: Float32Array<ArrayBuffer>;
  category: Uint8Array<ArrayBuffer> | null;

  categoryCount: number;
  categoryColors: string[] | null;

  /** Optional per-point RGBA color (4 floats per point, values in 0-1), interleaved as [r,g,b,a,r,g,b,a,...].
   *  When set, this takes over coloring entirely: points are colored directly from this array (bypassing
   *  `category`/`categoryColors`), and density mode renders a density-weighted average color instead of
   *  per-category compositing. Contours (if enabled) are drawn as a single generic isoline on total density. */
  color: Float32Array<ArrayBuffer> | null;

  viewportX: number;
  viewportY: number;
  viewportScale: number;

  pointSize: number;
  pointAlpha: number;
  pointsAlpha: number;

  densityScaler: number;
  densityBandwidth: number;
  densityQuantizationStep: number;
  densityAlpha: number;
  contoursAlpha: number;

  gamma: number;
  width: number;
  height: number;

  /** Approximate maximum points to render. null/Infinity = no limit. Default: 4,000,000 */
  downsampleMaxPoints: number | null;
  /** Density weight for downsampling (0-10). Default: 5 */
  downsampleDensityWeight: number;
}

export interface DensityMap {
  data: Float32Array;
  width: number;
  height: number;
  coordinateAtPixel: (x: number, y: number) => Point;
}

export interface EmbeddingRenderer {
  readonly props: EmbeddingRendererProps;

  /** Set renderer props. Returns true if a render is needed. */
  setProps(newProps: Partial<EmbeddingRendererProps>): boolean;

  /** Render */
  render(): void;

  /** Destroy the renderer and free any resource */
  destroy(): void;

  /** Produce a density map */
  densityMap(width: number, height: number, radius: number, viewportState: ViewportState): Promise<DensityMap>;
}
