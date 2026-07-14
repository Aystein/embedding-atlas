// Copyright (c) 2025 Apple Inc. Licensed under MIT License.

import * as React from "react";
import { useState } from "react";

import { EmbeddingView, type DataPoint, type Rectangle, type ViewportState } from "embedding-atlas/react";

import { generateSampleDataset } from "../sample_datasets.js";

// Compact polynomial approximation of the viridis colormap (by Sam Hocevar / IÃ±igo
// Quilez), used below to demonstrate coloring by a numeric attribute: the caller
// computes arbitrary per-point RGBA and passes it via `data.color`, which bypasses the
// categorical `category`/`categoryColors` palette entirely.
function viridis(t: number): [number, number, number] {
  const c0 = [0.2777273272234177, 0.005407344544966578, 0.3340998053353061];
  const c1 = [0.1050930431085774, 1.404613529898575, 1.384590162594685];
  const c2 = [-0.3308618287255563, 0.214847559468213, 0.09509516302823659];
  const c3 = [-4.634230498983486, -5.799100973351585, -19.33244095627987];
  const c4 = [6.228269936347081, 14.17993336680509, 56.69055260068105];
  const c5 = [4.776384997670288, -13.74514537774601, -65.35303263337234];
  const c6 = [-5.435455855934631, 4.645852612178535, 26.3124352495832];
  let rgb: [number, number, number] = [0, 0, 0];
  for (let i = 0; i < 3; i++) {
    rgb[i] = c0[i] + t * (c1[i] + t * (c2[i] + t * (c3[i] + t * (c4[i] + t * (c5[i] + t * c6[i])))));
  }
  return rgb;
}

export default function Component() {
  let [{ data, dataset }, _] = useState<any>(() => {
    let dataset = generateSampleDataset({ numPoints: 500000, numCategories: 3, numSubClusters: 32 });

    // Derive a numeric attribute (distance from the origin) to color by.
    let distances = dataset.map((r) => Math.hypot(r.x, r.y));
    let maxDistance = distances.reduce((a, b) => Math.max(a, b), 0);
    let numericColor = new Float32Array(dataset.length * 4);
    for (let i = 0; i < dataset.length; i++) {
      let [r, g, b] = viridis(Math.min(1, distances[i] / maxDistance));
      numericColor[i * 4 + 0] = r;
      numericColor[i * 4 + 1] = g;
      numericColor[i * 4 + 2] = b;
      numericColor[i * 4 + 3] = 1;
    }

    let data = {
      x: new Float32Array(dataset.map((r) => r.x)),
      y: new Float32Array(dataset.map((r) => r.y)),
      category: new Uint8Array(dataset.map((r) => r.category)),
      numericColor: numericColor,
    };
    return { data, dataset };
  });

  let [tooltip, setTooltip] = useState<DataPoint | null>(null);
  let [selection, setSelection] = useState<DataPoint[] | null>([]);
  let [rangeSelection, setRangeSelection] = useState<any | null>(null);

  let [mode, setMode] = useState<"points" | "density">("density");
  let [colorScheme, setColorScheme] = useState<"light" | "dark">("light");
  let [colorBy, setColorBy] = useState<"category" | "numeric">("category");
  let [minimumDensity, setMinimumDensity] = useState<number>(1 / 16);
  let [pointOpacity, setPointOpacity] = useState<number>(0.7);
  let [viewportState, setViewportState] = useState<ViewportState | null>(null);

  async function querySelection(x: number, y: number, unitDistance: number): Promise<DataPoint | null> {
    let minDistance2: number | null = null;
    let minIndex: number | null = null;
    for (let i = 0; i < data.x.length; i++) {
      let d2 = (data.x[i] - x) * (data.x[i] - x) + (data.y[i] - y) * (data.y[i] - y);
      if (minDistance2 == null || d2 < minDistance2) {
        minDistance2 = d2;
        minIndex = i;
      }
    }
    if (minIndex == null || minDistance2 == null || Math.sqrt(minDistance2) > unitDistance * 10) {
      return null;
    }
    return { x: data.x[minIndex], y: data.y[minIndex], text: dataset[minIndex].text, fields: {} };
  }

  async function queryClusterLabels(regions: Rectangle[][]): Promise<(string | null)[]> {
    return regions.map((_) => "label");
  }

  return (
    <>
      <div style={{ marginBottom: "5px", display: "flex", alignItems: "center", gap: "8px" }}>
        <label style={{ display: "flex", alignItems: "center", gap: "4px" }}>
          Mode:
          <select value={mode} onChange={(e) => setMode(e.target.value as any)}>
            <option value="points">Points</option>
            <option value="density">Density</option>
          </select>
        </label>

        <label style={{ display: "flex", alignItems: "center", gap: "4px" }}>
          Color Scheme:
          <select value={colorScheme} onChange={(e) => setColorScheme(e.target.value as any)}>
            <option value="light">Light</option>
            <option value="dark">Dark</option>
          </select>
        </label>

        <label style={{ display: "flex", alignItems: "center", gap: "4px" }}>
          Color By:
          <select value={colorBy} onChange={(e) => setColorBy(e.target.value as any)}>
            <option value="category">Category</option>
            <option value="numeric">Numeric (distance from origin)</option>
          </select>
        </label>

        <label style={{ display: "flex", alignItems: "center", gap: "4px" }}>
          Minimum Density:
          <input
            type="range"
            min={0}
            max={0.2}
            step={0.0001}
            value={minimumDensity}
            onChange={(e) => setMinimumDensity(parseFloat(e.target.value))}
          />
          {minimumDensity.toFixed(4)}
        </label>

        <label style={{ display: "flex", alignItems: "center", gap: "4px" }}>
          Point Opacity:
          <input
            type="range"
            min={0}
            max={1}
            step={0.01}
            value={pointOpacity}
            onChange={(e) => setPointOpacity(parseFloat(e.target.value))}
          />
          {pointOpacity.toFixed(2)}
        </label>
      </div>
      <div style={{ display: "flex", gap: "8px" }}>
        <div style={{ border: "1px solid black" }}>
          <EmbeddingView
            data={{
              x: data.x,
              y: data.y,
              category: colorBy === "category" ? data.category : null,
              color: colorBy === "numeric" ? data.numericColor : null,
            }}
            config={{
              mode: mode,
              colorScheme: colorScheme,
              minimumDensity: minimumDensity,
              pointOpacity: pointOpacity,
              downsampleMaxPoints: 50000,
            }}
            tooltip={tooltip}
            onTooltip={(v) => {
              setTooltip(v);
            }}
            selection={selection}
            onSelection={(v) => {
              setSelection(v);
            }}
            rangeSelection={rangeSelection}
            onRangeSelection={(v) => {
              setRangeSelection(v);
            }}
            viewportState={viewportState}
            onViewportState={(v) => {
              setViewportState(v);
            }}
            queryClusterLabels={queryClusterLabels}
            querySelection={querySelection}
          />
        </div>
        <div>
          {tooltip && (
            <>
              Tooltip:
              <br />
              <pre>{JSON.stringify(tooltip, null, 2)}</pre>
            </>
          )}
          {selection && selection.length > 0 && (
            <>
              {selection.length} Selected points:
              <br />
              {selection.map((point, index) => (
                <pre key={index}>{JSON.stringify(point, null, 2)}</pre>
              ))}
            </>
          )}
          {rangeSelection && <pre>{JSON.stringify(rangeSelection, null, 2)}</pre>}
          Viewport:
          <br />
          <pre>{JSON.stringify(viewportState, null, 2)}</pre>
        </div>
      </div>
    </>
  );
}
