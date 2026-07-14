// Copyright (c) 2025 Apple Inc. Licensed under MIT License.

import { Dataflow, Node } from "../dataflow.js";
import type { Matrix3 } from "../matrix.js";
import { webglProgram } from "./utils.js";

type ColorMode = "category" | "single" | "continuous";

// Shared across all 3 modes: this pass just writes whatever `color` the vertex shader
// computes straight through.
const FRAGMENT_SOURCE = `#version 300 es
  precision highp float;
  in vec4 color;
  out vec4 outColor;
  void main() {
    outColor = color;
  }
`;

function shaderSource(mode: ColorMode) {
  let vertex: string;
  if (mode === "category") {
    vertex = `#version 300 es
      precision highp float;
      uniform mat3 matrix;
      layout(location=0) in float x;
      layout(location=1) in float y;
      layout(location=2) in int category;
      out vec4 color;
      void main() {
        gl_Position = vec4(matrix * vec3(x, y, 1), 1);
        if (category == 0) {
          color = vec4(1, 0, 0, 0);
        } else if (category == 1) {
          color = vec4(0, 1, 0, 0);
        } else if (category == 2) {
          color = vec4(0, 0, 1, 0);
        } else if (category == 3) {
          color = vec4(0, 0, 0, 1);
        }
        gl_PointSize = 1.0;
      }
    `;
  } else if (mode === "continuous") {
    // Instead of one-hot encoding a discrete category into one of 4 channels, every
    // point writes `(1, r, g, b)` into all 4 channels (blended additively, same as the
    // categorical version). Channel 0 accumulates point weight (density); channels 1-3
    // accumulate weight * color, so `channels.yzw / channels.x` recovers the
    // density-weighted mean color after blurring (blur is linear, so blurring the
    // weighted sums is valid).
    vertex = `#version 300 es
      precision highp float;
      uniform mat3 matrix;
      layout(location=0) in float x;
      layout(location=1) in float y;
      layout(location=2) in vec4 pointColor;
      out vec4 color;
      void main() {
        gl_Position = vec4(matrix * vec3(x, y, 1), 1);
        color = vec4(1.0, pointColor.r, pointColor.g, pointColor.b);
        gl_PointSize = 1.0;
      }
    `;
  } else {
    vertex = `#version 300 es
      precision highp float;
      uniform mat3 matrix;
      layout(location=0) in float x;
      layout(location=1) in float y;
      out vec4 color;
      void main() {
        gl_Position = vec4(matrix * vec3(x, y, 1), 1);
        color = vec4(1, 0, 0, 0);
        gl_PointSize = 1.0;
      }
    `;
  }
  return { vertex, fragment: FRAGMENT_SOURCE };
}

type FillCountBufferCommand = (matrix: Matrix3) => void;

/** Shared implementation behind {@link fillCountBufferCommand} and
 *  {@link fillCountBufferContinuousCommand}. All 3 color modes share identical blend
 *  state, x/y attribute binding, and draw/cleanup calls; they differ only in the shader
 *  source (see {@link shaderSource}) and in what (if anything) is bound at attribute
 *  location 2. */
function makeFillCountBufferCommandImpl(
  df: Dataflow,
  gl: Node<WebGL2RenderingContext>,
  x: Node<WebGLBuffer>,
  y: Node<WebGLBuffer>,
  extra: Node<WebGLBuffer> | null,
  count: Node<number>,
  mode: ColorMode,
): Node<FillCountBufferCommand> {
  let source = shaderSource(mode);
  let program = df.statefulDerive([gl, source.vertex, source.fragment], webglProgram);
  return df.derive([gl, program, x, y, extra, count], (gl, program, x, y, extra, count) => (matrix) => {
    gl.enable(gl.BLEND);
    gl.blendFunc(gl.ONE, gl.ONE);

    gl.useProgram(program.program);

    gl.enableVertexAttribArray(0);
    gl.bindBuffer(gl.ARRAY_BUFFER, x);
    gl.vertexAttribPointer(0, 1, gl.FLOAT, false, 0, 0);
    gl.enableVertexAttribArray(1);
    gl.bindBuffer(gl.ARRAY_BUFFER, y);
    gl.vertexAttribPointer(1, 1, gl.FLOAT, false, 0, 0);
    if (mode === "category" && extra != null) {
      gl.enableVertexAttribArray(2);
      gl.bindBuffer(gl.ARRAY_BUFFER, extra);
      gl.vertexAttribIPointer(2, 1, gl.BYTE, 0, 0);
    } else if (mode === "continuous" && extra != null) {
      gl.enableVertexAttribArray(2);
      gl.bindBuffer(gl.ARRAY_BUFFER, extra);
      gl.vertexAttribPointer(2, 4, gl.FLOAT, false, 0, 0);
    }
    gl.bindBuffer(gl.ARRAY_BUFFER, null);

    gl.uniformMatrix3fv(program.uniforms.matrix, false, matrix);

    gl.drawArrays(gl.POINTS, 0, count);

    gl.disableVertexAttribArray(0);
    gl.disableVertexAttribArray(1);
    if (mode !== "single") {
      gl.disableVertexAttribArray(2);
    }
    gl.useProgram(null);
  });
}

export function fillCountBufferCommand(
  df: Dataflow,
  gl: Node<WebGL2RenderingContext>,
  x: Node<WebGLBuffer>,
  y: Node<WebGLBuffer>,
  category: Node<WebGLBuffer> | null,
  count: Node<number>,
): Node<FillCountBufferCommand> {
  return makeFillCountBufferCommandImpl(df, gl, x, y, category, count, category != null ? "category" : "single");
}

/** Continuous-color counterpart of {@link fillCountBufferCommand} (see {@link shaderSource}
 *  for how the 4 channels are repurposed as density-weighted color sums). */
export function fillCountBufferContinuousCommand(
  df: Dataflow,
  gl: Node<WebGL2RenderingContext>,
  x: Node<WebGLBuffer>,
  y: Node<WebGLBuffer>,
  color: Node<WebGLBuffer>,
  count: Node<number>,
): Node<FillCountBufferCommand> {
  return makeFillCountBufferCommandImpl(df, gl, x, y, color, count, "continuous");
}
