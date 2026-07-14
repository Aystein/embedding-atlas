// Copyright (c) 2025 Apple Inc. Licensed under MIT License.

import { Dataflow, Node } from "../dataflow.js";
import type { Matrix3 } from "../matrix.js";
import { webglProgram } from "./utils.js";

type ColorMode = "category" | "single" | "continuous";

// Shared across all 3 modes: only the vertex shader (and therefore how `color` is
// computed) differs; the point-sprite alpha computation is identical.
const FRAGMENT_SOURCE = `#version 300 es
  precision highp float;
  uniform float point_size;
  in vec4 color;
  out vec4 outColor;
  void main() {
    float r = length(gl_PointCoord.xy - vec2(0.5, 0.5)) * point_size;
    float a = max(0.0, min(1.0, point_size / 2.0 - r));
    outColor = color * a;
  }
`;

function shaderSource(mode: ColorMode) {
  let vertex: string;
  if (mode === "category") {
    vertex = `#version 300 es
      precision highp float;
      uniform mat3 matrix;
      uniform float point_size;
      uniform float alpha;
      uniform vec4 colorScheme[64];

      layout(location=0) in float x;
      layout(location=1) in float y;
      layout(location=2) in int category;

      out vec4 color;

      void main() {
        gl_Position = vec4(matrix * vec3(x, y, 1), 1);
        if (category < 64) {
          color = colorScheme[category];
        } else {
          color = vec4(0.5, 0.5, 0.5, 1);
        }
        color *= alpha;
        gl_PointSize = point_size;
      }
    `;
  } else if (mode === "continuous") {
    // Reads a per-point RGBA color attribute directly instead of looking up a category
    // in `colorScheme`.
    vertex = `#version 300 es
      precision highp float;
      uniform mat3 matrix;
      uniform float point_size;
      uniform float alpha;

      layout(location=0) in float x;
      layout(location=1) in float y;
      layout(location=2) in vec4 pointColor;

      out vec4 color;

      void main() {
        gl_Position = vec4(matrix * vec3(x, y, 1), 1);
        color = pointColor * alpha;
        gl_PointSize = point_size;
      }
    `;
  } else {
    vertex = `#version 300 es
      precision highp float;
      uniform mat3 matrix;
      uniform float point_size;
      uniform vec4 colorScheme;
      uniform float alpha;

      layout(location=0) in float x;
      layout(location=1) in float y;

      out vec4 color;

      void main() {
        gl_Position = vec4(matrix * vec3(x, y, 1), 1);
        color = colorScheme;
        color *= alpha;
        gl_PointSize = point_size;
      }
    `;
  }
  return { vertex, fragment: FRAGMENT_SOURCE };
}

type PaintDiscretePointsCommand = (matrix: Matrix3, pointSize: number, alpha: number, colors: number[]) => void;

/** Shared implementation behind {@link paintDiscretePointsCommand} and
 *  {@link paintContinuousPointsCommand}. The three color modes share identical blend
 *  state, x/y attribute binding, and draw/cleanup calls; they differ only in the shader
 *  source (see {@link shaderSource}) and in what (if anything) is bound at attribute
 *  location 2 / uniform `colorScheme`. `colors` is unused in continuous mode, kept for a
 *  uniform call signature across all three. */
function makePaintPointsCommandImpl(
  df: Dataflow,
  gl: Node<WebGL2RenderingContext>,
  x: Node<WebGLBuffer>,
  y: Node<WebGLBuffer>,
  extra: Node<WebGLBuffer> | null,
  count: Node<number>,
  mode: ColorMode,
): Node<PaintDiscretePointsCommand> {
  let source = shaderSource(mode);
  let program = df.statefulDerive([gl, source.vertex, source.fragment], webglProgram);
  return df.derive(
    [gl, program, x, y, extra, count],
    (gl, program, x, y, extra, count) => (matrix, radius, alpha, colors) => {
      gl.enable(gl.BLEND);
      gl.blendFunc(gl.ONE, gl.ONE_MINUS_SRC_ALPHA);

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
      gl.uniform1f(program.uniforms.point_size, radius * 2);
      gl.uniform1f(program.uniforms.alpha, alpha);
      if (mode === "category") {
        gl.uniform4fv(program.uniforms.colorScheme, colors);
      } else if (mode === "single") {
        gl.uniform4fv(program.uniforms.colorScheme, colors.slice(0, 4));
      }

      gl.drawArrays(gl.POINTS, 0, count);

      gl.disableVertexAttribArray(0);
      gl.disableVertexAttribArray(1);
      if (mode !== "single") {
        gl.disableVertexAttribArray(2);
      }
      gl.useProgram(null);
    },
  );
}

export function paintDiscretePointsCommand(
  df: Dataflow,
  gl: Node<WebGL2RenderingContext>,
  x: Node<WebGLBuffer>,
  y: Node<WebGLBuffer>,
  category: Node<WebGLBuffer> | null,
  count: Node<number>,
): Node<PaintDiscretePointsCommand> {
  return makePaintPointsCommandImpl(df, gl, x, y, category, count, category != null ? "category" : "single");
}

/** Continuous-color counterpart of {@link paintDiscretePointsCommand}: reads a per-point
 *  RGBA color attribute directly instead of looking up a category in `colorScheme`.
 *  Takes the same call signature (including an unused `colors` array) so call sites can
 *  select between the two commands without branching on arguments. */
export function paintContinuousPointsCommand(
  df: Dataflow,
  gl: Node<WebGL2RenderingContext>,
  x: Node<WebGLBuffer>,
  y: Node<WebGLBuffer>,
  color: Node<WebGLBuffer>,
  count: Node<number>,
): Node<PaintDiscretePointsCommand> {
  return makePaintPointsCommandImpl(df, gl, x, y, color, count, "continuous");
}
