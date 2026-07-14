// Copyright (c) 2025 Apple Inc. Licensed under MIT License.

import type { Dataflow, Node } from "../dataflow.js";
import type { IFramebuffer } from "./utils.js";
import { webglBuffer, webglProgram } from "./utils.js";

// Shared by both the categorical and continuous variants: this is just a fullscreen quad,
// with no dependency on category/color.
const VERTEX_SOURCE = `#version 300 es
  precision highp float;
  layout(location=0) in vec2 xy;
  out vec2 uv;
  void main() {
    gl_Position = vec4(xy, 0, 1);
    uv = (xy + 1.0) / 2.0;
  }
`;

const CATEGORICAL_FRAGMENT_SOURCE = `#version 300 es
  precision highp float;
  uniform sampler2D source;
  uniform vec2 resolution;
  uniform float densityScaler;
  uniform float quantizationStep;

  uniform mat4 colorMatrix;
  uniform int isDarkMode;
  uniform float globalAlpha;

  in vec2 uv;
  out vec4 outColor;

  /* Combine alphas with symmetric blending equation f(a, b) = a + b - ab. */
  float combine_alphas(vec4 alphas) {
    float r = alphas.x + alphas.y - alphas.x * alphas.y;
    r = r + alphas.z - r * alphas.z;
    r = r + alphas.w - r * alphas.w;
    return r;
  }

  void main() {
    vec4 density = texture(source, uv) * densityScaler;

    if (density.x > 1.0 || density.y > 1.0 || density.z > 1.0 || density.w > 1.0) {
      density = density / max(max(max(density.x, density.y), density.z), density.w);
    } else {
      density = floor(density / quantizationStep) * quantizationStep;
    }

    if (density.x + density.y + density.z + density.w == 0.0) {
      discard;
    }

    float alpha = combine_alphas(density);

    density *= alpha / (density.x + density.y + density.z + density.w);

    vec3 c1 = colorMatrix[0].rgb * density.x;
    vec3 c2 = colorMatrix[1].rgb * density.y;
    vec3 c3 = colorMatrix[2].rgb * density.z;
    vec3 c4 = colorMatrix[3].rgb * density.w;
    vec3 c;

    if (isDarkMode == 0) {
      c = vec3(1.0) - alpha + c1 + c2 + c3 + c4;
    } else {
      c = c1 + c2 + c3 + c4;
    }

    outColor = vec4(c, 1.0) * alpha * globalAlpha;
  }
`;

// `source` holds (density, density*r, density*g, density*b). Only the density channel
// is clamped/quantized into an alpha; the mean color `yzw / x` is used unclamped.
const CONTINUOUS_FRAGMENT_SOURCE = `#version 300 es
  precision highp float;
  uniform sampler2D source;
  uniform vec2 resolution;
  uniform float densityScaler;
  uniform float quantizationStep;
  uniform int isDarkMode;
  uniform float globalAlpha;

  in vec2 uv;
  out vec4 outColor;

  void main() {
    vec4 raw = texture(source, uv) * densityScaler;
    float density = raw.x;

    float alpha = floor(clamp(density, 0.0, 1.0) / quantizationStep) * quantizationStep;
    if (alpha <= 0.0) {
      discard;
    }

    vec3 rgb = density > 0.0001 ? raw.yzw / density : vec3(0.0);

    vec3 c;
    if (isDarkMode == 0) {
      c = vec3(1.0) - alpha + rgb * alpha;
    } else {
      c = rgb * alpha;
    }

    outColor = vec4(c, 1.0) * alpha * globalAlpha;
  }
`;

type PaintDensityMapCommand = (
  input: IFramebuffer,
  densityScaler: number,
  quantizationStep: number,
  globalAlpha: number,
  colorMatrix: number[],
  colorScheme: "light" | "dark",
) => void;

/** Shared implementation behind {@link paintDensityMapCommand} and
 *  {@link paintDensityMapContinuousCommand}. The two fragment shaders compute genuinely
 *  different math (per-category alpha-combine vs. density-weighted mean color), so they
 *  stay separate; only the JS binding boilerplate (identical besides the optional
 *  `colorMatrix` uniform) is shared. `colorMatrix` is unused in continuous mode, kept for
 *  a uniform call signature across both. */
function makePaintDensityMapCommandImpl(
  df: Dataflow,
  gl: Node<WebGL2RenderingContext>,
  fragmentSource: string,
  hasColorMatrix: boolean,
): Node<PaintDensityMapCommand> {
  let program = df.statefulDerive([gl, VERTEX_SOURCE, fragmentSource], webglProgram);
  let attr = df.statefulDerive([gl, [-1, -1, -1, 1, 1, -1, 1, 1], "f32"], webglBuffer);
  return df.derive(
    [gl, program, attr],
    (gl, program, attr) => (input, densityScaler, quantizationStep, globalAlpha, colorMatrix, colorScheme) => {
      gl.enable(gl.BLEND);
      gl.blendFunc(gl.ONE, gl.ONE_MINUS_SRC_ALPHA);
      gl.enableVertexAttribArray(0);
      gl.bindBuffer(gl.ARRAY_BUFFER, attr);
      gl.vertexAttribPointer(0, 2, gl.FLOAT, false, 0, 0);
      gl.bindBuffer(gl.ARRAY_BUFFER, null);

      gl.bindTexture(gl.TEXTURE_2D, input.texture);

      gl.useProgram(program.program);
      gl.uniform1i(program.uniforms.source, 0);
      gl.uniform2f(program.uniforms.resolution, input.width, input.height);
      gl.uniform1f(program.uniforms.densityScaler, densityScaler);
      gl.uniform1f(program.uniforms.quantizationStep, quantizationStep);
      gl.uniform1f(program.uniforms.globalAlpha, globalAlpha);
      gl.uniform1i(program.uniforms.isDarkMode, colorScheme == "dark" ? 1 : 0);
      if (hasColorMatrix) {
        gl.uniformMatrix4fv(program.uniforms.colorMatrix, false, colorMatrix);
      }
      gl.drawArrays(gl.TRIANGLE_STRIP, 0, 4);
      gl.useProgram(null);

      gl.bindTexture(gl.TEXTURE_2D, null);

      gl.disableVertexAttribArray(0);
    },
  );
}

export function paintDensityMapCommand(df: Dataflow, gl: Node<WebGL2RenderingContext>): Node<PaintDensityMapCommand> {
  return makePaintDensityMapCommandImpl(df, gl, CATEGORICAL_FRAGMENT_SOURCE, true);
}

export function paintDensityMapContinuousCommand(
  df: Dataflow,
  gl: Node<WebGL2RenderingContext>,
): Node<PaintDensityMapCommand> {
  return makePaintDensityMapCommandImpl(df, gl, CONTINUOUS_FRAGMENT_SOURCE, false);
}
