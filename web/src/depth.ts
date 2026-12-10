import {
  BufferGeometry,
  type Camera,
  DepthTexture,
  Float32BufferAttribute,
  FloatType,
  Mesh,
  NearestFilter,
  OrthographicCamera,
  SRGBColorSpace,
  Scene,
  ShaderMaterial,
  Vector2,
  type WebGLRenderer,
  WebGLRenderTarget,
} from 'three';

/*
 * Depth to spare. A walker's eye is 20 cm from a wall at one moment and looking at a skyline 7 km off the next, and a
 * depth buffer has to tell surfaces apart all the way between. The canvas's own buffer cannot: it is 24 bits of fixed
 * point, which with the near plane at 20 cm tells two surfaces apart only if they are 3 cm from each other at 300 m,
 * 43 cm at 1.2 km and 7 m at 5 km. Closer than that they flicker through each other as the camera moves.
 *
 * So the scene is not drawn straight to the canvas. It is drawn into a picture of its own whose depth is 32-bit
 * floating point, with the depth reversed (1 at the near plane, 0 far away, three.js `reversedDepthBuffer`): floating
 * point is finest near 0, which is where a far surface's depth lies, so the two cancel and the buffer resolves about a
 * ten-millionth of the distance everywhere. Tried with pairs of squares in the sky: the canvas's buffer mixed two
 * 30 cm apart from 1.2 km out; this one keeps two 3 cm apart in order at 9 km (at 1 cm they start to mix from 2.4 km:
 * by then the limit is the arithmetic that places the corners, which is 32-bit too). That picture is then copied to the
 * canvas in one triangle. Reversing the canvas's own buffer would gain almost nothing: fixed point has the same steps
 * either way round.
 *
 * The picture holds what the canvas held: colours already tone-mapped and in sRGB, 8 bits a channel, multisampled, so
 * edges are smoothed exactly as before and the far trees' alpha-to-coverage still works. three.js leaves tone mapping
 * out when it draws into a picture, and a picture of raw light that is smoothed first and tone-mapped afterwards has
 * rougher edges wherever something is very bright: one sample of a sun glint outweighs the other samples of its pixel
 * together. three.js makes one exception, for the picture a headset is given (`isXRRenderTarget`), and that is asked
 * for here: it changes those two things, tone mapping and the output colour space, and nothing else.
 *
 * What no depth buffer settles is two surfaces in exactly one plane, and this one shows them up more: where the
 * canvas's buffer rounded both to the same depth and the one drawn later won everywhere, this one sees the last bit of
 * difference and the two flicker. Those are mistakes in the tiles (a building drawn twice, parts of a building mapped
 * through each other), to be fixed in the data or the pipeline.
 *
 * Owning the picture also lets it have 8 samples a pixel where the canvas has 4. A lamp post, a railing or a line of
 * road paint is thinner than a pixel from 100 m away, and how much of the pixel it covers is counted in samples: with 4
 * it jumps by a quarter as the walker moves, which is the shimmer on everything thin; with 8 by an eighth. Measured over
 * five views with the camera moving 3 mm a frame, the pixels that flickered fell from about 250 a view to about 20.
 * Samples cost memory (8 bytes each here), so a picture of more than 4.2 million pixels keeps 4: its pixels are small.
 * The viewer's performance setting can ask for fewer (`setSamples`, quality.ts), and `?samples=<n>` in the address
 * overrides both.
 *
 * Where the browser lacks `EXT_clip_control` the scene is drawn straight to the canvas as it always was, and
 * `?depth=plain` in the address asks for that, for comparing.
 */

const SAMPLES = 8;
const SAMPLES_LARGE = 4; // for a picture of more than LARGE pixels
const LARGE = 4_200_000;

/** Whether the scene can be drawn with a reversed, floating-point depth buffer here. Ask before making the renderer: it decides its options. */
export function deepDepthAvailable(): boolean {
  if (new URLSearchParams(window.location.search).get('depth') === 'plain') return false;
  const probe = document.createElement('canvas').getContext('webgl2');
  if (!probe) return false;
  const able = probe.getExtension('EXT_clip_control') !== null;
  probe.getExtension('WEBGL_lose_context')?.loseContext();
  return able;
}

/** The options a renderer needs for `Frame`: with deep depth the canvas itself needs no multisampling, the picture has it. */
export function rendererOptions(deep: boolean): { antialias: boolean; reversedDepthBuffer: boolean } {
  return { antialias: !deep, reversedDepthBuffer: deep };
}

/** Draws a frame: through a picture with floating-point depth where that is available, else straight to the canvas. */
export class Frame {
  /** Whether frames are drawn with the reversed floating-point depth buffer. */
  readonly deep: boolean;
  private readonly target?: WebGLRenderTarget;
  private readonly screen = new Scene();
  private readonly lens = new OrthographicCamera(-1, 1, 1, -1, 0, 1);
  private readonly size = new Vector2();
  private readonly samplesAsked = Number(new URLSearchParams(window.location.search).get('samples'));
  /** The most samples a pixel may hold: the viewer's performance setting (quality.ts). */
  private limit = SAMPLES;

  constructor(private readonly renderer: WebGLRenderer, deep: boolean) {
    this.deep = deep && renderer.capabilities.reversedDepthBuffer;
    renderer.info.autoReset = false; // a frame is two renders here: count them as one (see draw)
    if (!this.deep) return;
    renderer.getDrawingBufferSize(this.size);
    this.target = new WebGLRenderTarget(this.size.x, this.size.y, {
      colorSpace: SRGBColorSpace,
      // Stated, or three.js gives the multisampled buffer one format and the picture it is resolved into another (sRGB8), and the resolve fails.
      internalFormat: 'RGBA8',
      minFilter: NearestFilter, // copied pixel for pixel
      magFilter: NearestFilter,
      samples: this.samples(),
      depthTexture: new DepthTexture(this.size.x, this.size.y, FloatType), // its type is what makes the depth buffer 32-bit float
      resolveDepthBuffer: false, // nothing reads the depth afterwards
    });
    // Materials tone-map and write sRGB into this picture, as they do on the canvas (see above).
    (this.target as unknown as { isXRRenderTarget: boolean }).isXRRenderTarget = true;
    // One triangle that covers the canvas and shows the picture as it is.
    const triangle = new BufferGeometry();
    triangle.setAttribute('position', new Float32BufferAttribute([-1, -1, 0, 3, -1, 0, -1, 3, 0], 3));
    triangle.setAttribute('uv', new Float32BufferAttribute([0, 0, 2, 0, 0, 2], 2));
    const copy = new ShaderMaterial({
      uniforms: { picture: { value: this.target.texture } },
      vertexShader: /* glsl */ `
        varying vec2 vUv;
        void main() {
          vUv = uv;
          gl_Position = vec4(position.xy, 0.0, 1.0);
        }`,
      fragmentShader: /* glsl */ `
        uniform sampler2D picture;
        varying vec2 vUv;
        void main() {
          gl_FragColor = vec4(texture2D(picture, vUv).rgb, 1.0);
        }`,
      depthTest: false,
      depthWrite: false,
      toneMapped: false,
      fog: false,
    });
    const picture = new Mesh(triangle, copy);
    picture.frustumCulled = false;
    this.screen.add(picture);
  }

  /** Call after the renderer's size or pixel ratio has changed. */
  resize(): void {
    if (!this.target) return;
    this.renderer.getDrawingBufferSize(this.size);
    const samples = this.samples();
    if (samples !== this.target.samples) {
      this.target.samples = samples;
      this.target.dispose(); // its buffers are made again, with that many samples, the next time it is drawn into
    }
    this.target.setSize(this.size.x, this.size.y);
  }

  /** Hold at most `limit` samples a pixel from now on (`?samples=<n>` in the address still decides, if it is there). */
  setSamples(limit: number): void {
    this.limit = Math.max(1, limit);
    this.resize();
  }

  /** How many samples a pixel of the picture holds now (the canvas's own smoothing where there is no picture: not known). */
  get sampleCount(): number | undefined {
    return this.target?.samples;
  }

  /** Samples a pixel for a picture of `size`. */
  private samples(): number {
    const fitting = Math.min(this.limit, this.size.x * this.size.y > LARGE ? SAMPLES_LARGE : SAMPLES);
    const wanted = this.samplesAsked >= 1 ? this.samplesAsked : fitting;
    return Math.min(wanted, this.renderer.capabilities.maxSamples);
  }

  /** Draw the scene to the canvas. `renderer.info.render` afterwards counts this frame (with the one triangle of the copy). */
  draw(scene: Scene, camera: Camera): void {
    this.renderer.info.reset();
    if (!this.target) {
      this.renderer.render(scene, camera);
      return;
    }
    this.renderer.setRenderTarget(this.target);
    this.renderer.render(scene, camera);
    this.renderer.setRenderTarget(null);
    this.renderer.render(this.screen, this.lens);
  }
}
