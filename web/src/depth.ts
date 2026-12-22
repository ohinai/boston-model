import {
  BufferGeometry,
  type Camera,
  DepthTexture,
  Float32BufferAttribute,
  FloatType,
  LinearFilter,
  Mesh,
  NearestFilter,
  OrthographicCamera,
  PerspectiveCamera,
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

/*
 * Contact shading. The lights of the scene are a sun with shadows and an even light from the whole sky, and the second reaches
 * everywhere alike: into the corner between a wall and the pavement, under a bench, behind a stoop. Without the darkening
 * a real corner has, things look set down on the ground, not standing on it. So once the picture is drawn, its depth is read back and
 * each pixel is darkened by how much of the sky round it is hidden by what stands near (screen-space ambient occlusion).
 *
 * It is worked out at half the picture's width and height, from 12 points on a spiral round each pixel within RADIUS metres,
 * and spread over the full picture with a blur that does not cross from one surface to another behind it. A pixel is as dark
 * as the sky it cannot see, up to STRENGTH, less on sunlit ground than in shade (the sun is not hidden with the sky), and not at all beyond FAR metres, where RADIUS is a pixel or two.
 * It costs two small passes a frame, and is off at the viewer's fastest setting and with `?contact=0` in the address.
 */
const RADIUS = 1.1;
const STRENGTH = 0.75;
const FAR = 160;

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
  private readonly shade?: WebGLRenderTarget;
  private readonly shading?: ShaderMaterial;
  private readonly copying?: ShaderMaterial;
  private readonly passes = new Scene();
  private readonly allowed = new URLSearchParams(window.location.search).get('contact') !== '0';
  /** Whether corners and what stands on the ground are darkened (the viewer's performance setting). */
  contact = true;
  private readonly samplesAsked = Number(new URLSearchParams(window.location.search).get('samples'));
  /** The most samples a pixel may hold: the viewer's performance setting (quality.ts). */
  private limit = SAMPLES;

  constructor(private readonly renderer: WebGLRenderer, deep: boolean) {
    this.deep = deep && renderer.capabilities.reversedDepthBuffer;
    renderer.info.autoReset = false; // a frame is several renders here: count them as one (see draw)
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
      resolveDepthBuffer: true, // the contact shading reads it
    });
    // Materials tone-map and write sRGB into this picture, as they do on the canvas (see above).
    (this.target as unknown as { isXRRenderTarget: boolean }).isXRRenderTarget = true;
    // One triangle that covers the canvas and shows the picture as it is.
    const triangle = new BufferGeometry();
    triangle.setAttribute('position', new Float32BufferAttribute([-1, -1, 0, 3, -1, 0, -1, 3, 0], 3));
    triangle.setAttribute('uv', new Float32BufferAttribute([0, 0, 2, 0, 0, 2], 2));
    const plain = { depthTest: false, depthWrite: false, toneMapped: false, fog: false };
    const vertexShader = /* glsl */ `
      varying vec2 vUv;
      void main() {
        vUv = uv;
        gl_Position = vec4(position.xy, 0.0, 1.0);
      }`;
    // The distance straight ahead, in metres, of what a depth says: reversed, 1 at the near plane and 0 at the far one.
    const ahead = /* glsl */ `
      uniform highp sampler2D depth;
      uniform vec2 planes;   // near, far
      float ahead(vec2 at) {
        float d = texture2D(depth, at).r;
        return planes.x * planes.y / (planes.x + d * (planes.y - planes.x));
      }`;
    this.shade = new WebGLRenderTarget(1, 1, { depthBuffer: false, minFilter: LinearFilter, magFilter: LinearFilter });
    const shading = (this.shading = new ShaderMaterial({
      uniforms: {
        depth: { value: this.target.depthTexture },
        planes: { value: new Vector2() },
        lens: { value: new Vector2() }, // half the view's width and height at one metre
        texel: { value: new Vector2() },
      },
      vertexShader,
      fragmentShader: /* glsl */ `
        varying vec2 vUv;
        uniform vec2 lens;
        uniform vec2 texel;
        ${ahead}
        // A half-size pixel's middle lies on the corner of four full ones: always take the same one of them, and its own place.
        vec3 place(vec2 at) {
          at = (floor(at / texel + 0.25) + 0.5) * texel;
          float z = ahead(at);
          return vec3((at * 2.0 - 1.0) * lens * z, -z);
        }
        void main() {
          vec3 p = place(vUv);
          float fade = 1.0 - smoothstep(${(FAR * 0.55).toFixed(1)}, ${FAR.toFixed(1)}, -p.z);
          if (fade <= 0.0) { gl_FragColor = vec4(1.0); return; }
          // The surface here, from whichever neighbours lie on it: the nearer in depth of each pair.
          vec3 r = place(vUv + vec2(texel.x, 0.0)) - p, l = p - place(vUv - vec2(texel.x, 0.0));
          vec3 u = place(vUv + vec2(0.0, texel.y)) - p, d = p - place(vUv - vec2(0.0, texel.y));
          vec3 n = normalize(cross(abs(r.z) < abs(l.z) ? r : l, abs(u.z) < abs(d.z) ? u : d));
          float reach = min(${RADIUS.toFixed(2)} / -p.z, 0.35);        // the radius seen from here, at one metre
          float turn = fract(52.9829189 * fract(dot(gl_FragCoord.xy, vec2(0.06711056, 0.00583715)))) * 6.2831853;
          float hidden = 0.0;
          for (int i = 0; i < 12; i++) {
            float share = (float(i) + 0.5) / 12.0;
            float angle = turn + share * 6.2831853 * 5.0;
            vec2 at = vUv + vec2(cos(angle), sin(angle)) * share * reach / (2.0 * lens);
            vec3 v = place(at) - p;
            float far = dot(v, v);
            float rise = dot(v, n) - 0.012 - 0.0025 * -p.z;           // how far the point stands out of the surface
            float close = max(0.0, 1.0 - far / ${(RADIUS * RADIUS * 1.4).toFixed(3)});
            hidden += close * max(0.0, rise) / sqrt(far + 0.0004);
          }
          gl_FragColor = vec4(vec3(1.0 - fade * clamp(hidden * 2.6 / 12.0, 0.0, 1.0)), 1.0);
        }`,
      ...plain,
    }));
    const copy = (this.copying = new ShaderMaterial({
      uniforms: {
        picture: { value: this.target.texture },
        depth: { value: this.target.depthTexture },
        shade: { value: this.shade.texture },
        planes: { value: new Vector2() },
        texel: { value: new Vector2() },
        strength: { value: 0 },
      },
      vertexShader,
      fragmentShader: /* glsl */ `
        uniform sampler2D picture;
        uniform sampler2D shade;
        uniform vec2 texel;
        uniform float strength;
        varying vec2 vUv;
        ${ahead}
        void main() {
          vec3 colour = texture2D(picture, vUv).rgb;
          if (strength > 0.0) {
            float here = ahead(vUv);
            if (here < ${FAR.toFixed(1)}) {
              // 4 by 4 half-size pixels: as many as the turn of the spiral takes to come round.
              float sum = 0.0, weight = 0.0001;
              for (int i = 0; i < 4; i++) for (int j = 0; j < 4; j++) {
                vec2 at = vUv + (vec2(float(i), float(j)) - 1.5) * texel;
                float w = 1.0 / (0.02 + abs(ahead(at) - here) / here);
                sum += texture2D(shade, at).r * w;
                weight += w;
              }
              // The picture is as the screen shows it, so this darkens a bright, sunlit surface less than a shaded one.
              float bright = dot(colour, vec3(0.3, 0.6, 0.1));
              colour *= 1.0 - (1.0 - sum / weight) * strength * (1.0 - 0.45 * smoothstep(0.35, 0.85, bright));
            }
          }
          gl_FragColor = vec4(colour, 1.0);
        }`,
      ...plain,
    }));
    const pass = new Mesh(triangle, shading);
    pass.frustumCulled = false;
    this.passes.add(pass);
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
    this.shade!.setSize(Math.ceil(this.size.x / 2), Math.ceil(this.size.y / 2));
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

  /** Draw the scene to the canvas. `renderer.info.render` afterwards counts this frame (with the triangles of the contact shading and of the copy). */
  draw(scene: Scene, camera: Camera): void {
    this.renderer.info.reset();
    if (!this.target) {
      this.renderer.render(scene, camera);
      return;
    }
    this.renderer.setRenderTarget(this.target);
    this.renderer.render(scene, camera);
    const copy = this.copying!.uniforms;
    const contact = this.contact && this.allowed && camera instanceof PerspectiveCamera;
    copy.strength.value = contact ? STRENGTH : 0;
    if (contact) {
      const shading = this.shading!.uniforms;
      const up = Math.tan((camera.fov * Math.PI) / 360) / camera.zoom;
      for (const uniforms of [copy, shading]) uniforms.planes.value.set(camera.near, camera.far);
      shading.lens.value.set(up * camera.aspect, up);
      shading.texel.value.set(1 / this.size.x, 1 / this.size.y);
      copy.texel.value.set(1 / this.shade!.width, 1 / this.shade!.height);
      this.renderer.setRenderTarget(this.shade!);
      this.renderer.render(this.passes, this.lens);
    }
    this.renderer.setRenderTarget(null);
    this.renderer.render(this.screen, this.lens);
  }
}
