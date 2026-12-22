/*
 * How much the viewer draws, as one setting, and how fast it is drawing.
 *
 * A frame costs three things here. The picture's pixels: every one of them runs the facade or the water shader, and each
 * holds several samples (depth.ts). The sun's shadows: the shadow map is a second drawing of everything that casts one
 * inside the shadow box, two thirds of all the triangles of a frame. And the full tiles round the walker, which have ten
 * times the triangles of the simplified model that stands in beyond them (lod.ts).
 *
 * A level moves all three together. Fastest also skips fine surface textures and canopy cutouts. `best` is the viewer as it
 * was before there was a setting. A visitor who never touches the menu has `auto`: it starts every visit at `best` and
 * steps down while the frames stay slow (`Governor`). Pictures taken in capture mode are always `best`.
 */

export type Level = 'best' | 'balanced' | 'fast';
/** What the menu offers: a level, or `auto`, which finds one. */
export type Choice = Level | 'auto';

export interface Quality {
  /** The name in the menu. */
  label: string;
  /** What the notice says when a visitor picks it. */
  says: string;
  /** The most device pixels drawn per CSS pixel: a screen with more is drawn coarser and scaled up. */
  pixelRatio: number;
  /** The most samples a pixel holds (depth.ts lowers it further for a very large picture). */
  samples: number;
  /** The side of the sun's shadow map in texels; 0 draws no shadows. */
  shadowMap: number;
  /** Full tiles are loaded this many metres round the walker; the simplified model fills in beyond (city.ts). */
  tileRadius: number;
  /** Blades of grass grow this many metres round the walker (grass.ts); 0 for none. */
  grass: number;
  /** Whether corners and what stands on the ground are darkened (contact shading, depth.ts). */
  contact: boolean;
  /**
   * `auto` leaves this level for the next one down while frames come slower than this a second. Balanced costs the
   * picture little, so Best gives way early; Fastest has no shadows, so Balanced holds on for longer.
   */
  slow: number;
}

/** From the best picture down: `auto` steps along this order. */
export const LEVELS: Record<Level, Quality> = {
  best: { label: 'Best picture', says: 'Best picture', pixelRatio: 2, samples: 8, shadowMap: 4096, tileRadius: 1200, grass: 15, contact: true, slow: 40 },
  balanced: {
    label: 'Balanced',
    says: 'Balanced: a coarser picture and shadows, full detail to 1 km',
    pixelRatio: 1.5,
    samples: 4,
    shadowMap: 2048,
    tileRadius: 1000,
    grass: 9,
    contact: true,
    slow: 28,
  },
  fast: {
    label: 'Fastest',
    says: 'Fastest: no shadows, a coarser picture, full detail to 800 m',
    pixelRatio: 1,
    samples: 2,
    shadowMap: 0,
    tileRadius: 800,
    grass: 0,
    contact: false,
    slow: 0,
  },
};

export const AUTO = { label: 'Automatic', says: 'Automatic: the best picture that keeps the frames coming' };

const STORE_KEY = 'boston-quality';

function isChoice(value: unknown): value is Choice {
  return value === 'auto' || (typeof value === 'string' && value in LEVELS);
}

/** What to start with: `?quality=<auto or a level>` in the address, else what this visitor chose last, else `auto`. */
export function chosen(): Choice {
  const asked = new URLSearchParams(window.location.search).get('quality');
  if (isChoice(asked)) return asked;
  try {
    const stored = window.localStorage.getItem(STORE_KEY);
    if (isChoice(stored)) return stored;
  } catch {
    // no storage here (a private window, an embedding that forbids it): the default
  }
  return 'auto';
}

/** Remember the choice for the next visit. */
export function remember(choice: Choice): void {
  try {
    window.localStorage.setItem(STORE_KEY, choice);
  } catch {
    // not remembered, then
  }
}

export interface Reading {
  /** Frames a second over the last half second. */
  fps: number;
  /** The mean time from one frame to the next, milliseconds. */
  ms: number;
  /** The longest wait for a frame in that time, milliseconds: a hitch shows here and not in the mean. */
  slowest: number;
}

const PAUSE = 2000; // milliseconds with no frame at all: the page was out of sight, which is not a slow frame

/** Counts frames as they are drawn and gives a reading twice a second. */
export class FrameRate {
  private frames = 0;
  private since = 0;
  private last = 0;
  private slowest = 0;

  /** Call once a frame with the frame's time in milliseconds. A reading every `every` milliseconds, else null. */
  tick(now: number, every = 500): Reading | null {
    if (!this.last || now - this.last > PAUSE) {
      this.last = this.since = now;
      this.frames = 0;
      this.slowest = 0;
      return null;
    }
    this.frames++;
    this.slowest = Math.max(this.slowest, now - this.last);
    this.last = now;
    const elapsed = now - this.since;
    if (elapsed < every) return null;
    const reading = { fps: (this.frames * 1000) / elapsed, ms: elapsed / this.frames, slowest: this.slowest };
    this.frames = 0;
    this.slowest = 0;
    this.since = now;
    return reading;
  }
}

const ORDER: Level[] = ['best', 'balanced', 'fast'];
const WINDOW = 6; // readings a rate is taken over: three seconds, at two readings a second
const SETTLE = 2; // readings left out after a change of level: the new picture and shadow map are being made
const GAIN = 1.15; // a step down has to bring this many times the frames, or it is taken back
const HOLD = 60_000; // milliseconds no further step is tried after one was taken back; doubled each time it happens,
const HOLD_MOST = 16 * 60_000; // up to this
const STALLED = 2; // frames a second: under this the page is being held back (a window out of view), not drawing slowly

export interface Step {
  /** The level to draw at from now on. */
  level: Level;
  /** `slow`: the frames stayed slow at the level above. `no-gain`: the step down brought nothing, so it is taken back. */
  why: 'slow' | 'no-gain';
  /** For `no-gain`: the level that was tried. */
  tried?: Level;
}

/**
 * `auto`: which level to draw at, from the frame rate.
 *
 * It starts at the best picture. While the rate over three seconds stays under what its level asks (`Quality.slow`), it
 * goes one level down. It then looks at the next three seconds: a step that did not bring 15% more frames is taken back,
 * because then it is not the drawing that is slow (a busy machine, a screen that shows 30 frames a second whatever is
 * drawn), and nothing more is tried for a minute, then two, then four. It never goes up by itself otherwise: under the
 * screen's own limit the frame rate cannot say whether a better picture would still be smooth, and a setting that tries,
 * fails and tries again is worse than one that stays. The next visit starts at the best picture again.
 *
 * Feed it only readings taken while nothing is being loaded: turning a tile into scene objects holds frames up and says
 * nothing about how fast the scene is drawn.
 */
export class Governor {
  /** The level it has settled on so far. */
  level: Level = 'best';
  private readonly rates: number[] = [];
  private settling = SETTLE;
  /** The level just left and the rate there, until the step down has been judged. */
  private left?: { level: Level; fps: number };
  private holdUntil = 0;
  private hold = HOLD;

  /** Take a reading's frames a second at time `now` (milliseconds). The step to take, if this reading decides one. */
  feed(fps: number, now: number): Step | null {
    if (fps < STALLED) return null;
    if (this.settling > 0) {
      this.settling--;
      return null;
    }
    this.rates.push(fps);
    if (this.rates.length < WINDOW) return null;
    if (this.rates.length > WINDOW) this.rates.shift();
    const rate = this.rates.reduce((sum, value) => sum + value, 0) / WINDOW;

    if (this.left) {
      const { level: above, fps: was } = this.left;
      this.left = undefined;
      if (rate < was * GAIN) {
        const tried = this.level;
        this.move(above);
        this.holdUntil = now + this.hold;
        this.hold = Math.min(this.hold * 2, HOLD_MOST);
        return { level: above, why: 'no-gain', tried };
      }
    }
    const below = ORDER[ORDER.indexOf(this.level) + 1];
    if (below && now >= this.holdUntil && rate < LEVELS[this.level].slow) {
      this.left = { level: this.level, fps: rate };
      this.move(below);
      return { level: below, why: 'slow' };
    }
    return null;
  }

  private move(level: Level): void {
    this.level = level;
    this.rates.length = 0;
    this.settling = SETTLE;
  }
}
