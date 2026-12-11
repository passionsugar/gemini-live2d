/**
 * Multi-Chain Second-Order Spring-Pendulum Physics Engine for Live2D.
 * Simulates hair flow, ahoge bounce, cat ear recoil, ribbon swing, cat tail wag,
 * and eye highlight micro-jiggle driven by head/body acceleration & direct touch.
 */

class SpringChain {
  constructor({ stiffness = 24, damping = 3.6, mass = 1.0, maxAngle = 20, tipRatio = 0.65 }) {
    this.stiffness = stiffness;
    this.damping = damping;
    this.mass = mass;
    this.maxAngle = maxAngle;
    this.tipRatio = tipRatio;

    // Primary segment (angle) & secondary trailing segment (tip bend)
    this.pos = 0;
    this.vel = 0;
    this.tipPos = 0;
    this.tipVel = 0;
  }

  impulse(force) {
    this.vel += force / this.mass;
    this.tipVel -= (force * 0.45) / this.mass;
  }

  step(dt, targetForce = 0) {
    // Semi-implicit Euler sub-steps for rock-solid stability even if tab lags
    const subSteps = 2;
    const h = Math.min(dt, 0.05) / subSteps;
    for (let i = 0; i < subSteps; i++) {
      const acc = (targetForce - this.stiffness * this.pos - this.damping * this.vel) / this.mass;
      this.vel += acc * h;
      this.pos += this.vel * h;

      // Secondary lagging tip spring coupled to primary segment
      const tipTarget = this.pos * this.tipRatio;
      const tipAcc =
        (this.stiffness * 0.72 * (tipTarget - this.tipPos) -
          this.damping * 0.85 * this.tipVel -
          acc * 0.16) /
        (this.mass * 0.8);
      this.tipVel += tipAcc * h;
      this.tipPos += this.tipVel * h;
    }

    // Soft tanh clamp so extreme drags feel elastic rather than hitting a hard wall
    const lim = this.maxAngle;
    this.pos = lim * Math.tanh(this.pos / lim);
    this.tipPos = lim * 1.15 * Math.tanh(this.tipPos / (lim * 1.15));
  }
}

export class Live2DPhysics {
  constructor(config = null) {
    const c = config?.Chains || {};
    this.chains = {
      hair_back: new SpringChain({ stiffness: c.hair_back?.stiffness ?? 18, damping: c.hair_back?.damping ?? 4.2, mass: 1.4, maxAngle: 12 }),
      hair_side_L: new SpringChain({ stiffness: c.hair_side_L?.stiffness ?? 26, damping: c.hair_side_L?.damping ?? 4.6, mass: 1.05, maxAngle: 13 }),
      hair_side_R: new SpringChain({ stiffness: c.hair_side_R?.stiffness ?? 26, damping: c.hair_side_R?.damping ?? 4.6, mass: 1.05, maxAngle: 13 }),
      hair_bangs: new SpringChain({ stiffness: c.hair_bangs?.stiffness ?? 42, damping: c.hair_bangs?.damping ?? 5.6, mass: 0.78, maxAngle: 6.5 }),
      ahoge: new SpringChain({ stiffness: c.ahoge?.stiffness ?? 44, damping: c.ahoge?.damping ?? 3.4, mass: 0.58, maxAngle: 18, tipRatio: 0.72 }),
      ear_L: new SpringChain({ stiffness: 44, damping: 4.8, mass: 0.65, maxAngle: 13 }),
      ear_R: new SpringChain({ stiffness: 44, damping: 4.8, mass: 0.65, maxAngle: 13 }),
      tail: new SpringChain({ stiffness: 14, damping: 3.1, mass: 1.25, maxAngle: 17, tipRatio: 0.78 }),
      ribbon_L: new SpringChain({ stiffness: 17, damping: 3.4, mass: 1.0, maxAngle: 14, tipRatio: 0.72 }),
      ribbon_R: new SpringChain({ stiffness: 17, damping: 3.4, mass: 1.0, maxAngle: 14, tipRatio: 0.72 }),
      arm_L: new SpringChain({ stiffness: 24, damping: 4.8, mass: 1.25, maxAngle: 7 }),
      arm_R: new SpringChain({ stiffness: 24, damping: 4.8, mass: 1.25, maxAngle: 7 }),
      eye_hl_x: new SpringChain({ stiffness: 64, damping: 5.8, mass: 0.45, maxAngle: 3 }),
      eye_hl_y: new SpringChain({ stiffness: 64, damping: 5.8, mass: 0.45, maxAngle: 3 }),
      head_bounce_y: new SpringChain({ stiffness: 52, damping: 5.4, mass: 0.85, maxAngle: 7 }),
    };

    this.prev = { ax: 0, ay: 0, az: 0, bx: 0, ex: 0, ey: 0 };
    this.time = 0;

    // Organic idle cat-ear twitch scheduler
    this.nextEarTwitch = 2.6;
    this.earTwitchSide = 0;
  }

  impulse(name, force) {
    if (this.chains[name]) {
      this.chains[name].impulse(force);
    }
  }

  /**
   * Advance all physics chains by dt seconds using current Live2D parameters.
   */
  update(dt, params, physicsStrength = 1.0) {
    const safeDt = Math.max(0.001, Math.min(dt, 0.05));
    this.time += safeDt;
    const t = this.time;

    const ax = params.ParamAngleX || 0;
    const ay = params.ParamAngleY || 0;
    const az = params.ParamAngleZ || 0;
    const bx = params.ParamBodyAngleX || 0;
    const ex = params.ParamEyeBallX || 0;
    const ey = params.ParamEyeBallY || 0;
    const breath = params.ParamBreath || 0;
    const tailSpeed = params.ParamTailSpeed ?? 1.0;

    // Inertial velocities (head/body motion kicks hair & dangling parts)
    const vAx = (ax - this.prev.ax) / safeDt;
    const vAy = (ay - this.prev.ay) / safeDt;
    const vAz = (az - this.prev.az) / safeDt;
    const vBx = (bx - this.prev.bx) / safeDt;
    const vEx = (ex - this.prev.ex) / safeDt;
    const vEy = (ey - this.prev.ey) / safeDt;

    this.prev = { ax, ay, az, bx, ex, ey };

    const s = physicsStrength;
    // Gentle silk-like ambient breeze
    const breeze = (Math.sin(t * 1.05) * 0.6 + Math.sin(t * 2.1 + 0.8) * 0.4) * 1.65 * s;

    // Restrained gravity tilt pull & inertial kick
    const headLateralKick = (-vAx * 0.38 - vAz * 0.45 - vBx * 0.55) * s;
    const gravityRoll = -az * 0.45 * s;

    this.chains.hair_back.step(safeDt, gravityRoll * 1.0 + headLateralKick * 0.85 + breeze * 1.1);
    this.chains.hair_side_L.step(safeDt, gravityRoll * 0.9 + headLateralKick * 0.72 + breeze * 0.75 + Math.sin(t * 1.5) * 0.8 * s);
    this.chains.hair_side_R.step(safeDt, gravityRoll * 0.9 + headLateralKick * 0.72 + breeze * 0.75 + Math.sin(t * 1.5 + 1.1) * 0.8 * s);
    this.chains.hair_bangs.step(safeDt, gravityRoll * 0.42 + headLateralKick * 0.34 + breeze * 0.28);
    this.chains.ahoge.step(safeDt, -az * 0.65 * s + headLateralKick * 0.88 + Math.sin(t * 1.85) * 1.6 * s - vAy * 0.2 * s);

    // Occasional subtle cat-ear micro-twitch
    this.nextEarTwitch -= safeDt;
    if (this.nextEarTwitch <= 0) {
      this.nextEarTwitch = 4.2 + Math.random() * 5.8;
      const pick = Math.random();
      if (pick < 0.45) {
        this.chains.ear_L.impulse(-16 * s);
      } else if (pick < 0.9) {
        this.chains.ear_R.impulse(16 * s);
      } else {
        this.chains.ear_L.impulse(-12 * s);
        this.chains.ear_R.impulse(12 * s);
      }
    }
    this.chains.ear_L.step(safeDt, (-vAz * 0.2 - vAy * 0.14) * s);
    this.chains.ear_R.step(safeDt, (-vAz * 0.2 + vAy * 0.14) * s);

    // Graceful cat tail sway
    const tailWagForce =
      (Math.sin(t * 1.85 * tailSpeed) * 6.5 + Math.sin(t * 3.7 * tailSpeed + 0.9) * 2.1) * s -
      vBx * 0.42 * s;
    this.chains.tail.step(safeDt, tailWagForce);

    // Coattail ribbons gentle sway
    const bodyKick = (-vBx * 0.58 - vAx * 0.16) * s;
    this.chains.ribbon_L.step(safeDt, bodyKick + breeze * 0.9 + Math.sin(t * 1.35) * 1.1 * s);
    this.chains.ribbon_R.step(safeDt, bodyKick + breeze * 0.9 + Math.sin(t * 1.35 + 0.7) * 1.1 * s);

    // Arms subtle secondary sway from breathing & body lean
    this.chains.arm_L.step(safeDt, (-bx * 0.22 - vBx * 0.22 + (breath - 0.5) * 4.5) * s);
    this.chains.arm_R.step(safeDt, (-bx * 0.22 - vBx * 0.22 - (breath - 0.5) * 4.5) * s);

    // Eye catchlights micro-jiggle
    this.chains.eye_hl_x.step(safeDt, (-vEx * 1.4 - vAx * 0.08) * s);
    this.chains.eye_hl_y.step(safeDt, (-vEy * 1.4 - vAy * 0.08) * s);

    // Head pet bounce
    this.chains.head_bounce_y.step(safeDt, 0);
  }

  get state() {
    return this.chains;
  }
}
