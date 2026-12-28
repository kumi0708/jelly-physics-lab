# Jelly Physics Lab

[日本語](README.md) | English

Two jellies, each with its own stiffness and weight. Drop them, hang them, press them, shake them or throw a cloth over them, always under the same conditions. It is a soft-body lab that runs entirely in the browser, and you can switch the solver between XPBD and NeDO, a pretrained neural solver. (The interface is in Japanese.)

**Demo: https://kumi0708.github.io/jelly-physics-lab/**

![Grabbing and lifting the left jelly](docs/images/hero.jpg)

|Grab and pull|Pull the cloth, and the jellies move too|Drop both|
|---|---|---|
|![Grab](docs/images/grab.gif)|![Cloth](docs/images/cloth.gif)|![Drop](docs/images/drop.gif)|

The wobble is not a sine-wave animation. Each jelly is filled with tetrahedra. Particle masses, springs, volumes and contacts are solved 420–600 times per second, and the result is drawn as it is.

## Controls

| | Desktop | Phone |
|---|---|---|
| Grab | Left-drag a jelly or the cloth | Drag with one finger |
| Poke | Click | Tap |
| Orbit | Right-drag, or drag empty space | Drag empty space with one finger |
| Zoom | Wheel | Pinch |
| Pan | Shift + drag | — |

Keyboard: `Space` pause, `.` single step, `S` slow motion, `R` reset, `C` reset camera, `F` full screen, `H` hide the UI.

The left and right panels set material, shape, color, hardness, elasticity, viscosity, mass, size, damping, plasticity, friction, restitution, opacity and refractive index separately. The color of the cloth and net can be picked under 布の色 in the bottom panel. You can also grab both jellies at once, sync the settings, swap sides, or copy one side to the other.

## Experiments

| Mode | What to compare |
|---|---|
| Floor (床面) | Sag under gravity and how the wobble settles |
| Cloth (布をかぶせる) | One cloth over both. Push through it, or pull it to move the jellies |
| Drop (落下) | Squash, bounce and after-shake |
| Collide (衝突) | Rebound with different mass and elasticity |
| Compress (圧縮) | Flattening under equal force, and recovery speed |
| Holes and net (穴・ネット) | The softer jelly bulges further through the holes |
| Vibrate (振動) | Each side resonates at its own frequency |
| Pull (引っ張り) | Stretch under equal force, and the deformation that remains |
| Hang (吊り下げ) | Stretch under its own weight, swinging, and side-to-side hits |
| Slope (斜面) | When each side starts to slide |
| Rotate (回転) | Lean from centrifugal force, and the speed at which each side slips |

|Cloth|Net|Compress|
|---|---|---|
|![Cloth](docs/images/cloth.jpg)|![Net](docs/images/net.jpg)|![Compress](docs/images/compress.jpg)|

There are nine material presets: fruit jelly, agar, gummy, custard pudding, mizu-yokan, konjac, slime, high-elastic gel and low-elastic gel. Their values are **approximations** chosen by look and feel, not measured properties.

## Look inside

The "技術可視化" panel overlays the physics mesh, tetrahedra, particles, constraints, contact points and normals, velocity, strain, volume error, center of mass and cloth tension. It also plots deformation and wobble.

![Tetrahedra overlay](docs/images/internals.jpg)

## How it works

```mermaid
flowchart LR
  UI[Input and UI] -->|commands| E{Solver and backend}
  E -->|default| W[Web Worker<br>TypeScript XPBD]
  E -->|opt-in| G[WebGPU Compute<br>WGSL XPBD]
  E -->|opt-in| D[WebGPU Compute<br>pretrained NeDO]
  E -->|no Worker| M[Main thread]
  W --> S[Particle positions and velocities]
  G --> S
  D --> S
  M --> S
  S --> R[Three.js WebGPURenderer + TSL<br>WebGPU / WebGL 2]
  S --> X[Metrics, graphs, overlays]
```

Built with Three.js r188, TSL, WGSL, TypeScript and Vite. No image, model or sound assets are used. The room and every surface are generated in code.

### XPBD

The solver uses "small steps" XPBD: many substeps, with each constraint solved once per substep. For a constraint $C(\mathbf{x})=0$ the correction is

$$
\Delta\lambda=\frac{-C-\gamma\thinspace \nabla C\cdot(\mathbf{x}-\mathbf{x}^{n})}{(1+\gamma)\sum_i w_i|\nabla_i C|^2+\tilde\alpha},\qquad
\Delta\mathbf{x}_i=w_i\nabla_i C\thinspace \Delta\lambda,\qquad
\tilde\alpha=\frac{\alpha}{h^2},\quad \gamma=\frac{\tau}{h}
$$

Here $\alpha$ is compliance and $\tau$ is a viscous time constant. Stiffness depends little on iteration count or step size, so the hardness slider keeps its meaning across quality levels. Gels stiffen as they stretch, so $\tilde\alpha$ is scaled by $1/(1+9\varepsilon^2)$ for strain $\varepsilon$.

```mermaid
flowchart TD
  A[Move rigs and fingers] --> B[Predict positions with gravity and damping]
  B --> C[Attachments and grabs]
  C --> D[Distance constraints: jelly / cloth]
  D --> F[Volume constraints: tetrahedra]
  F --> H[Shape matching]
  H --> I[Contacts: mutual, self, cloth, solids + friction]
  I --> J[Update velocities from positions]
  J -->|7 to 10 times per 1/60 s| A
```

### Inside the soft body

The jelly is not a hollow skin. Layers of concentric hexagonal grids form prisms, and each prism is split into three tetrahedra.

- **Distance constraints** carry elasticity, viscosity and plasticity per edge. Past the yield strain, the rest length itself changes and the shape stays deformed.
- **Volume constraints** use $C=V-V_0$ per tetrahedron, with $V=\frac16(\mathbf{p}_1\times\mathbf{p}_2)\cdot\mathbf{p}_3$. This is why a pressed jelly bulges sideways.
- **Shape matching** finds the best rotation $\mathbf{R}$ per region and pulls particles toward $\mathbf{g}_i=\mathbf{c}+\mathbf{R}\mathbf{r}_i$.
- The fine render surface and the bubbles are bound to the inner particles with moving least squares.

### Cloth and two-way contact

The cloth is a particle grid with stretch, shear and bending constraints. The jelly surface is treated as an implicit surface built from points with normals, blended with weights $b_k$.

$$
C=\tfrac12\Big[\bar{\mathbf{n}}\cdot(\mathbf{x}-\bar{\mathbf{p}})+\sum_k b_k\thinspace \mathbf{n}_k\cdot(\mathbf{x}-\mathbf{x}_k)\Big]-h
$$

Each correction goes to **both** the cloth particle and the jelly surface points, split by mass. The cloth's weight therefore squashes the jelly, and pulling the cloth moves the jelly. Coulomb friction, cloth self-collision, jelly–jelly contact and jelly self-collision are solved in the same stage. Wet jelly clings to plates and cloth, so the friction coefficient is multiplied by 3 between jelly and table and by 9 between jelly and cloth. These factors are tuned by eye, not measured. Neighbors come from a spatial hash.

### GPU solver

[`src/gpu/solver.wgsl`](src/gpu/solver.wgsl) solves the same constraints as the CPU version with WebGPU Compute.

- Distance and volume constraints are **graph-colored**, so only constraints that share no particle run together.
- The spatial hash is a linked list built with `atomicExchange`.
- Contacts and shape matching add corrections through fixed-point `atomicAdd`, then apply them.
- Results are read back asynchronously, so rendering never waits.

To use it, open 共通設定 → XPBD の計算装置 → GPU, or add `?engine=gpu` to the URL. The status line shows the backend that is really running. It never says "GPU物理" when physics is on the CPU.

### NeDO (pretrained neural solver)

Open 共通設定 → 物理の解き方 → NeDO, or add `?solver=nedo` to the URL, to solve with the [Neural Deformable Optimizer](https://github.com/zhojyu/nedo) ([paper](https://arxiv.org/abs/2612.31513)). It **requires WebGPU**. Without it, the app says so and stays on XPBD.

NeDO does not predict motion directly. It treats one implicit Euler step as an energy minimization, feeds the gradient to a small graph neural network (about 110k parameters), and gets back which way to move and how far. It is a **learned iterative optimizer**.

```mermaid
flowchart LR
  A[Predict positions from inertia] --> B[Gradient: elasticity, cloth, viscosity, contact, friction]
  B --> C[NeDO network<br>gradient and history → update and step size]
  C -->|8 iterations| B
  C --> D[Fix remaining penetration, update velocity]
  D -->|2 steps per 1/60 s| A
```

The weights are the officially published ones, with their values unchanged. A test checks that inference matches the official PyTorch code to within 1e-4 relative error (CPU reference version, single precision). At run time, devices that support it use half precision. Differences from the official implementation:

- The PyTorch / CUDA code was rewritten in TypeScript and WGSL.
- The jelly uses the same Stable Neo-Hookean solid as the official code. Cloth springs, viscosity, strain hardening and plasticity were added here, and the weights were not retrained for them.
- The official penetration-prevention step (DAT) was not ported. The contact correction from the XPBD solver is used instead.
- Stiffness values were tuned so that sag and stretch come close to the XPBD version.

In 技術可視化, the "Solver" row shows how far the gradient dropped over the 8 iterations, for each jelly.

### Rendering

Jelly thickness is measured from the camera and colored with the Beer–Lambert law. The background is refracted, and Fresnel reflection and scattering are added. Thickness is also measured from the sun to make the tinted shadows and caustics on the bench.

## Performance

Measured on an Apple M2 with headless Chromium and WebGPU. Your results will differ. "Physics" is the compute time for 1/60 s of simulation.

Rendering headroom (1920×1080, no vsync, CPU physics):

| Quality | Particles (floor / cloth) | Physics (floor / cloth) | Rendering (floor / cloth) |
|---|---|---|---|
| Low | 444 / 1,157 | 1.3 / 4.1 ms | 385 / 384 FPS |
| Medium | 854 / 2,054 | 2.2 / 8.9 ms | 297 / 300 FPS |
| High | 1,456 / 3,306 | 5.4 / 15.5 ms | 167 / 169 FPS |

Cloth figures were measured before the cloth was enlarged (1,157 / 2,054 / 3,306 particles). With cloth, the app now uses 1,380 at Low, 2,418 at Medium and 3,343 at High. The same applies to the tables below.

CPU against GPU (1920×1080, 60 Hz):

| Condition | CPU physics (Worker) | GPU physics |
|---|---|---|
| High, cloth | 12.0 ms, 60 FPS | 16.7 ms, 35 FPS |

At this scale **the GPU version is slower**. There are only a few thousand particles, and solving the colored constraints in order takes many small dispatches, whose overhead dominates. Physics also competes with rendering for the GPU. `Auto` therefore picks the CPU version.

NeDO (1920×1080, 60 Hz). Below 100% of real time, the simulation plays in slow motion. These are provisional numbers, taken while other heavy work was running:

| Quality | Physics (floor / cloth) | Rendering (floor / cloth) | Real-time ratio (floor / cloth) |
|---|---|---|---|
| Low | 5.7 / 10.1 ms | 60 / 60 FPS | 100 / 100% |
| Medium | 7.9 / 24.9 ms | 60 / 21 FPS | 100 / 53% |
| High | 16.7 / 35.1 ms | 30 / 15 FPS | 72 / 36% |

At the scale of this app, XPBD is faster. With quality set to `Auto`, NeDO runs at Low.

## Requirements

- A browser with WebGPU is recommended. Without it, or if WebGPU draws nothing, the app switches to WebGL 2 with CPU physics.
- Quality can be Low, Medium, High, Ultra or Auto. When frames stay slow, Auto lowers the resolution first and then the quality.

<img src="docs/images/mobile.jpg" alt="Phone layout" width="260">

## Run it locally

Node.js 22 or later is required.

```bash
npm install
npm run dev        # development server
npm run build      # type check and production build (dist/)
npm test           # 72 physics tests
```

The browser tests need Playwright's Chromium (`npx playwright install chromium`). Run them while the development server is up.

```bash
npm run test:e2e              # 54 checks: input, all modes, phone, no WebGPU, memory
node scripts/compare.mjs medium 3 floor cloth   # compare CPU and GPU results
node scripts/solvers.mjs all 2.5                # compare XPBD and NeDO in the same experiments
node scripts/bench.mjs cpu high floor,cloth     # benchmark (cpu / gpu / nedo)
node scripts/webkit.mjs /tmp/wk "" webgl          # first-visit startup time in WebKit, the engine used on iOS
```

URL options: `?mode=cloth&q=high&engine=gpu`, `?solver=nedo` for NeDO, and `?webgl` to force WebGL 2.

## Known limitations

- Material values are visual approximations. Do not use them for food testing or engineering.
- GPU physics reads positions back before drawing. Rendering directly from GPU buffers, which would pay off at large particle counts, is not implemented.
- NeDO uses implicit Euler with larger steps, so wobbles and swings die out sooner than with XPBD. It stops after 8 iterations, which leaves some error, for example in cloth contact. Very soft, highly plastic materials stretch further than with XPBD.
- The physics accuracy setting applies to XPBD only. It does not change NeDO's iteration count.
- The jelly cannot be cut. If you pull extremely hard, the grab gives way instead.
- A very fast cloth can partly pass through a jelly.
- Cloth layers can overlap slightly inside tight folds.
- Refraction uses on-screen data, so objects outside the view do not appear in it.
- Phones were tested in the iOS 27 simulator (Safari, WebGL 2) and by emulating screen size and touch. Speed on a real phone has not been measured.
- The first visit takes from a few seconds to over ten seconds while the device compiles shaders. Later visits are faster.

## Third-party work

- Pretrained weights from [NeDO](https://github.com/zhojyu/nedo) (Zhou et al., Apache License 2.0). See [`public/nedo/NOTICE.txt`](public/nedo/NOTICE.txt) for the source and changes, and [`public/nedo/LICENSE`](public/nedo/LICENSE) for the license.
