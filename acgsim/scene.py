"""Host-side scene description.

Everything here is plain NumPy. `World` (acgsim/world.py) uploads it to the GPU once.

Conventions
-----------
* z is up (same as Blender), lengths in metres, time in seconds.
* All particles share one radius r. Particles are sampled on a lattice of spacing 2r,
  the SPH kernel radius is h = 4r (≈30 neighbours).
* Masses are *relative to a fluid particle*: a fluid particle has inverse mass w = 1,
  a rigid particle of density rho has w = rho_water / rho, a cloth vertex has
  w = m_fluid / m_vertex. Gravity does not depend on mass, so only ratios matter.
"""

from dataclasses import dataclass, field
from typing import Callable, List, Optional

import numpy as np

FLUID, CLOTH, RIGID, INACTIVE = 0, 1, 2, 3  # INACTIVE: left the domain, ignored
WATER_DENSITY = 1000.0

# collider types: infinite plane, open-top box, open-top tub (a solid wall of revolution, sloped)
PLANE, TANK, TUB = 0, 1, 2


@dataclass
class SimParams:
    radius: float = 0.005
    fps: float = 60.0
    substeps: int = 10
    iterations: int = 2
    gravity: tuple = (0.0, 0.0, -9.81)
    domain_min: tuple = (-1.0, -1.0, -0.1)
    domain_max: tuple = (1.0, 1.0, 1.5)
    # PBF fluid
    fluid_relaxation: float = 0.01     # CFM epsilon relative to the rest-state gradient norm
    scorr_k: float = 0.02              # artificial pressure (tensile instability) strength
    scorr_n: int = 4
    scorr_dq: float = 0.25             # |dq| as a fraction of h
    vorticity: float = 0.1             # vorticity confinement strength (1/s units scaled by h)
    xsph: float = 12.0                 # XSPH viscosity: rate (1/s) at which velocities relax to the neighbour mean
    fluid_cohesion: float = 0.0       # 0 = unilateral density constraint; >0 = weak attraction when sparse
    fluid_cohesion_fade: Optional[tuple] = None  # (lo, hi): cohesion fades out below these density ratios
                                       # rho / rho0, so one-particle filaments (~0.2) can break into
                                       # droplets as real ones would (Rayleigh-Plateau); None: off
    fluid_adhesion: Optional[float] = 0.0  # the same between water and solid particles (None: = cohesion);
                                       # 0: water does not cling to bodies (real adhesion is far too weak
                                       # at this scale to hold a dart or a duck)
    fluid_wall_density: bool = False   # colliders add the density of the fluid that would fill their side
                                       # (water at a wall is not under-dense; see physics/fluid.py)
    cloth_iterations: int = 1          # cloth constraint sweeps per solver iteration (cheap, stiffer cloth)
    # contacts
    friction_static: float = 0.5
    friction_dynamic: float = 0.35
    fluid_wall_friction: float = 0.02
    fluid_cloth_friction: Optional[float] = None  # water on cloth triangles (None: fluid_wall_friction)
    fluid_solid_gap: float = 2.0       # fluid-solid contact distance in units of r
    shell_thickness: float = 1.5       # particle-to-cloth-triangle contact distance in units of r
    cloth_dry_time: float = 30.0       # e-folding time of the exported cloth wetness (s)
    cloth_self_filter: float = 2.6     # skip cloth self-contacts whose rest distance < this * 2r
    max_speed: float = 25.0
    damping: float = 0.0               # global linear velocity damping per second
    settle_time: float = 0.0           # pre-roll: until this time the damping is settle_damping, so a
    settle_damping: float = 0.0        # scene (e.g. a hanging balloon) starts its shot at rest; cohesion
                                       # and adhesion ramp in over it (no start-up jerk of the free surface)
    sor: float = 1.0                   # over-relaxation for averaged (Jacobi) contact corrections


@dataclass
class Cloth:
    vertices: np.ndarray                  # (V,3) world-space rest/initial positions
    triangles: np.ndarray                 # (T,3)
    areal_density: float = 0.15           # kg / m^2
    stretch_compliance: float = 0.0       # XPBD compliance in m/N (SI); 0 = inextensible
    bend_compliance: float = 1.0          # m/N, bending is soft
    pinned: np.ndarray = field(default_factory=lambda: np.zeros(0, np.int64))
    pre_tension: float = 1.0              # rest length = pre_tension * initial length (<1 = pre-stretched)
    tear_strain: float = 0.0              # >0: stretch constraints break above this strain
    crack_strain: float = 0.0             # lower threshold next to a tear (crack tip); 0 = tear_strain
    max_inv_mass: float = 8.0             # clamp mass ratio fluid/cloth for stability
    long_range: bool = True               # long-range attachments to pinned vertices
    long_range_slack: float = 0.15        # allowed extra distance to a pin (fraction of rest)
    pin_motion: Optional[Callable[[float], np.ndarray]] = None  # t -> (P,3) positions of the pinned vertices
    name: str = "cloth"


@dataclass
class RigidBody:
    local_points: np.ndarray              # (n,3) particle positions in the body frame, centred at the
                                          # centre of mass (geometry.shapes._rigid does the centring)
    mesh_vertices: np.ndarray             # render mesh in the body frame
    mesh_triangles: np.ndarray
    density: float = 500.0                # kg / m^3
    particle_density: Optional[np.ndarray] = None  # (n,) kg / m^3 per particle (None: `density` for all),
                                          # for bodies made of several materials (a dart's tungsten barrel)
    position: tuple = (0.0, 0.0, 0.0)
    rotation: np.ndarray = field(default_factory=lambda: np.eye(3))
    velocity: tuple = (0.0, 0.0, 0.0)
    angular_velocity: tuple = (0.0, 0.0, 0.0)
    name: str = "rigid"
    release_time: float = 0.0             # held in place (inverse mass 0) until this time, then it
                                          # starts with `velocity` / `angular_velocity` (a throw)
    material: Optional[dict] = None       # rendering only, for bodies without a model: {"color",
                                          # "roughness", "metallic", "inputs": {Principled BSDF input: value},
                                          # "texture": wood under the paint, "grain": how much of it shows
                                          # (0 - 1), "uv_scale": its repeats per metre, "bevel": edge radius (m)}
    render_model: Optional[dict] = None   # {"path": glTF relative to repo, "matrix": 4x4 model->body frame}
    sharp: bool = False                   # pierces cloth: a triangle it penetrates is cut (a dart, a needle)

    def densities(self) -> np.ndarray:
        """Density of every particle (kg / m^3); particles are equal volumes, so masses are proportional."""
        if self.particle_density is None:
            return np.full(len(self.local_points), float(self.density))
        return np.asarray(self.particle_density, float)


@dataclass
class Collider:
    kind: int                             # PLANE, TANK or TUB
    a: tuple = (0.0, 0.0, 0.0)            # plane: a point on it | tank: centre | tub: centre of the floor's top
    b: tuple = (0.0, 0.0, 1.0)            # plane: normal | tank: half extents |
                                          # tub: inner radius at the floor, at the rim, rim height above the floor
    friction: float = 0.5                 # Coulomb friction for solids (fluid uses fluid_wall_friction)
    thickness: float = 0.03               # tub: wall thickness
    name: str = "collider"


@dataclass
class Emitter:
    """A nozzle pouring water between `start` and `stop`: layers of particles on the lattice points of a
    disc of `radius` around `center`, leaving along `direction` at `speed`. A moving nozzle (the spout
    of a watering can being tilted) gives motion(t) -> (center, direction, speed) instead, with t the
    time since `start` (so restarting the emitter replays the motion); speed 0 is no flow.

    A watering can's rose is a perforated dome: only the lattice points of its holes pour (`holes`, the
    open share of the disc, a fixed random pattern), and each jet leaves along the dome's normal, i.e.
    away from its centre of curvature `dome` behind the face, so the spray fans out."""
    center: tuple = (0.0, 0.0, 0.0)
    direction: tuple = (0.0, 0.0, -1.0)
    radius: float = 0.01
    speed: float = 1.0
    start: float = 0.0
    stop: float = 1e9
    spread_deg: float = 0.0               # random cone half-angle of the emitted velocities (a shower)
    holes: float = 1.0                    # share of the disc's lattice points that pour
    dome: float = 0.0                     # radius of curvature of the face (m); 0: flat, parallel jets
    motion: Optional[Callable] = None

    LAYER = 1.05  # distance between layers in particle spacings: just below rest density, no compressed jet

    def pose(self, t: float):
        """Centre, unit direction and speed (>= 0) of the nozzle at time t."""
        c, d, speed = (self.motion(t - self.start) if self.motion is not None
                       else (self.center, self.direction, self.speed))
        d = np.asarray(d, float)
        return np.asarray(c, float), d / np.linalg.norm(d), max(float(speed), 0.0)

    def disc(self, spacing: float) -> np.ndarray:
        """In-plane offsets of one layer: the lattice points (spacing apart) inside the nozzle, or of
        its holes."""
        k = int(np.ceil(self.radius / spacing))
        ij = np.stack(np.meshgrid(np.arange(-k, k + 1), np.arange(-k, k + 1), indexing="ij"), -1).reshape(-1, 2)
        ij = ij * spacing
        ij = ij[(ij ** 2).sum(1) <= self.radius * self.radius]
        if self.holes < 1.0:
            ij = ij[np.sort(np.random.default_rng(0).permutation(len(ij))[:round(self.holes * len(ij))])]
        return ij

    def count(self, spacing: float) -> int:
        """Particles emitted from start to stop (for sizing the particle buffers)."""
        if self.stop > 1e8:
            raise ValueError("an emitter that never stops needs an explicit capacity")
        dt = 1e-3
        length = sum(self.pose(t)[2] for t in np.arange(self.start, self.stop, dt)) * dt
        return int(np.ceil(length / (self.LAYER * spacing))) * len(self.disc(spacing))


@dataclass
class Event:
    time: float
    action: Callable  # action(world)
    done: bool = False


class Scene:
    def __init__(self, params: SimParams, name: str = "scene"):
        self.params = params
        self.name = name
        self.fluid_blocks: List[np.ndarray] = []
        self.fluid_velocities: List[np.ndarray] = []
        self.cloths: List[Cloth] = []
        self.rigids: List[RigidBody] = []
        self.colliders: List[Collider] = []
        self.emitters: List[Emitter] = []
        self.events: List[Event] = []
        self.extra_fluid_capacity = 0
        self.render: dict = {}

    @property
    def spacing(self) -> float:
        return 2.0 * self.params.radius

    # ---------------------------------------------------------------- fluid
    def add_fluid_box(self, lo, hi, velocity=(0.0, 0.0, 0.0), jitter: float = 0.0, seed: int = 0):
        d = self.spacing
        lo = np.asarray(lo, float)
        hi = np.asarray(hi, float)
        counts = np.maximum(1, np.floor((hi - lo) / d).astype(int))
        g = np.stack(np.meshgrid(*[np.arange(c) for c in counts], indexing="ij"), -1).reshape(-1, 3)
        pts = lo + (g + 0.5) * d
        if jitter > 0:
            pts += np.random.default_rng(seed).uniform(-jitter, jitter, pts.shape) * d
        self._add_fluid(pts, velocity)
        return len(pts)

    def add_fluid_points(self, pts, velocity=(0.0, 0.0, 0.0)):
        self._add_fluid(np.asarray(pts, float), velocity)

    def _add_fluid(self, pts, velocity):
        self.fluid_blocks.append(pts.astype(np.float32))
        self.fluid_velocities.append(np.broadcast_to(np.asarray(velocity, np.float32), pts.shape).copy())

    def add_emitter(self, emitter: Emitter, capacity: int):
        self.emitters.append(emitter)
        self.extra_fluid_capacity += int(capacity)

    # ---------------------------------------------------------------- solids
    def add_cloth(self, cloth: Cloth):
        self.cloths.append(cloth)
        return cloth

    def add_rigid(self, body: RigidBody):
        self.rigids.append(body)
        return body

    def add_collider(self, collider: Collider):
        self.colliders.append(collider)
        return collider

    def at(self, time: float, action: Callable):
        self.events.append(Event(time, action))
