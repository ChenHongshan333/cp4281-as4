"""The fixed section 1.5 simulation protocol; no alternative training settings."""

from dataclasses import asdict, dataclass
from functools import lru_cache
from importlib.metadata import version

import pyb2d3 as b2d


@dataclass(frozen=True)
class SimulationSettings:
    binding: str = 'pyb2d3'
    binding_version: str = '0.11.1'
    engine: str = 'Box2D v3.1'
    gravity: tuple[float, float] = (0.0, -10.0)
    fps: int = 60
    frames: int = 300
    steps_per_frame: int = 8
    sub_steps: int = 2
    contact_hertz: float = 120.0
    contact_damping_ratio: float = 10.0
    contact_push_speed: float = 3.0
    sleeping: bool = False

    @property
    def frame_dt(self):
        return 1 / self.fps

    @property
    def step_dt(self):
        return self.frame_dt / self.steps_per_frame

    def metadata(self):
        result = asdict(self)
        result['gravity'] = list(self.gravity)
        result.update(frame_dt_s=self.frame_dt, step_dt_s=self.step_dt,
                      final_frame_time_s=(self.frames - 1) / self.fps,
                      steps_per_episode=(self.frames - 1) * self.steps_per_frame,
                      sub_steps_per_episode=(self.frames - 1) * self.steps_per_frame * self.sub_steps)
        return result


SETTINGS = SimulationSettings()


@lru_cache(maxsize=1)
def check_engine_version():
    installed = version(SETTINGS.binding)
    if installed != SETTINGS.binding_version:
        raise RuntimeError(f'Expected {SETTINGS.binding}=={SETTINGS.binding_version}; found {installed}.')
    return installed


def create_world():
    check_engine_version()
    world = b2d.World(gravity=SETTINGS.gravity)
    world.sleeping_enabled = SETTINGS.sleeping
    world.set_contact_tuning(SETTINGS.contact_hertz, SETTINGS.contact_damping_ratio,
                             SETTINGS.contact_push_speed)
    return world
