"""What the platform offers: the evals a caller may name, the tasks a caller may compose into one, and the real robots.

Every registered user sees the evals a submission names and the tasks its personal organization can run.
A customer grant adds the rig's evals and tasks.
"""

from __future__ import annotations

from platform_client.enums import CameraVantage, Placement, RigShape, StartPose, StationName
from platform_client.eval_plan import Clutter
from platform_client.tasks import TaskRef
from positronic_evals.evals import EvalRef
from positronic_evals.slug import Slugged
from pydantic import AwareDatetime, BaseModel, Field


class TaskSummary(BaseModel):
    """`catalog.tasks` — one task the caller may put in a plan, as the catalogue states it.

    `embodiments` lists the rig shapes the task runs on: a plan that states the task names a `rig_shape`
    whose `arms` is one of them. `tote_placement` and `external_cameras` list the sides a plan may choose,
    or ask `random` to draw from. `external_cameras` is keyed by the mount name the task defines.
    `default_cap_per_episode_sec` applies when the plan states no cap. `clutter` applies when the
    plan states none; a task carrying neither draws no clutter objects. `start_pose` applies when
    the plan states none. `own` is true for a task that an organization of the caller wrote for itself.
    """

    id: TaskRef
    embodiments: list[RigShape]
    task: str
    setup: str = ''
    total_items: int | None = None
    objects: list[str] = Field(default_factory=list)
    tote_placement: list[Slugged[Placement]] = Field(default_factory=list)
    camera_vantage: Slugged[CameraVantage] | None = None
    external_cameras: dict[str, list[Slugged[Placement]]] = Field(default_factory=dict)
    default_cap_per_episode_sec: int | None = None
    clutter: Clutter | None = None
    start_pose: Slugged[StartPose] = StartPose.nominal
    own: bool = False


class EvalSummary(BaseModel):
    """`catalog.evals` — one eval `submissions.create` accepts by name, with a policy image.

    `tasks` names what the eval runs, in the embodiment's own spelling. `composable` is true for an
    eval built from catalogue tasks: a caller may compose a plan over the same tasks. A pinned eval
    fixes its trials and accepts no `tasks` from the caller.
    """

    id: EvalRef
    embodiment: str
    tasks: list[str] = Field(default_factory=list)
    composable: bool
    primary_metric: str | None = None
    description: str = ''


class StationSummary(BaseModel):
    """One station of a robot: the `station` that a plan states as `id`, with a title and a description for a person.

    `paused` says whether the station takes no episode now. None where the platform does not know. `images` names the
    camera images in the newest recording of the station, and `images_at` is the time of that recording. The next
    episode can have other images. Both are None where the platform does not give them.
    """

    id: StationName
    title: str
    description: str
    paused: bool | None = None
    images: list[str] | None = None
    images_at: AwareDatetime | None = None


class EmbodimentSummary(BaseModel):
    """`catalog.embodiments` — one real robot that a new plan can name now.

    `id` is the `rig_shape` that the plan states. The robot runs each task whose `embodiments` lists its `arms`.
    `title` is a short name for a person. `description` states what a policy author needs: the arms and their joints,
    the gripper, and the cameras with their observation keys. `stations` lists the stations that a plan of the caller
    can name. It is empty where the caller can choose no station, and None where the platform does not list them.
    """

    id: RigShape
    arms: RigShape
    title: str
    description: str
    stations: list[StationSummary] | None = None


class TaskListResponse(BaseModel):
    tasks: list[TaskSummary] = Field(default_factory=list)


class EvalListResponse(BaseModel):
    evals: list[EvalSummary] = Field(default_factory=list)


class EmbodimentListResponse(BaseModel):
    embodiments: list[EmbodimentSummary] = Field(default_factory=list)
