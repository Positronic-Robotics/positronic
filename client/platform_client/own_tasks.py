"""The own tasks of an organization: a rig task that it writes for itself, which the task catalogue does not hold.

The platform takes one from an organization that it invited, and its staff check each one. A plan of that organization
names an approved own task by its `id`, as it names a task of the catalogue.
"""

from __future__ import annotations

from platform_client.enums import OwnTaskState, RigShape
from platform_client.ids import OrgSlug
from platform_client.model_config import INPUT_MODEL_CONFIG
from platform_client.tasks import TaskRef
from positronic_evals.slug import Slugged
from pydantic import AwareDatetime, BaseModel, Field, PositiveInt


class OwnTaskText(BaseModel):
    """What an organization writes of its task. The platform owns the limits of each field, and its refusal names the
    field.

    `name` is one to three lower-case words joined by hyphens, and the task id holds it. `task` is the instruction that
    the policy gets. The operator lays out `setup` before each episode, and `success` says what makes an episode a
    success. `objects` are names of the object kit, and the arm moves the first one. `object_counts` gives the copies of
    an object where a run lays out more than one. `dangers` says what in the scene can hurt a person or the rig, or that
    nothing can. Only the organization and the staff who check the task read it.
    """

    name: str
    task: str
    setup: str
    success: str
    objects: list[str]
    object_counts: dict[str, PositiveInt] = Field(default_factory=dict)
    total_items: int
    rig_shapes: list[RigShape]
    dangers: str


class OwnTaskTextInput(OwnTaskText):
    """An `OwnTaskText` that a caller sends: an unknown field is refused."""

    model_config = INPUT_MODEL_CONFIG


class OwnTaskView(BaseModel):
    """One version of an own task. A version does not change after its approval: the next text is the next version.

    `text` is the text in force, which a plan runs. `filed_text` is the text as the organization filed it, where the
    staff changed it, and None where they changed nothing. `reason` is the reason of the newest step, for a step that
    has one. `change` names the newest step, and `own_tasks.accept` takes it. `filed_by` is the name of the person who
    filed the version, and None where the platform holds no name.
    """

    id: TaskRef
    org: OrgSlug
    version: int
    state: Slugged[OwnTaskState]
    text: OwnTaskText
    filed_text: OwnTaskText | None = None
    reason: str | None = None
    change: int
    filed_by: str | None = None
    filed_at: AwareDatetime
    changed_at: AwareDatetime


class OwnTaskListResponse(BaseModel):
    """`own_tasks.list` — every version that the organization filed, newest first."""

    tasks: list[OwnTaskView]


class OwnTaskFileRequest(BaseModel):
    """`own_tasks.file` — a new task, or the next version of the task that `replaces` names."""

    model_config = INPUT_MODEL_CONFIG

    org: OrgSlug = Field(min_length=1)
    text: OwnTaskTextInput
    replaces: TaskRef | None = None


class OwnTaskListQuery(BaseModel):
    """`own_tasks.list`."""

    model_config = INPUT_MODEL_CONFIG

    org: OrgSlug = Field(min_length=1)


class OwnTaskGetQuery(BaseModel):
    """`own_tasks.get`."""

    model_config = INPUT_MODEL_CONFIG

    id: TaskRef


class OwnTaskAcceptRequest(BaseModel):
    """`own_tasks.accept`. `change` is the `change` of the view that the person read."""

    model_config = INPUT_MODEL_CONFIG

    id: TaskRef
    change: PositiveInt


class OwnTaskWithdrawRequest(BaseModel):
    """`own_tasks.withdraw`."""

    model_config = INPUT_MODEL_CONFIG

    id: TaskRef
    reason: str = Field(min_length=1)
