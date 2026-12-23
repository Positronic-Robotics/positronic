"""The share links of a run: a link opens one report, replay or episode for a person with no account, until its end."""

from __future__ import annotations

from platform_client.enums import ShareKind, ShareState
from platform_client.eval_plan import dump_secret
from platform_client.ids import ReportVersionId, ShareId, SubmissionId, UserId
from positronic_evals.evals import EvalRef
from positronic_evals.slug import Slugged
from pydantic import AwareDatetime, BaseModel, ConfigDict, SecretStr, SerializationInfo, field_serializer


class ShareView(BaseModel):  # NOLINT(dup_struct): a stored link, where SubmissionReplayQuery asks for a replay
    """One share link. Only a `live` link has a `url`.

    The `url` opens the page for each person who holds it. No repr or validation error shows it, and a JSON dump
    shows it only under `REVEAL_SECRETS`.
    """

    model_config = ConfigDict(hide_input_in_errors=True)

    id: ShareId
    submission_id: SubmissionId
    kind: Slugged[ShareKind]
    report_version: ReportVersionId | None = None
    eval: EvalRef | None = None
    episode: int | None = None
    state: Slugged[ShareState]
    url: SecretStr | None = None
    # True while the replay of a `live` link is built again: `url` then opens a notice.
    is_rebuilding: bool = False
    created_by: UserId
    created_by_name: str | None = None
    created_at: AwareDatetime
    ends_at: AwareDatetime
    revoked_at: AwareDatetime | None = None

    @field_serializer('url', when_used='json-unless-none')
    def _dump_url(self, url: SecretStr, info: SerializationInfo) -> str:
        return dump_secret(url, info)


class ShareListResponse(BaseModel):
    """`shares.list` — one page, newest first. `next` is the `after` of the page after it."""

    model_config = ConfigDict(hide_input_in_errors=True)

    shares: list[ShareView]
    next: ShareId | None
