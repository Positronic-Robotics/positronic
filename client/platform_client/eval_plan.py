"""`EvalPlan`: an eval to run — the tasks, the policies that run them, and the count per policy per task.

Unknown fields are rejected, so a misspelled field is a 422.
"""

from __future__ import annotations

import ipaddress
import re
from abc import abstractmethod
from collections import Counter
from pathlib import Path
from typing import Annotated, ClassVar, Generic, Literal, Self

from platform_client.enums import (
    CameraVantage,
    EndpointKind,
    Placement,
    RequestType,
    RigShape,
    StartPose,
    StationName,
    TeleopOperator,
    Wire,
)
from platform_client.ids import OrgSlug, SubmissionId, TransactionKey
from platform_client.model_config import INPUT_MODEL_CONFIG
from platform_client.policy_images import PolicyImage
from platform_client.tasks import TaskRef
from positronic_evals.evals import EvalRef
from positronic_evals.slug import Slugged, members_by_slug, slug_of
from pydantic import (
    AfterValidator,
    BaseModel,
    Field,
    SecretStr,
    SerializationInfo,
    SerializerFunctionWrapHandler,
    StrictBool,
    StringConstraints,
    field_serializer,
    model_serializer,
    model_validator,
)
from typing_extensions import TypeVar


def _require_unique_names(names: list[str], whose: str) -> None:
    repeated = sorted(name for name, seen in Counter(names).items() if seen > 1)
    if repeated:
        raise ValueError(f'{whose} names {", ".join(repeated)} more than once; each entry names one')


class Clutter(BaseModel):
    """How much of the rest of the object kit a run draws onto the table.

    The draw picks a count between the two bounds once per plan, and every run of the plan lays out
    the same table: at most `large_cap` large objects and `medium_cap` medium ones, and the rest small.
    """

    model_config = INPUT_MODEL_CONFIG

    count_min: int = Field(default=4, ge=0)
    count_max: int = Field(default=8, ge=0)
    large_cap: int = Field(default=1, ge=0)
    medium_cap: int = Field(default=2, ge=0)

    @model_validator(mode='after')
    def _bounds_in_order(self) -> Self:
        if self.count_max < self.count_min:
            raise ValueError(f'clutter draws between {self.count_min} and {self.count_max}, which is no range')
        return self


class Cascade(BaseModel):
    """The properties any level of a plan may state: the plan, one of its tasks, one endpoint.

    An unset field takes the value of the nearest level above that states it. Below the plan, the
    task's catalogue entry supplies the default. A stated value applies to this level and every
    level under it. `random` draws a side at this level even when a level above states one.
    """

    model_config = INPUT_MODEL_CONFIG

    # A dump leaves out each of these while it holds None, so a plan that states none of them reads the same to a
    # platform that does not declare them.
    _OMITTED_WHEN_NONE: ClassVar[tuple[str, ...]] = ('scene_seed', 'clutter_objects')

    # Episodes each endpoint of each task under this level takes.
    episodes_per_endpoint: int | None = Field(default=None, ge=1)
    cap_per_episode_sec: int | None = Field(default=None, ge=1)
    policy_preset: str | None = Field(default=None, min_length=1)
    tote_placement: Slugged[Placement] | None = None
    camera_vantage: Slugged[CameraVantage] | None = None
    # Per external camera the task defines, keyed by the mount name the task gives it.
    external_cameras: dict[str, Slugged[Placement]] = Field(default_factory=dict)
    clutter: Clutter | None = None
    # Kit objects, by their kit names, that go on the table of each run beside the task's own. The draw adds the
    # `clutter` count on top of them.
    clutter_objects: list[Annotated[str, Field(min_length=1)]] | None = Field(default=None, min_length=1)
    # Later plans of the organization with this seed replay the sides recorded for a task, and the table recorded for
    # a task and the `clutter` block the plan states, or none; another block draws its own table (`README.md`).
    scene_seed: str | None = Field(default=None, min_length=1)
    start_pose: Slugged[StartPose] | None = None

    @model_validator(mode='after')
    def _each_clutter_object_is_named_once(self) -> Self:
        _require_unique_names(self.clutter_objects or [], 'clutter_objects')
        return self

    @model_serializer(mode='wrap')
    def _without_unstated_optional_fields(self, handler: SerializerFunctionWrapHandler):
        serialized: dict[str, object] = handler(self)
        for name in self._OMITTED_WHEN_NONE:
            if serialized.get(name) is None:
                serialized.pop(name, None)
        return serialized


# Each address field holds what the table in the client README states, and no other value.
_HOSTNAME = re.compile(r'[A-Za-z0-9_-]+(\.[A-Za-z0-9_-]+)*\.?')
_VISIBLE_ASCII = re.compile(r'[!-~]*')


def _a_bare_host(host: str) -> str:
    if ':' in host:
        try:
            literal = ipaddress.IPv6Address(host)
        except ValueError:
            literal = None
        if literal is not None:
            if literal.scope_id is not None:
                raise ValueError(f'host {host!r} carries an IPv6 zone index: write the address without one')
            return host
    elif _HOSTNAME.fullmatch(host):
        return host
    raise ValueError(
        f'host {host!r} is no hostname and no IP address: write the host alone, with no scheme, port, path, '
        'userinfo or brackets; name the wire in `wire` and the port in `port`'
    )


def _no_fragment_and_visible_ascii(field: str, value: str) -> str:
    if '#' in value:
        raise ValueError(f'{field} {value!r} carries `#`, which starts a URL fragment: write it as `%23`')
    if not _VISIBLE_ASCII.fullmatch(value):
        raise ValueError(f'{field} {value!r} holds a space or a character outside visible ASCII: percent-encode it')
    return value


# `SESSION_PATH` in `positronic_wire.wire`, which this package does not import.
SESSION_ROUTE = '/api/v1/session'


def _a_session_path(path: str) -> str:
    if path != SESSION_ROUTE:
        raise ValueError(
            f'path {path!r} is not the session route {SESSION_ROUTE!r}: a server serves one checkpoint, '
            'and the route names none; write the params in `query`'
        )
    return path


def _a_bare_query(query: str) -> str:
    if query.startswith('?'):
        raise ValueError(f'query {query!r} starts with `?`: write the params alone')
    return _no_fragment_and_visible_ascii('query', query)


def _an_absolute_path(uds: Path) -> Path:
    if '\0' in str(uds):
        raise ValueError(f'uds {str(uds)!r} holds a NUL byte, which no socket path holds')
    # A relative path is resolved against the directory each process was started from.
    if not uds.is_absolute():
        raise ValueError(f'uds {str(uds)!r} is a relative socket path; name an absolute one')
    return uds


Host = Annotated[str, AfterValidator(_a_bare_host)]
Port = Annotated[int, Field(ge=1, le=65535)]
SessionPath = Annotated[str, AfterValidator(_a_session_path)]
# The session params as written: the server reads each value as a JSON literal.
SessionQuery = Annotated[str, AfterValidator(_a_bare_query)]
SocketPath = Annotated[Path, AfterValidator(_an_absolute_path)]


class HostPortAddress(BaseModel):
    """A session on a server reached over the network."""

    model_config = INPUT_MODEL_CONFIG

    host: Host
    port: Port
    path: SessionPath
    query: SessionQuery = ''


class UnixSocketAddress(BaseModel):
    """A session on a server on the same machine, opened on the socket it bound."""

    model_config = INPUT_MODEL_CONFIG

    uds: SocketPath
    path: SessionPath
    query: SessionQuery = ''


class RoboarenaAddress(BaseModel):
    """A session on a roboarena server, at the root of the port the partner published."""

    model_config = INPUT_MODEL_CONFIG

    host: Host
    port: Port


EndpointAddress = HostPortAddress | UnixSocketAddress | RoboarenaAddress

# The fields each wire dials: `ClientWire.ADDRESS` of the wire the registry names.
ADDRESS_OF_WIRE: dict[Wire, type[EndpointAddress]] = {
    Wire.websocket: HostPortAddress,
    Wire.websocket_tls: HostPortAddress,
    Wire.websocket_unix: UnixSocketAddress,
    Wire.grpc: HostPortAddress,
    Wire.grpc_tls: HostPortAddress,
    Wire.roboarena: RoboarenaAddress,
    Wire.modal_websocket_tls: HostPortAddress,
}


# The serialisation context key under which the secrets of a request dump as plaintext: each registry password and
# each endpoint token.
REVEAL_SECRETS = 'reveal_secrets'


def dump_secret(secret: SecretStr, info: SerializationInfo) -> str:
    """`secret` as a JSON dump writes it: plaintext under `REVEAL_SECRETS`, masked in every other dump."""
    return secret.get_secret_value() if (info.context or {}).get(REVEAL_SECRETS) else str(secret)


class RegistryCredential(BaseModel):
    """The username and password that open the registry one image endpoint names.

    A request carries this model. It holds the password as a value, and no field of it names a path.
    """

    model_config = INPUT_MODEL_CONFIG

    username: str = Field(min_length=1)
    password: SecretStr = Field(min_length=1)

    def plaintext_password(self) -> str:
        return self.password.get_secret_value()

    @model_serializer(mode='plain', when_used='json')
    def _dump(self, info: SerializationInfo) -> dict[str, str]:
        return {'username': self.username, 'password': dump_secret(self.password, info)}


class RegistryCredentialFile(BaseModel):
    """A registry credential as a plan file states it: the username, and the file the password is in.

    A request carries no such model. `plan_with_secrets_read` turns a plan of it into the plan a
    request carries.
    """

    model_config = INPUT_MODEL_CONFIG

    username: str = Field(min_length=1)
    password_file: Path

    @property
    def password(self) -> SecretStr:
        """The password the file holds, read on each access."""
        return SecretStr(password_from_file(self.password_file))


def _secret_from_file(secret_file: Path, holds: Literal['password', 'token']) -> str:
    """The text of the file a caller names, with its last line ending off.

    A path that is mistyped, names a directory, or cannot be read raises `ValueError`.
    """
    # No message names the path: a caller who pastes the secret in its place would see it printed.
    try:
        path = secret_file.expanduser()
    except RuntimeError as exc:  # `~name` for a user this machine does not have
        raise ValueError(f'the {holds} file path names no home directory') from exc
    try:
        if not path.is_file():
            raise ValueError(f'the {holds} file path names no file')
        held = path.read_text()
    except OSError as exc:
        raise ValueError(f'the {holds} file cannot be read: {exc.strerror}') from exc
    return held.removesuffix('\n').removesuffix('\r')


def password_from_file(password_file: Path) -> str:
    """The registry password a caller states as a path, read from the file it names.

    The file's last line ending comes off. A path that is mistyped, names a directory, cannot be
    read, or holds only whitespace raises `ValueError`.
    """
    password = _secret_from_file(password_file, 'password')
    if not password.strip():
        raise ValueError('the password file holds no password')
    return password


def credential_from_file(username: str, password_file: Path) -> RegistryCredential:
    """The credential a caller states as a username and the path of the file its password is in."""
    return RegistryCredential(username=username, password=SecretStr(password_from_file(password_file)))


# An endpoint overrides its count, its episode window and its preset; every other property of `Cascade` is per task.
_ENDPOINT_OVERRIDES = frozenset({'episodes_per_endpoint', 'cap_per_episode_sec', 'policy_preset'})
_PER_TASK_ONLY = frozenset(Cascade.model_fields) - _ENDPOINT_OVERRIDES

# The most new tries of one episode that an endpoint states.
MAX_RETRIES_PER_EPISODE = 10


class _EndpointBase(Cascade):
    """One policy to run, where it comes from, and the wire a session with it runs over.

    * `remote` — the caller provides the server, and `address` carries the fields its `wire` dials.
    * `served` — `spec` names the checkpoint, and the platform starts it and records the address.
      `provider` names what starts it, and the platform derives one from `spec` when the entry
      names none.
    * `image` — `image` names the container the platform runs the policy from, and
      `image_credential` opens the registry that serves it to no anonymous caller.
    * no locator at all — the entry sits on a task and names one of the plan's endpoints.

    Every kind that names a locator names its wire. A remote endpoint at a network address may state a
    bearer token, which the platform presents to that endpoint alone, and the `policy_spec` its server serves.

    `Endpoint` is the form a request carries, and `EndpointFile` the form a plan file states.
    """

    _OMITTED_WHEN_NONE: ClassVar[tuple[str, ...]] = (
        *Cascade._OMITTED_WHEN_NONE,
        'max_concurrent_sessions',
        'retries_per_episode',
        'min_vram_gb',
        'query',
        'policy_spec',
        'teleop',
    )

    name: str = Field(min_length=1)
    kind: Slugged[EndpointKind] = EndpointKind.remote
    wire: Slugged[Wire] | None = None
    address: EndpointAddress | None = None
    provider: str | None = Field(default=None, min_length=1)
    spec: str | None = Field(default=None, min_length=1)
    # A `PolicyImage`, so a reference the registry could never resolve is refused in the caller's own
    # process instead of spending a round trip to learn it.
    image: PolicyImage | None = None
    # The most sessions the platform holds open to the policy at once. None leaves the count to the platform.
    max_concurrent_sessions: int | None = Field(default=None, ge=1)
    # The new tries of an episode after a failure on the policy side. None takes the platform's default.
    retries_per_episode: int | None = Field(default=None, ge=0, le=MAX_RETRIES_PER_EPISODE)
    # The least GPU memory an image needs, in GB of 10**9 bytes. The platform gives the run a GPU slice that
    # holds it. None takes the published slice.
    min_vram_gb: int | None = Field(default=None, ge=1)
    # The params the platform puts on each session URL of the image, as `address.query` does for a remote endpoint.
    query: SessionQuery | None = Field(default=None, min_length=1)
    # The `spec` of the policy that the server at a remote endpoint's address serves, as a served endpoint names it.
    policy_spec: str | None = Field(default=None, min_length=1)
    # Who drives the arm through the teleop server at a remote endpoint's address, in place of a policy.
    teleop: Slugged[TeleopOperator] | None = None

    @model_validator(mode='before')
    @classmethod
    def _accept_bare_label(cls, value: object) -> object:
        if isinstance(value, str):
            return {'name': value}
        if isinstance(value, dict) and 'url' in value:
            fields = '; '.join(
                f'{slug_of(wire)}: {", ".join(address.model_fields)}' for wire, address in ADDRESS_OF_WIRE.items()
            )
            raise ValueError(
                f"endpoint {value.get('name')!r} names a url; an endpoint names its `wire` and that wire's "
                f'`address` fields instead ({fields})'
            )
        return value

    @model_validator(mode='after')
    def _the_kind_carries_its_own_locator(self) -> Self:
        if self.wire is None and self.names_a_locator:
            raise ValueError(f'endpoint {self.name!r} names no wire; name one of {", ".join(members_by_slug(Wire))}')
        if self.wire is not None and not self.names_a_locator:
            raise ValueError(f'endpoint {self.name!r} names a wire and nothing that runs on it')
        if self.wire is not None and self.address is not None:
            dialled = ADDRESS_OF_WIRE[self.wire]
            if not isinstance(self.address, dialled):
                carried = ', '.join(type(self.address).model_fields)
                raise ValueError(
                    f'endpoint {self.name!r} names the {slug_of(self.wire)} wire, which dials '
                    f'{", ".join(dialled.model_fields)}; the address carries {carried}'
                )
        if self.kind is EndpointKind.served:
            if self.address is not None:
                raise ValueError(
                    f'served endpoint {self.name!r} names an address; the platform records the address it serves at'
                )
            if self.image is not None:
                raise ValueError(f'served endpoint {self.name!r} names an image, which only an image endpoint carries')
        elif self.kind is EndpointKind.image:
            if self.address is not None or self.provider is not None or self.spec is not None:
                raise ValueError(
                    f'image endpoint {self.name!r} names an address, a provider or a spec; the platform runs the image'
                )
            if self.wire is not None and self.wire is not Wire.websocket:
                raise ValueError(
                    f'image endpoint {self.name!r} names the {slug_of(self.wire)} wire; an image endpoint takes the '
                    f'{slug_of(Wire.websocket)} wire, which the platform opens every image session on'
                )
        elif self.provider is not None or self.spec is not None or self.image is not None:
            raise ValueError(
                f'remote endpoint {self.name!r} names a provider, a spec or an image, which only a served or an '
                'image endpoint carries'
            )
        return self

    @model_validator(mode='after')
    def _a_credential_opens_the_image_this_entry_names(self) -> Self:
        """Refuse a credential on an entry that names no image. A bare label runs a plan endpoint,
        which carries its own credential."""
        if self.states_an_image_credential and self.image is None:
            raise ValueError(
                f'endpoint {self.name!r} states image_credential and names no image; a credential opens the '
                'image the entry that states it names'
            )
        return self

    def _refuse_off_a_remote_address(self, stated: str, served_reason: str) -> None:
        """Refuse `stated` on an entry that is not a remote endpoint at an address."""
        if self.kind is not EndpointKind.remote:
            raise ValueError(
                f'{slug_of(self.kind)} endpoint {self.name!r} states {stated}, which only a remote endpoint '
                f'carries: {served_reason}'
            )
        if self.address is None:
            raise ValueError(
                f'endpoint {self.name!r} states {stated} and names no address: state it on the plan endpoint this '
                'label names'
            )

    @model_validator(mode='after')
    def _a_session_limit_bounds_an_endpoint_that_names_its_policy(self) -> Self:
        if self.max_concurrent_sessions is not None and not self.names_a_locator:
            raise ValueError(
                f'endpoint {self.name!r} states max_concurrent_sessions and names no address, spec or image: state '
                'it on the plan endpoint this label names'
            )
        return self

    @model_validator(mode='after')
    def _retries_recover_an_endpoint_that_names_its_policy(self) -> Self:
        if self.retries_per_episode is not None and not self.names_a_locator:
            raise ValueError(
                f'endpoint {self.name!r} states retries_per_episode and names no address, spec or image: state '
                'it on the plan endpoint this label names'
            )
        return self

    @model_validator(mode='after')
    def _a_memory_need_sizes_an_image(self) -> Self:
        if self.min_vram_gb is None:
            return self
        if not self.names_a_locator:
            raise ValueError(
                f'endpoint {self.name!r} states min_vram_gb and names no image: state it on the plan endpoint '
                'this label names'
            )
        if self.kind is not EndpointKind.image:
            raise ValueError(
                f'{slug_of(self.kind)} endpoint {self.name!r} states min_vram_gb, which only an image endpoint '
                'carries: the platform sizes the GPU of the image it runs'
            )
        return self

    @model_validator(mode='after')
    def _a_query_opens_the_sessions_of_an_image(self) -> Self:
        if self.query is None:
            return self
        if not self.names_a_locator:
            raise ValueError(
                f'endpoint {self.name!r} states a query and names no image: state it on the plan endpoint '
                'this label names'
            )
        if self.kind is not EndpointKind.image:
            raise ValueError(
                f'{slug_of(self.kind)} endpoint {self.name!r} states a query, which only an image endpoint carries: '
                'a remote endpoint writes its session params in `address.query`'
            )
        return self

    @model_validator(mode='after')
    def _a_policy_spec_names_what_a_remote_address_serves(self) -> Self:
        if self.policy_spec is not None:
            self._refuse_off_a_remote_address(
                'policy_spec', 'a served endpoint names its policy in `spec`, and an image endpoint in `image`'
            )
        return self

    @model_validator(mode='after')
    def _a_teleop_server_is_a_remote_address(self) -> Self:
        if self.teleop is not None:
            self._refuse_off_a_remote_address(
                'teleop', 'a person drives the arm through a teleop server at an address the caller provides'
            )
        return self

    @model_validator(mode='after')
    def _overrides_only_its_own_settings(self) -> Self:
        # A dump carries every field, and a plan read back from its own JSON therefore sets them
        # all, so what is refused is a per-task field carrying a value rather than one a dump names.
        fields = type(self).model_fields
        stated = sorted(
            name
            for name in self.model_fields_set & _PER_TASK_ONLY
            if getattr(self, name) != fields[name].get_default(call_default_factory=True)
        )
        if stated:
            raise ValueError(
                f'endpoint {self.name!r} states {", ".join(stated)}, which are per-task properties: '
                f'an endpoint overrides only {", ".join(sorted(_ENDPOINT_OVERRIDES))}'
            )
        return self

    @model_validator(mode='after')
    def _a_token_opens_a_remote_address(self) -> Self:
        if not self.states_a_token:
            return self
        self._refuse_off_a_remote_address(
            'a bearer token', "the platform serves this policy and gives it the run's own token"
        )
        # The session dial of these wires carries no header of the endpoint, so no bearer token reaches the server.
        if self.wire is Wire.websocket_unix or self.wire is Wire.modal_websocket_tls:
            raise ValueError(
                f'endpoint {self.name!r} states a bearer token on the {slug_of(self.wire)} wire, whose session '
                'carries no endpoint header'
            )
        return self

    @property
    def names_a_locator(self) -> bool:
        """Whether this entry says where its policy comes from: the `address` a remote one dials, the
        `spec` a served one names, or the `image` the platform runs."""
        return self.address is not None or self.spec is not None or self.image is not None

    @property
    @abstractmethod
    def states_an_image_credential(self) -> bool:
        """Whether this entry states the credential that opens its image."""

    @property
    @abstractmethod
    def states_a_token(self) -> bool:
        """Whether this entry states a bearer token for its endpoint."""


MAX_BEARER_TOKEN_LENGTH = 4096


def _a_valid_token(token: str) -> str:
    # No message quotes the token.
    if not token:
        raise ValueError('the bearer token is empty')
    if len(token) > MAX_BEARER_TOKEN_LENGTH:
        raise ValueError(f'the bearer token is longer than {MAX_BEARER_TOKEN_LENGTH} characters')
    if not _VISIBLE_ASCII.fullmatch(token):
        raise ValueError('the bearer token holds a space, a line ending or a character outside visible ASCII')
    return token


def _a_valid_secret_token(token: SecretStr) -> SecretStr:
    _a_valid_token(token.get_secret_value())
    return token


# The token a request carries for the platform to present to one endpoint as `Authorization: Bearer <token>`.
EndpointToken = Annotated[SecretStr, AfterValidator(_a_valid_secret_token)]


class Endpoint(_EndpointBase):
    """An endpoint as a request carries it: a token as its value."""

    _OMITTED_WHEN_NONE: ClassVar[tuple[str, ...]] = (*_EndpointBase._OMITTED_WHEN_NONE, 'auth_token')

    image_credential: RegistryCredential | None = None
    auth_token: EndpointToken | None = None

    @field_serializer('auth_token', when_used='json')
    def _dump_token(self, token: SecretStr | None, info: SerializationInfo) -> str | None:
        return None if token is None else dump_secret(token, info)

    @property
    def states_an_image_credential(self) -> bool:
        return self.image_credential is not None

    @property
    def states_a_token(self) -> bool:
        return self.auth_token is not None


def token_from_file(token_file: Path) -> str:
    """The bearer token a caller states as a path, read from the file it names.

    The file's last line ending comes off. A path that is mistyped, names a directory, or cannot be
    read raises `ValueError`, and so does a token that is empty, longer than `MAX_BEARER_TOKEN_LENGTH`, or
    not all visible ASCII.
    """
    return _a_valid_token(_secret_from_file(token_file, 'token'))


class EndpointFile(_EndpointBase):
    """An endpoint as a plan file states it: a token by the file it is in.

    A request carries no such model. `plan_with_secrets_read` turns a plan of it into the plan a
    request carries.
    """

    _OMITTED_WHEN_NONE: ClassVar[tuple[str, ...]] = (*_EndpointBase._OMITTED_WHEN_NONE, 'auth_token_file')

    image_credential: RegistryCredentialFile | None = None
    auth_token_file: Path | None = None

    @property
    def auth_token(self) -> SecretStr | None:
        """The token the file holds, read on each access."""
        return None if self.auth_token_file is None else SecretStr(token_from_file(self.auth_token_file))

    @property
    def states_an_image_credential(self) -> bool:
        return self.image_credential is not None

    @property
    def states_a_token(self) -> bool:
        return self.auth_token_file is not None


# An `Endpoint` in a request and in a plan with no parameter, an `EndpointFile` in a plan file.
EndpointForm = TypeVar('EndpointForm', Endpoint, EndpointFile, default=Endpoint)


class NebiusCompetition(BaseModel):
    """A public run: one of the named public evals, one image, the daily quota, and a board."""

    model_config = INPUT_MODEL_CONFIG

    type: Literal['nebius_competition'] = 'nebius_competition'

    @property
    def kind(self) -> RequestType:
        return RequestType.nebius_competition


class PrivateEval(BaseModel):
    """A run for one organisation: its approved evals, tasks and endpoint kinds, and no board."""

    model_config = INPUT_MODEL_CONFIG

    type: Literal['private_eval'] = 'private_eval'
    # The caller must be a member of this org.
    org: OrgSlug = Field(min_length=1)

    @property
    def kind(self) -> RequestType:
        return RequestType.private_eval


# Tagged by `type`. A later request type is one more member.
PlanRequestType = Annotated[NebiusCompetition | PrivateEval, Field(discriminator='type')]


class Sample(BaseModel):
    """A random subset of the trials of the eval a plan names.

    `count` is the number of trials the run takes, and `percent` the share of the eval's trials,
    rounded up. A sample states one of the two. The same seed draws the same trials, and the run
    takes them in the eval's own order. A sampled run ranks on no board.
    """

    model_config = INPUT_MODEL_CONFIG

    count: int | None = Field(default=None, ge=1)
    percent: int | None = Field(default=None, ge=1, le=100)
    seed: int = Field(default=0, ge=0)

    @model_validator(mode='after')
    def _states_one_size(self) -> Self:
        if (self.count is None) == (self.percent is None):
            raise ValueError('a sample states its size in `count` or in `percent`: exactly one of the two')
        return self


MAX_PROMPT_CHARS = 500


class TaskNode(Cascade, Generic[EndpointForm]):
    """One task of a plan, by its catalogue id, and what this plan changes for it.

    `endpoints`, when given, replaces the plan's list for this task; an entry with no locator refers
    to a plan endpoint by its name. A bare id takes every value from the plan. A node is identified
    by its place in the plan's list, not by `task_id`: a plan may carry two nodes of one task.
    """

    _OMITTED_WHEN_NONE: ClassVar[tuple[str, ...]] = (*Cascade._OMITTED_WHEN_NONE, 'prompt')

    task_id: TaskRef
    endpoints: list[EndpointForm] | None = Field(default=None, min_length=1)
    # The instruction the policy gets in each episode of this node, in place of the catalogue task's.
    prompt: (
        Annotated[str, StringConstraints(strip_whitespace=True, min_length=1, max_length=MAX_PROMPT_CHARS)] | None
    ) = None

    @model_validator(mode='before')
    @classmethod
    def _accept_bare_id(cls, value: object) -> object:
        return {'task_id': value} if isinstance(value, str) else value

    @model_validator(mode='after')
    def _each_endpoint_is_named_once(self) -> Self:
        _require_unique_names([entry.name for entry in self.endpoints or []], f'task {self.task_id!r}')
        return self


class EvalPlan(Cascade, Generic[EndpointForm]):
    """`submissions.create` — one eval to run: the tasks, the endpoints each task runs, and the
    count per endpoint.

    The plan states the count once. A task may override it for that task, and an endpoint for that
    endpoint; an endpoint may also state its own episode window and preset. It either states its own
    tasks or names an eval the platform offers, and the catalogue expands that name into the same
    tasks. The plan carries no client field: a plan that states its own tasks runs for the organization
    that `request_type` names.
    """

    _OMITTED_WHEN_NONE: ClassVar[tuple[str, ...]] = (
        *Cascade._OMITTED_WHEN_NONE,
        'sample',
        'dagger',
        'dagger_operator',
        'resumes',
        'station',
        'layout_set',
    )

    # The rules, the approvals and the board this plan runs under.
    request_type: PlanRequestType
    # The rig shape a plan that states its tasks runs on.
    rig_shape: RigShape = RigShape.franka
    # The one station of `rig_shape` that runs the plan. None lets each station of that shape run it.
    station: StationName | None = None
    tasks: list[TaskNode[EndpointForm]] = Field(default_factory=list)
    # The eval whose tasks this plan runs. The catalogue expands it, so a plan states `tasks` or
    # names an eval, and both arrive at the same set.
    eval: EvalRef | None = None
    endpoints: list[EndpointForm] = Field(default_factory=list)
    # What a reader calls this run. It names nothing and identifies nothing.
    alias: str | None = None
    # A checksum. When stated, it must equal the sum over the leaves; when absent, the platform fills it in.
    episodes_total: int | None = Field(default=None, ge=1)
    # The upper bound on every leaf's cap: a mistyped cap costs minutes at the rig.
    max_cap_per_episode_sec: int | None = Field(default=None, ge=1)
    # A present key must be non-empty: an empty string is a client bug.
    transaction_key: TransactionKey | None = Field(default=None, min_length=1)
    # The trials of the named eval this run takes. None runs every trial.
    sample: Sample | None = None
    # The layout set of the named eval's scenes, for a RoboDojo eval alone. None runs the eval's own set.
    layout_set: int | None = Field(default=None, ge=0, strict=True)
    # The headset wearer may take over and hand control back to the model in each episode.
    dagger: StrictBool | None = None
    dagger_operator: Slugged[TeleopOperator] | None = None
    # The failed run, of the same eval or tasks, whose remaining trials this run takes. None runs every trial.
    resumes: SubmissionId | None = None

    @model_validator(mode='after')
    def _dagger_fits_the_plan(self) -> Self:
        if self.dagger_operator is not None and not self.dagger:
            raise ValueError('dagger_operator requires dagger: true')
        if self.dagger and (not isinstance(self.request_type, PrivateEval) or self.names_an_eval):
            raise ValueError('DAgger needs a private plan with explicit tasks')
        if self.dagger:
            entries = [*self.endpoints, *(entry for task in self.tasks for entry in task.endpoints or [])]
            if any(entry.teleop is not None for entry in entries):
                raise ValueError(
                    'DAgger needs model endpoints. Remove endpoint teleop. Use dagger_operator for the wearer.'
                )
        return self

    @property
    def names_an_eval(self) -> bool:
        """Whether the catalogue supplies this plan's tasks, rather than the plan itself.

        Nothing here counts the leaves of such a plan: the expansion happens at the platform.
        """
        return self.eval is not None

    @model_validator(mode='after')
    def _names_a_task(self) -> Self:
        if self.tasks and self.names_an_eval:
            raise ValueError(f'a plan states tasks and names the eval {str(self.eval)!r}: it takes its tasks from one')
        if not self.tasks and not self.names_an_eval:
            raise ValueError('a plan names at least one task, or the eval whose tasks it runs')
        return self

    @model_validator(mode='after')
    def _a_named_eval_takes_the_rig_it_pins(self) -> Self:
        # Refuse only a shape other than the default: a dump carries every field, the default included.
        if self.names_an_eval and self.rig_shape is not RigShape.franka:
            raise ValueError(
                f'the plan names the eval {str(self.eval)!r} and the {self.rig_shape} rig shape: an eval runs '
                'on the embodiment it pins, and `rig_shape` names the embodiment of a plan that states its tasks'
            )
        return self

    @model_validator(mode='after')
    def _only_a_plan_that_states_its_tasks_names_a_station(self) -> Self:
        if self.station is not None and self.names_an_eval:
            raise ValueError(
                f'the plan names the eval {str(self.eval)!r} and the station {str(self.station)!r}: only a plan that '
                'states its tasks names a station'
            )
        return self

    @model_validator(mode='after')
    def _a_sample_draws_from_a_named_eval(self) -> Self:
        if self.sample is not None and not self.names_an_eval:
            raise ValueError(
                'the plan states its tasks and a sample: a sample draws from the trials of the eval a plan names'
            )
        return self

    @model_validator(mode='after')
    def _a_layout_set_belongs_to_a_named_eval(self) -> Self:
        if self.layout_set is not None and not self.names_an_eval:
            raise ValueError('the plan states its tasks and a layout set: only a plan that names an eval takes one')
        return self

    @model_validator(mode='after')
    def _a_competition_run_names_an_eval(self) -> Self:
        if isinstance(self.request_type, NebiusCompetition) and not self.names_an_eval:
            raise ValueError('a nebius_competition plan names an eval and states no tasks')
        return self

    @model_validator(mode='after')
    def _a_competition_run_opens_the_published_count_of_sessions(self) -> Self:
        if not isinstance(self.request_type, NebiusCompetition):
            return self
        limited = sorted(entry.name for entry in self.endpoints if entry.max_concurrent_sessions is not None)
        if limited:
            raise ValueError(
                f'a nebius_competition plan states max_concurrent_sessions on {", ".join(limited)}: the run opens '
                'the published count of sessions'
            )
        return self

    @model_validator(mode='after')
    def _only_a_private_run_of_a_named_eval_retries_an_episode(self) -> Self:
        entries = [*self.endpoints, *(entry for task in self.tasks for entry in task.endpoints or [])]
        retried = sorted({entry.name for entry in entries if entry.retries_per_episode is not None})
        if not retried:
            return self
        if isinstance(self.request_type, NebiusCompetition):
            raise ValueError(
                f'a nebius_competition plan states retries_per_episode on {", ".join(retried)}: the run tries '
                'each episode once'
            )
        if not self.names_an_eval:
            raise ValueError(
                f'the plan states retries_per_episode on {", ".join(retried)} and states its tasks: only a plan '
                'that names an eval reads it'
            )
        return self

    @model_validator(mode='after')
    def _only_a_private_run_of_every_trial_resumes_a_run(self) -> Self:
        if self.resumes is None:
            return self
        if isinstance(self.request_type, NebiusCompetition):
            raise ValueError(
                f'a nebius_competition plan resumes the run {self.resumes}: only a private_eval plan resumes one'
            )
        if self.sample is not None:
            raise ValueError(
                f'the plan states a sample and resumes the run {self.resumes}: a resume takes every remaining trial'
            )
        return self

    @model_validator(mode='after')
    def _states_a_count(self) -> Self:
        if self.episodes_per_endpoint is None and not self.names_an_eval:
            raise ValueError('a plan states episodes_per_endpoint; a task or an endpoint overrides it')
        return self

    @model_validator(mode='after')
    def _each_endpoint_is_named_once(self) -> Self:
        _require_unique_names([entry.name for entry in self.endpoints], 'the plan')
        return self

    @model_validator(mode='after')
    def _every_task_runs_on_a_defined_endpoint(self) -> Self:
        bare = sorted(entry.name for entry in self.endpoints if not entry.names_a_locator)
        if bare:
            raise ValueError(
                f'the plan defines {", ".join(bare)} with no address, no spec and no image: an endpoint of the plan '
                'states where its policy comes from, and a bare label on a task names one'
            )
        defined = {entry.name for entry in self.endpoints}
        for task in self.tasks:
            if task.endpoints is None and not self.endpoints:
                raise ValueError(
                    f'task {task.task_id!r} runs on no endpoint: the plan defines none and the task names none'
                )
            unknown = sorted(
                entry.name for entry in task.endpoints or [] if not entry.names_a_locator and entry.name not in defined
            )
            if unknown:
                raise ValueError(
                    f'task {task.task_id!r} names {", ".join(unknown)}, which state no locator and name no endpoint '
                    'the plan defines'
                )
        return self

    @model_validator(mode='after')
    def _a_named_eval_states_what_runs_it(self) -> Self:
        """A named eval states no task, so every check that iterates `tasks` reads nothing.

        Anything the catalogue's tasks take from the plan is checked here, or at the level that
        states it. Today that is the policy: the catalogue supplies the tasks, the plan the endpoint.
        """
        if self.names_an_eval and not self.tasks and not self.endpoints:
            raise ValueError(
                f'the plan names {self.eval} and defines no endpoint: the catalogue supplies its tasks, '
                'and the plan supplies the policy that runs them'
            )
        return self

    @model_validator(mode='after')
    def _every_cap_sits_under_the_ceiling(self) -> Self:
        ceiling = self.max_cap_per_episode_sec
        if ceiling is None:
            return self
        # The plan's own cap is checked here rather than through a task that inherits it: a named
        # eval states no task, and a loop over `tasks` would read nothing and pass.
        if self.cap_per_episode_sec is not None and self.cap_per_episode_sec > ceiling:
            raise ValueError(
                f'the plan takes {self.cap_per_episode_sec} s per episode, over its own ceiling of {ceiling} s'
            )
        for task in self.tasks:
            cap = task.cap_per_episode_sec
            if cap is not None and cap > ceiling:
                raise ValueError(
                    f'task {task.task_id!r} takes {cap} s per episode, over the plan ceiling of {ceiling} s'
                )
        for entry in self.endpoints + [entry for task in self.tasks for entry in task.endpoints or []]:
            cap = entry.cap_per_episode_sec
            if cap is not None and cap > ceiling:
                raise ValueError(
                    f'endpoint {entry.name!r} takes {cap} s per episode, over the plan ceiling of {ceiling} s'
                )
        return self

    @model_validator(mode='after')
    def _the_checksum_matches(self) -> Self:
        if self.names_an_eval:
            return self
        if self.episodes_total is not None and self.episodes_total != self.resolved_episodes_total:
            raise ValueError(
                f'episodes_total states {self.episodes_total}, and the leaves sum to {self.resolved_episodes_total}'
            )
        return self

    def task_endpoints(self, task: TaskNode[EndpointForm]) -> list[EndpointForm]:
        """The endpoints `task` runs on: its own list, else the plan's."""
        return self.endpoints if task.endpoints is None else task.endpoints

    def episodes_on(self, task: TaskNode[EndpointForm], entry: EndpointForm) -> int:
        """The episodes `entry` takes for `task`.

        The count comes from `entry`, then from its definition, then from `task`, then from the plan.
        The definition is the plan endpoint of the same name; only an entry with no locator has one.
        """
        definition = None
        if not entry.names_a_locator:
            definition = next((defined for defined in self.endpoints if defined.name == entry.name), None)
        stated = (level.episodes_per_endpoint for level in (entry, definition, task) if level is not None)
        count = next((count for count in stated if count is not None), self.episodes_per_endpoint)
        assert count is not None  # `_states_a_count` refused a plan with none
        return count

    @property
    def resolved_episodes_total(self) -> int:
        """Every episode this plan asks for: per task, the count of each endpoint it runs on.

        A plan that names an eval states no task here, so this counts nothing until the catalogue
        expands the name.
        """
        return sum(self.episodes_on(task, entry) for task in self.tasks for entry in self.task_endpoints(task))


def plan_with_secrets_read(plan: EvalPlan[EndpointFile]) -> EvalPlan:
    """The plan a request carries: `plan`, with the password of each credential and the token of each
    endpoint read from its file.

    A file that gives no secret raises `ValidationError` at the place of its secret in the plan.
    """
    return EvalPlan[Endpoint].model_validate(plan, from_attributes=True)


# The name the one endpoint of an image run carries. Such a run serves one policy, so nothing picks
# it out by name, and the model asks every endpoint for one.
IMAGE_ENDPOINT_NAME = 'policy'


def plan_of_image(
    image: PolicyImage,
    eval_name: EvalRef,
    *,
    alias: str | None = None,
    transaction_key: TransactionKey | None = None,
    credential: RegistryCredential | None = None,
    org: OrgSlug | None = None,
    sample: Sample | None = None,
    query: SessionQuery | None = None,
    min_vram_gb: int | None = None,
) -> EvalPlan:
    """The plan a policy image runs as: one image endpoint, and the eval naming the tasks.

    The endpoint names the websocket wire: the platform opens every image session over the websocket.
    The catalogue expands the eval name into tasks and the count each takes, so such a plan states
    neither. `credential` opens the registry when `image` is not public. The plan is a
    `nebius_competition` run, or a private run for `org` where one is given. `sample` runs a random
    subset of the eval's trials. `query` holds the params the platform puts on each session URL.
    `min_vram_gb` is the least GPU memory the image needs, which sizes its GPU slice.
    """
    return EvalPlan(
        request_type=NebiusCompetition() if org is None else PrivateEval(org=org),
        eval=eval_name,
        endpoints=[
            Endpoint(
                name=IMAGE_ENDPOINT_NAME,
                kind=EndpointKind.image,
                wire=Wire.websocket,
                image=image,
                image_credential=credential,
                query=query,
                min_vram_gb=min_vram_gb,
            )
        ],
        alias=alias,
        transaction_key=transaction_key,
        sample=sample,
    )
