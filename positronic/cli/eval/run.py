import importlib.metadata
import logging
import os
import uuid
from collections.abc import Callable, Generator, Iterable, Iterator, Sequence
from contextlib import contextmanager
from dataclasses import replace
from functools import partial
from pathlib import Path
from typing import Any

import configuronic as cfn
from platform_client.eval_plan import Sample
from platform_client.responses import SubmissionCreateResponse
from positronic_evals.evals import EvalDefinition, EvalRef, public_eval
from positronic_evals.labels import label
from positronic_evals.scoring import Scores, Scoring, score

import pimm
import positronic.cfg.policy as policy_cfg
from positronic import telemetry, telemetry_keys, utils, wire
from positronic.cfg.eval import unset
from positronic.cli.account.gateway import CommandFailed, Fault, refusing_bad_input
from positronic.cli.eval.plan import file_plan, given, plan_source, read_plan
from positronic.cli.eval.submit import submit
from positronic.dataset.dataset import DatasetFactory, DatasetWriter
from positronic.dataset.episode import META_PATH
from positronic.dataset.local_dataset import LocalDataset, LocalDatasetWriter, sync_recording_dir
from positronic.eval import Embodiment, Eval, InferenceCharge, Task, rig_config_meta
from positronic.policy import Policy, RemotePolicy
from positronic.policy.harness import Harness, Rollout
from positronic.simulator.env_server.telemetry import ATTR_RUN_ID, ENV_RUN_ID, ENV_TELEMETRY_DIR
from positronic.utils.git import get_package_git_state

logger = logging.getLogger(__name__)


def _is_on_the_path_to(failed: str | None, directory: Path) -> bool:
    """Whether a failure names `directory`, a directory above it, or a file in it."""
    return failed is not None and (Path(failed).is_relative_to(directory) or directory.is_relative_to(failed))


def prepare_output_dir(output_dir: str | Path | None, packages: Sequence[str] = ()) -> Path | None:
    """Resolve where a run records: sync the directory, snapshot the sources into it, and point the telemetry
    sidecars at it. The snapshot records the revision of each of ``packages`` beside positronic's.

    Returns the local path each episode records into, or ``None`` when the run records nothing.

    TODO(Positronic-Robotics/configuronic#40): take ``Path | None``. configuronic builds a CLI value with
    ``ast.literal_eval`` and keeps a ``str`` when that read fails, so ``--output_dir=s3://…`` arrives here as a
    ``str`` whatever this says. A narrower annotation disagrees with the value that arrives.
    """
    if output_dir is None:
        os.environ.pop(ENV_TELEMETRY_DIR, None)
        return None
    local_dir = sync_recording_dir(str(output_dir))
    try:
        local_dir.mkdir(parents=True, exist_ok=True)
        utils.save_run_metadata(local_dir, patterns=['*.py', '*.toml'], packages=packages)
    except OSError as exc:
        if not _is_on_the_path_to(exc.filename, local_dir):
            raise
        raise CommandFailed(f'--output_dir={output_dir}: {exc.filename}: {exc.strerror}', Fault.USAGE) from exc
    # The sync mirrors the whole local directory, so a sidecar written inside it uploads with the episodes.
    # Pointed anywhere else the spans stay on the box that ran, and somebody copies them off by hand.
    os.environ[ENV_TELEMETRY_DIR] = str(local_dir / telemetry.TELEMETRY_SUBDIR)
    return local_dir


@contextmanager
def scoped_env_var(name: str) -> Iterator[None]:
    """Restore ``name`` on exit, so a telemetry variable a run sets does not outlive that run.

    FOOTGUN: a telemetry directory left set binds a harness the next run never asked to record, into the
    previous run's directory. Binding adds an exporter thread, and a World forking a background control system
    deadlocks on one, so the residue hangs the process rather than mislabelling a file.
    """
    previous = os.environ.get(name)
    try:
        yield
    finally:
        if previous is None:
            os.environ.pop(name, None)
        else:
            os.environ[name] = previous


class TaskDriver(pimm.ControlSystem):
    """Walks a plan of tasks, asking for each as an episode through ``perform_task``, and returns —
    stopping the world — once the last has ended.

    It makes the plan on its first turn and submits one task at a time. The harness owns each episode's
    policy run and cleanup; every episode records through ``writer`` and runs under ``max_real_time_factor``. Each
    task runs once, and a failed episode ends the run.
    """

    def __init__(
        self,
        tasks: Callable[[], Iterable[Task]],
        policy: Policy,
        writer: DatasetWriter | None,
        *,
        max_real_time_factor: float | None = None,
    ):
        self._tasks = tasks
        self._policy = policy
        self._writer = writer
        self._max_real_time_factor = max_real_time_factor
        self.instruction = pimm.ControlSystemEmitter[str](self)
        self.perform_task = pimm.calls.ControlSystemCaller[Rollout, dict[str, Any]](self)

    def run(self, should_stop: pimm.SignalReceiver, clock: pimm.Clock) -> Iterator[pimm.Command]:
        for task in self._tasks():
            rollout = Rollout(task, self._policy, self._writer, self._max_real_time_factor)
            self.instruction.emit(task.instruction)
            answer = self.perform_task(rollout)
            while not answer.done():
                if should_stop.value:
                    return
                yield pimm.Yield()  # A sleep here would step the virtual clock on the driver's account.
            answer.result()  # a failed episode raises here, and that ends the run


def run_world(
    embodiment: Embodiment,
    driver,
    *,
    instruction: pimm.ControlSystemEmitter[str] | None = None,
    privileged: dict[str, pimm.ControlSystemEmitter] | None = None,
    done: pimm.ControlSystemEmitter | None = None,
    static_meta: dict[str, Any] | None = None,
) -> None:
    """Wire one embodiment under a fresh Harness + World, and run it until a control system returns.

    An attended run and an unattended one differ only by their driver: any control system with a ``perform_task``
    caller and an instruction source. The driver supplies the instruction by default. A run can instead wire an
    instruction source from its environment. Each rollout supplies its writer, or ``None`` to write nothing.
    ``done`` ends an episode from outside the policy: the env's terminal in a sim eval, the operator in an attended run.
    ``static_meta`` goes into the statics of each episode.
    """
    harness = Harness(embodiment, static_meta=static_meta)
    with (
        telemetry.one_run_id(),
        pimm.World(virtual_time=embodiment.simulated, process_scope=telemetry.bind_from_env) as world,
    ):
        wire.wire_embodiment(world, harness, embodiment, privileged=privileged, done=done)
        world.connect(driver.instruction if instruction is None else instruction, harness.instruction)
        world.connect(driver.perform_task, harness.perform_task)

        producers = [cs for cs in embodiment.control_systems if cs is not None]
        if embodiment.simulated:
            # Read the frame published by preparation before the next producer step.
            world.run([driver, harness, *producers])
        else:
            world.run([driver, harness], [*producers])


def _validate_timing(embodiments: Iterable[Embodiment], output_dir: str | Path | None) -> None:
    """Reject a ``--timing`` sweep the report cannot describe: one without an output dir to write the
    sidecars under, or one carrying a real embodiment. Everything under the bound tracer enters the report,
    so a real eval's episodes, wall time and machine samples would silently corrupt it."""
    if output_dir is None:
        raise CommandFailed('--timing needs --output_dir: the telemetry sidecars are written under it', Fault.USAGE)
    real = sum(not embodiment.simulated for embodiment in embodiments)
    if real:
        raise CommandFailed(
            f'eval timing needs an all-simulated sweep, got {real} real '
            'embodiment(s): a real eval would run inside the same bound tracer and pass span, so its '
            'episodes, wall time and machine samples would silently corrupt the report. Run real '
            'embodiments in a separate untimed invocation.',
            Fault.USAGE,
        )


@contextmanager
def _pass_span(**attrs) -> Generator[None, None, None]:
    """The span bracketing a whole eval sweep; the harness's episode spans parent to it, so it is anchored
    rather than entered as the OTel-current span — it must not become the parent of the rollout's phase spans. A
    sweep that exits with an exception still exports its pass — the partial window is real recorded data —
    stamped ``pass.failed`` so a reduce can see (and report) that it did not run to completion."""
    span = telemetry.start_span(telemetry_keys.SPAN_EVAL_PASS, **attrs)
    telemetry.push_anchor(span)
    try:
        yield
    except BaseException:
        telemetry.set_attrs(span, **{telemetry_keys.ATTR_PASS_FAILED: True})
        raise
    finally:
        span.end()
        telemetry.pop_anchor(span)


@contextmanager
def timed_pass(output_dir: str | Path | None, timing: bool, policy):
    """Bracket a sweep in the harness-process telemetry: the bound tracer, the machine-load sampler and one
    ``eval.pass`` span, under the run id a launched env server reads. Inert without ``timing``."""
    if not timing or output_dir is None:
        yield
        return
    timed_dir = Path(output_dir)
    run_id = uuid.uuid4().hex
    with scoped_env_var(ENV_RUN_ID):
        # Set before any world comes up, so a launched env server's environment carries it.
        os.environ[ENV_RUN_ID] = run_id
        # Built outside the pass: the constructor initialises NVML, enumerates its handles and primes the CPU
        # counters, and that setup is not eval wall — charging it to W_pass depresses the real-time factor.
        sampler = telemetry.StatsSampler(telemetry.stats_path(timed_dir, telemetry_keys.HARNESS_PROCESS))
        # Order is the contract twice over: the pass span closes before the tracer it is bound to shuts its
        # provider down, and the sampler's SAMPLING runs strictly INSIDE the pass span, so every sample it
        # stamps falls in the window the reduce counts. Sampling around the span instead drops its first and
        # last samples — and a run shorter than the sampling interval loses its only one, reporting a GPU box
        # as CPU-only.
        with (
            telemetry.bind(timed_dir, telemetry_keys.HARNESS_PROCESS, run_id),
            _pass_span(**{ATTR_RUN_ID: run_id, 'policy': type(policy).__name__}),
            sampler,
        ):
            yield


def _episode_paths(dataset_dir: Path) -> set[Path]:
    return {Path(episode.meta[META_PATH]) for episode in LocalDataset(dataset_dir)}


def main(
    policy,
    *,
    evals: list[Eval],
    output_dir: str | Path | None = None,
    timing: bool = False,
    dataset_factory: DatasetFactory = LocalDatasetWriter,
    packages: Sequence[str] = (),
    max_real_time_factor: float | None = None,
    static_meta: dict[str, Any] | None = None,
) -> list[Path]:
    """Run an unattended sweep: a driver walks each eval's tasks, rebuilding the World per eval.

    A sweep reuses the policy definition; each harness owns its episode's runtime and generator. Returns the
    directories of the episodes that the sweep recorded, in recording order.

    ``timing`` records wall-clock telemetry sidecars under ``output_dir`` (spans + a machine-load stats
    stream). It needs an ``output_dir`` and an all-simulated sweep: everything under the bound tracer enters
    the report, so a real embodiment in a timed sweep is rejected rather than allowed to pollute it.

    ``packages`` names the distributions whose revision the run metadata records beside positronic's.
    ``max_real_time_factor`` caps the rate of the clock in every rollout of the sweep. ``static_meta`` goes into the
    statics of each episode.
    """
    # Validate timing up front, before the policy warmup, so a rejected sweep fails before it spends anything.
    if timing:
        _validate_timing([ev.embodiment for ev in evals], output_dir)

    if isinstance(policy, RemotePolicy):
        logger.info('Waiting for the policy server')
        # The server loads and warms its model before it answers, which keeps the load outside the timed sweep.
        # TODO: The preparation of each session falls inside the `eval.pass` span, and a one-time warm-up in the
        # first one depresses the real-time factor. Time the session preparation as its own span, outside the factor.
        policy.wait_for_server()
    with scoped_env_var(ENV_TELEMETRY_DIR):
        output_path = prepare_output_dir(output_dir, packages)
        earlier = set() if output_path is None else _episode_paths(output_path)
        with timed_pass(output_path, timing, policy):
            for ev in evals:
                writer = dataset_factory(output_path) if output_path is not None else None
                driver = TaskDriver(ev.tasks, policy, writer, max_real_time_factor=max_real_time_factor)
                run_world(
                    ev.embodiment,
                    driver,
                    instruction=ev.instruction,
                    privileged=ev.privileged if output_path is not None else None,
                    done=ev.done,
                    static_meta=static_meta,
                )
    if output_path is None:
        return []
    return sorted(_episode_paths(output_path) - earlier)


def _refuse(inapplicable: dict[str, object], where: str) -> None:
    """Stop on an argument the chosen place of `run` cannot honour.

    Dropping one silently hands back a run the caller believes they shaped. `--alias=''` is asked
    for, and this run has no such flag to refuse it as a value.
    """
    asked = sorted(flag for flag, value in inapplicable.items() if given(value))
    if asked:
        raise CommandFailed(f'a {where} run has no {", ".join(asked)}', Fault.USAGE)


# The policy flag chooses where the eval runs.
_NO_POLICY_NAMED = (
    '--policy is required to run here; --policy-image runs it on the platform, and --from-file on the rig'
)


def _warn_on_revision_mismatch(revision: str) -> None:
    """Warn when the installed positronic is not `revision`, the commit the platform runs the eval at."""
    installed = get_package_git_state('positronic')
    if installed is None:
        logger.warning(
            'The installed positronic has no git revision. The platform runs this eval at positronic %s, '
            'so the two runs can differ.',
            revision,
        )
    elif installed['commit'] != revision or installed['dirty']:
        logger.warning(
            'The installed positronic is at %s%s. The platform runs this eval at positronic %s, '
            'so the two runs can differ.',
            installed['commit'],
            ' with local changes' if installed['dirty'] else '',
            revision,
        )


# Its default is `run`'s, so a config path resolves here as `--eval=` resolves it.
@cfn.config(eval=unset)
def _eval_at(eval: Eval) -> Eval:
    return eval


def _public_eval_definition(name: str) -> EvalDefinition:
    """The definition of the public eval `name`, with a warning when the installed positronic is not its commit."""
    try:
        definition = public_eval(EvalRef(name))
    except (ValueError, LookupError) as e:
        raise CommandFailed(f'--eval={name!r}: {e}. --policy-image runs an eval on the platform', Fault.USAGE) from None
    _warn_on_revision_mismatch(definition.positronic_revision)
    return definition


def _public_eval_config(definition: EvalDefinition) -> cfn.Config:
    """The config of a public eval, on the installed positronic."""
    overrides = {f'eval.{arg}': value for arg, value in definition.args.items()}
    return _eval_at.override(eval=definition.config).override_data(**overrides)


SCORE_LINE_PREFIX = 'score '


def score_line(scores: Scores) -> str:
    """The line that a local run prints for its `scores`."""
    return f'{SCORE_LINE_PREFIX}{scores.primary:.3f} over {scores.episodes} episodes, {scores.unscored} unscored'


def _print_score(scoring: Scoring, episodes: list[Path]) -> None:
    """Print the score that the platform gives the recorded `episodes`, under the eval's `scoring`."""
    labelled = [label(episode, scoring.labelers) for episode in episodes]
    scores = score(scoring, [None if given is None else given[1] for given in labelled])
    print(score_line(scores))


def _charged(tasks: Callable[[], Iterable[Task]], charge: InferenceCharge) -> Iterator[Task]:
    """Every task the source makes, stamped with the run's inference charge."""
    return (replace(task, inference_charge=charge) for task in tasks())


def _sample(count: int | None, percent: int | None, seed: int | None) -> Sample | None:
    """The sample the three flags state, or None where none of them is given."""
    if count is None and percent is None and seed is None:
        return None
    with refusing_bad_input():
        if seed is None:
            return Sample(count=count, percent=percent)
        return Sample(count=count, percent=percent, seed=seed)


def _defining_distributions(config: cfn.Config) -> list[str]:
    """The distributions that hold the module which defines `config`."""
    # TODO(Positronic-Robotics/configuronic): read the module through a public accessor, not the private field.
    module = config._creator_module
    if module is None:
        return []
    return importlib.metadata.packages_distributions().get(module.__name__.partition('.')[0], [])


@cfn.config(eval=unset, policy=policy_cfg.unset)
def run(
    eval: cfn.Config | str | None,
    policy,
    output_dir=None,
    inference_charge: str = InferenceCharge.WALL.value,
    max_real_time_factor: float | None = None,
    timing=False,
    dataset_factory: DatasetFactory = LocalDatasetWriter,
    policy_image: str | None = None,
    alias: str | None = None,
    from_file: str | None = None,
    transaction_key: str | None = None,
    platform_url: str | None = None,
    org: str | None = None,
    registry_username: str | None = None,
    registry_password_file: str | None = None,
    sample_count: int | None = None,
    sample_percent: int | None = None,
    sample_seed: int | None = None,
    policy_query: str | None = None,
    min_vram_gb: int | None = None,
) -> SubmissionCreateResponse | None:
    """Run a selected eval (an embodiment and the tasks to run on it), in one of three places.

    Here by default: ``--eval`` is an eval config, or the name of a public eval, and ``--policy`` the
    policy that drives it. A public eval runs the config, the arguments and the trials the platform runs
    under that name, on the installed positronic, and warns when that is not the commit the platform runs.
    With ``--output_dir`` it then prints the score that the platform gives the episodes it recorded. Each episode
    that a local run records holds the eval config under ``rig.config``, with the defaults of each target and each
    secret redacted.
    ``--policy-image`` instead sends the run to the platform, which pulls that image and runs the
    eval of that NAME on the embodiment the eval names — a name the platform offers, not a config,
    since the platform owns the evals it offers. With no ``--eval``, it runs the eval that the
    platform's leaderboards rank. ``--from-file`` files an eval plan from a YAML or JSON file. A plan
    that names an ``eval`` runs on the platform's simulator. Any other plan runs on the lab rig, and
    two or more endpoints in it make one blind sample. ``--org`` names the
    organisation a private run is for: beside ``--from-file`` it states the plan's request type, and
    with ``--policy-image`` it makes a private run instead of a `nebius_competition` one. A filed run —
    the platform's and the rig's — answers a submission id, which ``positronic eval status`` reads; a
    run here answers the dataset it wrote. ``--registry-username`` and ``--registry-password-file``
    open a registry that serves ``--policy-image`` to no anonymous caller. ``--sample-count`` or
    ``--sample-percent`` runs a random subset of the eval's trials on the platform, and
    ``--sample-seed`` picks the draw: the same seed draws the same trials. ``--policy-query`` holds the
    params the platform puts on each session URL of ``--policy-image``, for example ``horizon_sec=0.5``.
    ``--min-vram-gb`` is the least GPU memory ``--policy-image`` needs, in GB of 10^9 bytes. With no
    value the image gets a 24 GB slice. A private run (``--org``) gets the smallest slice that holds the
    value. Without ``--org``, a value above 25 is refused.

    ``timing`` records wall-clock telemetry sidecars under ``output_dir`` (spans + machine-load stats) for a
    simulated eval; reduce them with ``positronic eval timing-report``. ``inference_charge`` is what each model call
    costs a simulated trial on its clock: ``wall`` (the call's wall time), ``server`` (the compute time its server
    reports) or ``none`` (the world holds still). ``max_real_time_factor`` caps the simulated seconds that a trial
    advances per wall second, in every rollout of the run; with no value a sim runs as fast as the machine allows.

    A run sent to the platform returns the platform's answer, so a caller holding this function has
    the id without parsing what was printed. A local run's result is the dataset it wrote.
    """
    if policy is not None and policy_image is not None:
        raise CommandFailed(
            '--policy runs the eval here and --policy-image runs it on the platform; pass one', Fault.USAGE
        )
    with refusing_bad_input():
        charge = InferenceCharge(inference_charge)
    # A switch stated at what every place already does asks for nothing, so it normalises to unstated.
    # Only a switch does: `--alias=False` stays a value, and is refused like `--alias=''`.
    local_only = {
        '--output-dir': output_dir,
        '--inference-charge': None if charge is InferenceCharge.WALL else inference_charge,
        '--max-real-time-factor': max_real_time_factor,
        '--timing': timing or None,
        '--dataset-factory': None if dataset_factory is LocalDatasetWriter else dataset_factory,
    }
    platform_only = {
        '--registry-username': registry_username,
        '--registry-password-file': registry_password_file,
        '--sample-count': sample_count,
        '--sample-percent': sample_percent,
        '--sample-seed': sample_seed,
        '--policy-query': policy_query,
        '--min-vram-gb': min_vram_gb,
    }
    if isinstance(eval, cfn.Config):
        packages = _defining_distributions(eval)
        selected: Eval | str | None = eval.instantiate()
    else:
        packages, selected = [], eval
    source = plan_source(selected, from_file)

    if isinstance(selected, Eval) or policy is not None:
        _refuse(
            {
                '--alias': alias,
                '--transaction-key': transaction_key,
                '--platform-url': platform_url,
                '--from-file': from_file,
                '--org': org,
                **platform_only,
            },
            'local',
        )
        if policy is None:
            raise CommandFailed(_NO_POLICY_NAMED, Fault.USAGE)
        definition = None
        if isinstance(selected, str):
            definition = _public_eval_definition(selected)
            config = _public_eval_config(definition)
            chosen: Eval = config.instantiate()
        elif isinstance(selected, Eval) and isinstance(eval, cfn.Config):
            config, chosen = eval, selected
        else:
            raise CommandFailed(
                f'--eval={selected!r} names nothing to run: pass an eval config, or the name of a public eval',
                Fault.USAGE,
            )
        chosen = replace(chosen, tasks=partial(_charged, chosen.tasks, charge))
        recorded = main(
            policy=policy,
            evals=[chosen],
            output_dir=output_dir,
            timing=timing,
            dataset_factory=dataset_factory,
            packages=packages,
            max_real_time_factor=max_real_time_factor,
            static_meta=rig_config_meta(config),
        )
        if definition is not None:
            if output_dir is None:
                logger.warning('The run has no score: pass --output_dir to record the episodes that a score reads.')
            else:
                _print_score(definition.scoring, recorded)
        return None

    if policy_image is not None:
        # The platform owns its own trial sweep, its own output and its own telemetry.
        _refuse({**local_only, '--from-file': from_file}, 'platform')
        if selected is None and org is not None:
            raise CommandFailed('a private run names its eval: pass --eval=<name>', Fault.USAGE)
        if selected is not None and not isinstance(selected, str):
            raise CommandFailed(
                'the platform names its own evals: pass --eval=<name>; a refused run lists the ones on offer',
                Fault.USAGE,
            )
        return submit(
            selected,
            policy_image,
            alias=alias,
            transaction_key=transaction_key,
            platform_url=platform_url,
            org=org,
            registry_username=registry_username,
            registry_password_file=registry_password_file,
            sample=_sample(sample_count, sample_percent, sample_seed),
            query=policy_query,
            min_vram_gb=min_vram_gb,
        )

    if source is not None:
        # The rig records under the client's own prefix, so it has no output of its own to name.
        _refuse({**local_only, **platform_only}, 'rig')
        return file_plan(read_plan(source, transaction_key, alias, org), platform_url)

    raise CommandFailed(_NO_POLICY_NAMED, Fault.USAGE)
