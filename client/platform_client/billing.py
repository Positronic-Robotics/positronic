from __future__ import annotations

import hashlib
from typing import Annotated, Self

from platform_client.enums import BillingMode, BillingRole, BillingState
from platform_client.ids import INT64_MAX as INT64_MAX
from platform_client.ids import OrgSlug, PackageId, PurchaseId, SubmissionId, UserId
from positronic_evals.evals import EvalRef
from positronic_evals.slug import Slugged
from pydantic import AwareDatetime, BaseModel, ConfigDict, Field, computed_field, model_validator

CREDIT_SCALE = 60_000_000_000
NANOSECONDS_PER_MINUTE = 60_000_000_000
NANOSECONDS_PER_SECOND = 1_000_000_000
CreditUnits = Annotated[int, Field(strict=True, ge=0, le=INT64_MAX)]


class Tariff(BaseModel):
    model_config = ConfigDict(extra='forbid', frozen=True)

    version: str
    episode_units: CreditUnits
    minute_units: CreditUnits
    duration_rounding_sec: int = Field(default=0, strict=True, ge=0, le=INT64_MAX // NANOSECONDS_PER_SECOND)

    @staticmethod
    def content_hash(episode_units: int, minute_units: int, duration_rounding_sec: int = 0) -> str:
        content = f'v1:{CREDIT_SCALE}:{episode_units}:{minute_units}'
        if duration_rounding_sec:
            content = f'v2:{CREDIT_SCALE}:{episode_units}:{minute_units}:{duration_rounding_sec}'
        return hashlib.sha256(content.encode()).hexdigest()

    @classmethod
    def for_rates(cls, episode_units: int, minute_units: int, *, duration_rounding_sec: int) -> Tariff:
        return cls(
            version=cls.content_hash(episode_units, minute_units, duration_rounding_sec),
            episode_units=episode_units,
            minute_units=minute_units,
            duration_rounding_sec=duration_rounding_sec,
        )

    def charge_units(self, duration_ns: int) -> int:
        if type(duration_ns) is not int or not 0 <= duration_ns <= INT64_MAX:
            raise ValueError('duration must be an integer nanosecond count within the storage limit')
        if self.duration_rounding_sec:
            step_ns = self.duration_rounding_sec * NANOSECONDS_PER_SECOND
            duration_ns = (duration_ns + step_ns - 1) // step_ns * step_ns
        units = self.episode_units + duration_ns * self.minute_units // NANOSECONDS_PER_MINUTE
        if units > INT64_MAX:
            raise ValueError('episode credits exceed the storage limit')
        return units

    @model_validator(mode='after')
    def _version_binds_the_rates(self) -> Self:
        if self.version != self.content_hash(self.episode_units, self.minute_units, self.duration_rounding_sec):
            raise ValueError('tariff version does not match its rates')
        return self


class QuoteLine(BaseModel):
    model_config = ConfigDict(extra='forbid', frozen=True)

    task_pos: int = Field(strict=True, ge=0, le=INT64_MAX)
    endpoint: str = Field(min_length=1)
    count: int = Field(strict=True, ge=1, le=INT64_MAX)
    cap_ns: int = Field(strict=True, ge=1, le=INT64_MAX)
    max_units: CreditUnits


class CreditQuote(BaseModel):
    model_config = ConfigDict(extra='forbid', frozen=True)

    terms: Tariff
    lines: tuple[QuoteLine, ...] = Field(min_length=1)
    total_units: CreditUnits

    @model_validator(mode='after')
    def _lines_match_the_terms(self) -> Self:
        bindings = [(line.task_pos, line.endpoint) for line in self.lines]
        if len(set(bindings)) != len(bindings):
            raise ValueError('quote repeats a task endpoint')
        for line in self.lines:
            maximum = line.count * self.terms.charge_units(line.cap_ns)
            if line.max_units != maximum:
                raise ValueError('quote line does not match its tariff')
        if self.total_units != sum(line.max_units for line in self.lines):
            raise ValueError('quote total does not match its lines')
        return self


class RequestBilling(BaseModel):
    model_config = ConfigDict(extra='forbid', frozen=True)

    mode: Slugged[BillingMode]
    quote: CreditQuote | None = None
    state: Slugged[BillingState]

    @model_validator(mode='after')
    def _mode_has_the_matching_quote(self) -> Self:
        if (self.mode is BillingMode.pay_as_you_go) != (self.quote is not None):
            raise ValueError('a pay_as_you_go request requires a quote, and a packaged request cannot carry one')
        if self.mode is BillingMode.packaged and self.state is not BillingState.settled:
            raise ValueError('a packaged request holds no credits')
        return self


class Charge(BaseModel):
    """The credit units of one run: `held_units` on hold now, and `charged_units` charged. A correction can make each
    one negative."""

    held_units: int
    charged_units: int


class CreditBalance(BaseModel):
    posted_units: CreditUnits
    reserved_units: CreditUnits

    @computed_field
    @property
    def available_units(self) -> int:
        return self.posted_units - self.reserved_units

    @model_validator(mode='after')
    def _holds_fit_the_balance(self) -> Self:
        if self.available_units < 0:
            raise ValueError('reserved credits exceed posted credits')
        return self


class CreditPackage(BaseModel):
    model_config = ConfigDict(extra='forbid', frozen=True)

    id: PackageId = Field(min_length=1)
    credit_units: CreditUnits = Field(gt=0)
    amount_minor: int = Field(strict=True, gt=0, le=INT64_MAX)
    currency: str = Field(pattern=r'^[a-z]{3}$')


class BillingAccount(BaseModel):
    org: OrgSlug
    mode: Slugged[BillingMode]
    billing_role: Slugged[BillingRole]
    balance: CreditBalance
    tariff: Tariff
    packages: tuple[CreditPackage, ...]


class PurchaseView(BaseModel):
    id: PurchaseId = Field(min_length=1)
    package: CreditPackage
    initiated_by: UserId
    created_at: AwareDatetime
    checkout_url: str | None = Field(default=None, min_length=1)
    granted_at: AwareDatetime | None = None
    review_reason: str | None = Field(default=None, min_length=1)

    @model_validator(mode='after')
    def _payable_link_matches_lifecycle(self) -> Self:
        if self.checkout_url is not None and (self.granted_at is not None or self.review_reason is not None):
            raise ValueError('a reviewed or credited purchase cannot carry a payable link')
        return self


class CouponRedemption(BaseModel):
    """`billing.coupons.redeem`: the organization that got the credits, and the credit units it got."""

    org: OrgSlug
    units: CreditUnits = Field(gt=0)


class PurchaseListResponse(BaseModel):
    purchases: list[PurchaseView]
    next: PurchaseId | None


class LedgerEntry(BaseModel):
    """One entry of the credit ledger of an organization. Each delta is in credit units, and can be negative.

    `posted_delta` changes the credits of the organization: a purchase adds, and a charge subtracts. `reserved_delta`
    changes the credits on hold for a run. `kind` is `purchase`, `coupon`, `adjustment`, `expiry`, `rig_hold`,
    `rig_settlement`, `sim_hold`, `sim_settlement` or `other`. A platform can add a kind. `submission` is the run that
    the entry holds credits for or charges.
    """

    id: int
    created_at: AwareDatetime
    kind: str
    posted_delta: int
    reserved_delta: int
    submission: SubmissionId | None = None


class LedgerListResponse(BaseModel):
    """`billing.ledger.list` — one page, newest first. `next` is the `before` of the page after it."""

    entries: list[LedgerEntry]
    next: int | None


class ExpiringCredits(BaseModel):
    """`units` are the available credits of an organization. They expire at `at`, unless credits are added before."""

    at: AwareDatetime
    units: CreditUnits


class CreditExpiry(BaseModel):
    """`billing.credits.expiry`. `expiring` is None for an organization with no available credits."""

    expiring: ExpiringCredits | None


class CreditPrice(BaseModel):
    """The price of one credit in minor units of `currency`, and the limits of one purchase in whole credits."""

    unit_amount_minor: int
    currency: str
    min_credits: int
    max_credits: int
    default_credits: int


class RigRates(BaseModel):
    """A rig episode costs `episode_units`, plus its duration at the hourly rate. The duration rounds up to
    `duration_rounding_sec`."""

    episode_units: CreditUnits
    units_per_hour: CreditUnits
    duration_rounding_sec: int


class SimPrice(BaseModel):  # NOLINT(dup_struct): a published price; a Tariff has a version that binds its rates
    """A simulator episode costs `episode_units`, plus its simulated time at the rate of a minute. The time rounds up to
    `duration_rounding_sec`."""

    episode_units: CreditUnits
    minute_units: CreditUnits
    duration_rounding_sec: int


class SimPriceLine(BaseModel):
    """The price on one simulator. `hosting` is `hosted` for a policy that the platform serves, and `own_server` for a
    policy on the server of the caller."""

    simulator: str
    hosting: str
    price: SimPrice


class SimExample(BaseModel):
    """The most that one full run of `eval` costs: each episode at its limit of simulated time."""

    eval: EvalRef
    simulator: str
    hosting: str
    episodes: int
    sim_seconds: float
    credit_units: CreditUnits


class Pricing(BaseModel):
    """`pricing.get` — each rate in credit units, of which one credit has `units_per_credit`. `credit_price` is None
    while a personal organization can buy no credits. `rig` is None, and `sim` empty, while no price is published."""

    units_per_credit: int
    credit_price: CreditPrice | None
    rig: RigRates | None
    sim: list[SimPriceLine]
    sim_examples: list[SimExample]
