"""FastAPI service exposing /predict, /explain, /health and /stats. Interactive docs at /docs
(GET / redirects there).

Run with: uvicorn src.app:app
"""

import logging
import os
import re
import time
from collections.abc import AsyncIterator, Awaitable, Callable
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any, Literal

from fastapi import FastAPI, HTTPException, Request
from fastapi.responses import JSONResponse, RedirectResponse, Response
from pydantic import BaseModel, ConfigDict, Field, field_validator
from starlette.routing import Match

from src import __version__, config
from src.explain import DomainExplainer, build_explainer
from src.features import (
    features_for_domain,
    normalize_domain,
    public_suffix,
    second_level_label,
)
from src.model_loader import ModelInfo, load_model, model_info, read_pointer
from src.monitoring import (
    UNMATCHED_ENDPOINT,
    StatsCollector,
    access_log_line,
    configure_access_logger,
)
from src.scope import check_scope

logger = logging.getLogger(__name__)
access_logger = configure_access_logger()

# The commit the running image was built from (Docker build arg GIT_SHA); identifies a deployment.
GIT_SHA_ENV_VAR = "GIT_SHA"
UNKNOWN_GIT_SHA = "unknown"

MAX_DOMAIN_LENGTH = 253
# Limit on the raw input, checked by Pydantic before normalize_domain runs (C4). A domain is at
# most 253 characters; the rest leaves room for a pasted URL (scheme, credentials, port, path).
MAX_RAW_INPUT_LENGTH = 1024
MAX_LABEL_LENGTH = 63
LABEL_CHARS = re.compile(r"^[a-z0-9-]+$")

EXAMPLE_VERSION_PLACEHOLDER = "<served model version>"


def example_model_version(pointer: Path = config.PRODUCTION_MODEL_POINTER) -> str:
    """The committed production model's version, shown in the OpenAPI examples.

    Read once at import, so the examples never show a model that is no longer served. If the
    pointer cannot be read, a placeholder is shown; the app still starts without a model.
    """
    try:
        return str(read_pointer(pointer)["version"])
    except Exception:
        return EXAMPLE_VERSION_PLACEHOLDER


EXAMPLE_VERSION = example_model_version()


# ---------------------------------------------------------------------------
# Domain validation (DNS rules, applied after normalize_domain)
# ---------------------------------------------------------------------------


def validate_domain(raw: str) -> str:
    """Normalize a domain and check DNS syntax. Returns the normalized domain.

    Raises ValueError with a readable message for the first rule that fails.
    """
    domain = normalize_domain(raw)
    if not domain:
        raise ValueError("domain is empty after normalization")
    if not domain.isascii():
        raise ValueError("domain must be ASCII (use punycode, e.g. xn--bcher-kva.de)")
    if len(domain) > MAX_DOMAIN_LENGTH:
        raise ValueError(f"domain is longer than {MAX_DOMAIN_LENGTH} characters")
    if "." not in domain:
        raise ValueError("domain must contain at least one dot, e.g. example.com")
    for label in domain.split("."):
        if not 1 <= len(label) <= MAX_LABEL_LENGTH:
            raise ValueError(f"each label must be 1-{MAX_LABEL_LENGTH} characters long")
        if not LABEL_CHARS.match(label):
            raise ValueError(f"label '{label}' may only contain letters, digits and hyphens")
        if label.startswith("-") or label.endswith("-"):
            raise ValueError(f"label '{label}' must not start or end with a hyphen")
    if not public_suffix(domain):
        raise ValueError(
            f"'{domain}' has no known public suffix; "
            "IP addresses and internal names are not supported"
        )
    if not second_level_label(domain):
        raise ValueError(f"'{domain}' has no second-level label (it is a bare public suffix)")
    return domain


# ---------------------------------------------------------------------------
# Request / response models
# ---------------------------------------------------------------------------


class PredictRequest(BaseModel):
    domain: str = Field(
        max_length=MAX_RAW_INPUT_LENGTH,
        description=(
            "Domain name or URL; it is normalized before prediction. "
            f"At most {MAX_RAW_INPUT_LENGTH} characters."
        ),
    )

    model_config = ConfigDict(
        json_schema_extra={
            "examples": [
                {"domain": "moiqidfvjjhjmndqp.in"},
                {"domain": "teco.com.tw"},
                {"domain": "HTTP://Example.COM/path"},
                {"domain": "abcxyzqwrtplk.blogspot.com"},
            ]
        }
    )

    @field_validator("domain")
    @classmethod
    def check_domain(cls, value: str) -> str:
        return validate_domain(value)


# A real response of the M1 gb model; model_version shows the served model's version.
OUT_OF_SCOPE_EXAMPLE: dict[str, Any] = {
    "domain": "abcxyzqwrtplk.blogspot.com",
    "label": "benign",
    "probability": 0.0451,
    "model_version": EXAMPLE_VERSION,
    "in_scope": False,
    "warning": (
        "'abcxyzqwrtplk.blogspot.com' is under the private suffix 'blogspot.com' (a hosting or "
        "dynamic-DNS provider); the model only sees the label 'blogspot', so the prediction says "
        "nothing about 'abcxyzqwrtplk'."
    ),
}


class PredictResponse(BaseModel):
    domain: str = Field(description="The normalized domain that was classified.")
    label: Literal["benign", "dga"]
    probability: float = Field(ge=0, le=1, description="P(dga), rounded to 4 decimals.")
    model_version: str
    in_scope: bool = Field(
        description=(
            "false when the domain is under a private suffix (e.g. x.blogspot.com) or contains "
            "a punycode (xn--) label: the prediction is returned but is not meaningful."
        )
    )
    warning: str | None = Field(description="Why the domain is out of scope; null when in scope.")

    model_config = ConfigDict(
        json_schema_extra={
            "examples": [
                {
                    "domain": "moiqidfvjjhjmndqp.in",
                    "label": "dga",
                    "probability": 0.996,
                    "model_version": EXAMPLE_VERSION,
                    "in_scope": True,
                    "warning": None,
                },
                OUT_OF_SCOPE_EXAMPLE,
            ]
        }
    )


class FeatureContribution(BaseModel):
    feature: str = Field(description="Feature name (from the served model's feature set).")
    value: float = Field(description="The feature's value for this domain.")
    contribution: float = Field(description="Push toward dga (positive) or benign (negative).")


class ExplainResponse(PredictResponse):
    base_value: float = Field(
        description="Model output before any feature is considered (the explainer's baseline)."
    )
    top_contributing_features: list[FeatureContribution]
    output_units: Literal["log_odds", "probability"] = Field(
        description=(
            "Units of base_value and the contributions: log_odds for gb, hgb and logreg, "
            "probability (P(dga)) for rf."
        )
    )

    model_config = ConfigDict(
        json_schema_extra={
            "examples": [
                {  # a real response of the M1 gb model; the version is the served one (rounded)
                    "domain": "moiqidfvjjhjmndqp.in",
                    "label": "dga",
                    "probability": 0.996,
                    "model_version": EXAMPLE_VERSION,
                    "in_scope": True,
                    "warning": None,
                    "output_units": "log_odds",
                    "base_value": -0.0369,
                    "top_contributing_features": [
                        {"feature": "length", "value": 17.0, "contribution": 1.4049},
                        {
                            "feature": "trigram_mean_logfreq",
                            "value": -5.5008,
                            "contribution": 1.175,
                        },
                        {
                            "feature": "longest_dict_word_ratio",
                            "value": 0.0,
                            "contribution": 1.0429,
                        },
                        {"feature": "longest_consonant_run", "value": 12.0, "contribution": 0.6608},
                        {"feature": "digit_ratio", "value": 0.0, "contribution": 0.4129},
                    ],
                }
            ]
        }
    )


class HealthResponse(BaseModel):
    status: Literal["healthy", "degraded", "unhealthy"] = Field(
        description=(
            "healthy: model and explainer loaded. degraded (still HTTP 200): the model serves "
            "/predict but the explainer failed, so /explain returns 503. unhealthy (HTTP 503): "
            "no model."
        )
    )
    model_loaded: bool
    explainer_loaded: bool
    git_sha: str = Field(
        description='Commit the image was built from (GIT_SHA env var); "unknown" when not set.'
    )
    model_version: str | None = None
    feature_version: str | None = Field(
        default=None, description="The served model's feature set (src.features.FEATURE_SETS)."
    )
    threshold: float | None = Field(
        default=None, description="The served model's threshold: dga when P(dga) >= threshold."
    )

    model_config = ConfigDict(
        json_schema_extra={
            "examples": [
                {
                    "status": "healthy",
                    "model_loaded": True,
                    "explainer_loaded": True,
                    "git_sha": "67fc13b",
                    "model_version": EXAMPLE_VERSION,
                    "feature_version": "v1",
                    "threshold": 0.5,
                },
                {
                    "status": "degraded",
                    "model_loaded": True,
                    "explainer_loaded": False,
                    "git_sha": "67fc13b",
                    "model_version": EXAMPLE_VERSION,
                    "feature_version": "v1",
                    "threshold": 0.5,
                },
            ]
        }
    )


class EndpointStats(BaseModel):
    count: int
    by_status_class: dict[str, int] = Field(description='Counts per status class, e.g. "2xx".')
    avg_latency_ms: float | None = Field(description="Mean latency; null before any request.")


class RequestStats(BaseModel):
    total: int = Field(description="All requests, including /health checks and /stats itself.")
    by_status_class: dict[str, int]
    avg_latency_ms: float | None
    by_endpoint: dict[str, EndpointStats] = Field(
        description='Keyed by "METHOD /route"; requests that match no route are "unmatched".'
    )


class PredictionStats(BaseModel):
    count: int = Field(description="Successful predictions from /predict and /explain.")
    by_endpoint: dict[str, int] = Field(
        description='Those predictions per endpoint ("POST /predict", "POST /explain").'
    )
    by_label: dict[str, int]
    mean_probability_dga: float | None = Field(
        description="Mean P(dga) over those predictions; null before the first one."
    )
    out_of_scope: int = Field(description="Of those predictions, how many had in_scope false.")


class DriftReference(BaseModel):
    source: str = Field(description="Rows the reference was computed on.")
    rows: int
    bins: int
    histogram: list[float] = Field(description="Share of reference P(dga) values per equal bin.")
    flag_rate: float = Field(description="Share of reference rows at or above the threshold.")
    feature_version: str
    threshold: float


class DriftStats(BaseModel):
    window: int = Field(description="Size of the window: the last in-scope predictions.")
    count: int = Field(description="Predictions in the window now (in-scope, both endpoints).")
    flag_rate: float | None = Field(description="Share of the window labelled dga.")
    histogram: list[float] = Field(description="Share of the window's P(dga) per equal bin.")
    psi: float | None = Field(
        description="Population stability index against the reference; null without one."
    )
    alert: bool = Field(
        description="Switches on when count >= min_predictions and psi >= psi_alert, and off only "
        "when psi falls below psi_clear (in between it keeps its state). Live traffic is "
        "unlabeled: this is a change in the inputs, not a measured accuracy drop."
    )
    min_predictions: int
    psi_alert: float = Field(description="PSI at or above which the alert switches on.")
    psi_clear: float = Field(description="PSI below which an active alert switches off.")
    reference: DriftReference | None = Field(
        description="The served model's reference (validation benign rows); null when the model "
        "has none (the M1 model), and then the alert never fires."
    )


class StatsResponse(BaseModel):
    model_version: str | None = Field(description="null when no model is loaded.")
    started_at: str = Field(description="UTC start time of this process; counters start here.")
    uptime_seconds: float
    requests: RequestStats
    predictions: PredictionStats
    drift: DriftStats

    model_config = ConfigDict(
        json_schema_extra={
            "examples": [
                {
                    "model_version": EXAMPLE_VERSION,
                    "started_at": "2026-11-25T09:00:00.000+00:00",
                    "uptime_seconds": 123.456,
                    "requests": {
                        "total": 6,
                        "by_status_class": {"2xx": 5, "4xx": 1},
                        "avg_latency_ms": 7.512,
                        "by_endpoint": {
                            "GET /health": {
                                "count": 2,
                                "by_status_class": {"2xx": 2},
                                "avg_latency_ms": 0.811,
                            },
                            "POST /predict": {
                                "count": 4,
                                "by_status_class": {"2xx": 3, "4xx": 1},
                                "avg_latency_ms": 10.863,
                            },
                        },
                    },
                    "predictions": {
                        "count": 3,
                        "by_endpoint": {"POST /predict": 3, "POST /explain": 0},
                        "by_label": {"benign": 2, "dga": 1},
                        "mean_probability_dga": 0.3349,
                        "out_of_scope": 1,
                    },
                    "drift": {
                        "window": 500,
                        "count": 2,
                        "flag_rate": 0.5,
                        "histogram": [0.5, 0, 0, 0, 0, 0, 0, 0, 0, 0.5],
                        "psi": None,
                        "alert": False,
                        "min_predictions": 200,
                        "psi_alert": 0.2,
                        "psi_clear": 0.1,
                        "reference": None,
                    },
                }
            ]
        }
    )


# ---------------------------------------------------------------------------
# App
# ---------------------------------------------------------------------------


@asynccontextmanager
async def lifespan(app: FastAPI) -> AsyncIterator[None]:
    """Load the model once at startup. If loading fails, log it and run without a model."""
    app.state.model = None
    app.state.metadata = {}
    app.state.info = None  # the served model's feature version and threshold
    app.state.explainer = None
    app.state.stats = StatsCollector()  # in memory: counters reset on every start
    app.state.git_sha = os.environ.get(GIT_SHA_ENV_VAR) or UNKNOWN_GIT_SHA
    try:
        model, metadata = load_model()
        app.state.info = model_info(metadata)
        app.state.model, app.state.metadata = model, metadata
        logger.info(
            "Loaded model version %s (features %s, threshold %s)",
            metadata["version"],
            app.state.info.feature_version,
            app.state.info.threshold,
        )
    except Exception:
        logger.exception("Could not load the model; /predict and /explain will return 503")
    if app.state.model is not None:
        app.state.stats = StatsCollector(served_drift_reference(app.state.metadata, app.state.info))
    if app.state.model is not None:
        try:
            app.state.explainer = build_explainer(
                app.state.model, app.state.metadata["model_type"], app.state.info.feature_version
            )
        except Exception:
            logger.exception("Could not build the explainer; /explain will return 503")
    yield


def served_drift_reference(metadata: dict[str, Any], info: ModelInfo) -> dict[str, Any] | None:
    """The model's drift reference, if it has one computed with its own features and threshold."""
    reference = metadata.get("drift_reference")
    if reference is None:
        logger.info("No drift reference for this model: /stats drift never alerts")
        return None
    if (reference.get("feature_version"), reference.get("threshold")) != (
        info.feature_version,
        info.threshold,
    ):
        logger.warning(
            "Ignoring the drift reference: computed for features %s and threshold %s, but the "
            "model uses %s and %s",
            reference.get("feature_version"),
            reference.get("threshold"),
            info.feature_version,
            info.threshold,
        )
        return None
    return reference


DESCRIPTION = """
DGAlert classifies a domain name as **benign** or **dga** (generated by a malware Domain
Generation Algorithm) from the domain string alone. Features are computed on the second-level
label (`mail.google.co.uk` -> `google`). A domain is labelled `dga` when P(dga) >= the served
model's threshold, which `GET /health` shows together with the model's feature set.
"""

app = FastAPI(title="DGAlert", description=DESCRIPTION, version=__version__, lifespan=lifespan)


def endpoint_key(request: Request) -> str:
    """ "METHOD /route/template" for the route that served the request, else "unmatched".

    Using the template (not the raw path) keeps the number of keys bounded, e.g. under 404 scans.
    FastAPI's own /docs and /openapi.json routes do not set scope["route"], so match them here.
    """
    route = request.scope.get("route")
    if route is None:
        route = next(
            (r for r in request.app.router.routes if r.matches(request.scope)[0] == Match.FULL),
            None,
        )
    if route is None:
        return UNMATCHED_ENDPOINT
    return f"{request.method} {route.path}"


@app.middleware("http")
async def record_stats(
    request: Request, call_next: Callable[[Request], Awaitable[Response]]
) -> Response:
    """Time every request, update /stats and write one JSON access log line."""
    start = time.perf_counter()
    status_code = 500  # if the handler raises, the client gets a 500
    try:
        response = await call_next(request)
        status_code = response.status_code
        return response
    finally:
        latency_ms = (time.perf_counter() - start) * 1000
        prediction = getattr(request.state, "prediction", None)
        stats: StatsCollector | None = getattr(request.app.state, "stats", None)
        if stats is not None:
            stats.record_request(endpoint_key(request), status_code, latency_ms)
            if prediction is not None:  # set by /predict and /explain
                stats.record_prediction(
                    prediction["label"],
                    prediction["probability"],
                    prediction["in_scope"],
                    endpoint_key(request),
                )
        access_logger.info(
            access_log_line(request.method, request.url.path, status_code, latency_ms, prediction)
        )


NOT_LOADED = "Model not loaded; the server log gives the reason (e.g. a failed SHA-256 check)."
EXPLAIN_TOP_K = 5
NO_EXPLAINER = "Explainer not available for the loaded model; see the server log."

EXPLAIN_DESCRIPTION = """Classify one domain and show which features drove the decision.

Each contribution is in the model's own output units, given in output_units: log-odds for gb,
hgb and logreg, P(dga) for rf. **Positive values push toward "dga", negative values toward
"benign"**. base_value plus the contributions of all the model's features equals the model
output; only the top 5 by absolute size are returned."""


def get_model(request: Request) -> Any:
    """The loaded model, or 503 if startup could not load one."""
    model = request.app.state.model
    if model is None:
        raise HTTPException(status_code=503, detail=NOT_LOADED)
    return model


def predict_proba(model: Any, domain: str, info: ModelInfo) -> float:
    """P(dga) for one normalized domain, with the served model's own feature version."""
    return float(model.predict_proba(features_for_domain(domain, info.feature_version))[0, 1])


def classify(model: Any, domain: str, request: Request) -> PredictResponse:
    """Shared by /predict and /explain: P(dga), label, model version and the scope check.

    The label uses the served model's own threshold (latest.json "threshold", default 0.5).
    """
    info: ModelInfo = request.app.state.info
    proba = predict_proba(model, domain, info)
    in_scope, warning = check_scope(domain)
    return PredictResponse(
        domain=domain,
        label="dga" if proba >= info.threshold else "benign",
        probability=round(proba, 4),
        model_version=str(request.app.state.metadata["version"]),
        in_scope=in_scope,
        warning=warning,
    )


@app.post(
    "/predict",
    response_model=PredictResponse,
    responses={503: {"description": "No model is loaded"}},
)
def predict(body: PredictRequest, request: Request) -> PredictResponse:
    """Classify one domain as benign or dga."""
    response = classify(get_model(request), body.domain, request)
    # Read by the stats middleware: counted in /stats and logged (never the domain itself).
    request.state.prediction = {
        "label": response.label,
        "probability": response.probability,
        "in_scope": response.in_scope,
    }
    return response


@app.post(
    "/explain",
    response_model=ExplainResponse,
    description=EXPLAIN_DESCRIPTION,
    responses={503: {"description": "No model (or no explainer) is loaded"}},
)
def explain(body: PredictRequest, request: Request) -> ExplainResponse:
    model = get_model(request)
    explainer: DomainExplainer | None = request.app.state.explainer
    if explainer is None:
        raise HTTPException(status_code=503, detail=NO_EXPLAINER)
    prediction = classify(model, body.domain, request)
    explanation = explainer.explain(body.domain, top_k=EXPLAIN_TOP_K)
    # Counted in /stats predictions (under "POST /explain") and logged, like /predict.
    request.state.prediction = {
        "label": prediction.label,
        "probability": prediction.probability,
        "in_scope": prediction.in_scope,
    }
    return ExplainResponse(
        **prediction.model_dump(),
        output_units=explainer.output_units,
        base_value=explanation.base_value,
        top_contributing_features=explanation.top_contributing_features,
    )


@app.get(
    "/health",
    response_model=HealthResponse,
    response_model_exclude_none=True,
    responses={503: {"model": HealthResponse, "description": "No model is loaded"}},
)
def health(request: Request) -> HealthResponse | JSONResponse:
    """Model and explainer status (used by the container and Render health checks).

    200 "healthy" with both loaded; 200 "degraded" when the explainer failed (only /explain is
    down, so the service should not be restarted for it); 503 "unhealthy" without a model.
    """
    explainer_loaded = request.app.state.explainer is not None
    if request.app.state.model is None:
        return JSONResponse(
            status_code=503,
            content={
                "status": "unhealthy",
                "model_loaded": False,
                "explainer_loaded": explainer_loaded,
                "git_sha": request.app.state.git_sha,
            },
        )
    return HealthResponse(
        status="healthy" if explainer_loaded else "degraded",
        model_loaded=True,
        explainer_loaded=explainer_loaded,
        git_sha=request.app.state.git_sha,
        model_version=str(request.app.state.metadata["version"]),
        feature_version=request.app.state.info.feature_version,
        threshold=request.app.state.info.threshold,
    )


@app.get("/", include_in_schema=False)
def root() -> RedirectResponse:
    """The bare URL has nothing to show: send visitors to the interactive docs (C6)."""
    return RedirectResponse(url="/docs")


@app.get("/stats", response_model=StatsResponse)
def stats(request: Request) -> StatsResponse:
    """Request counts, latency and prediction statistics since this process started.

    predictions covers both /predict and /explain (per endpoint under predictions.by_endpoint).
    Counters are kept in memory and reset when the service restarts. Health checks call /health
    regularly, so requests.total rises on its own; read "POST /predict" under by_endpoint.
    drift compares the last in-scope predictions with the served model's reference (null for a
    model without one, which then never alerts).
    """
    snapshot = request.app.state.stats.snapshot()
    version = request.app.state.metadata.get("version") if request.app.state.model else None
    return StatsResponse(model_version=None if version is None else str(version), **snapshot)
