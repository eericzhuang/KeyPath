"""KeyPath Resident Retention & NOI Intelligence Engine API: renewal risk, maintenance
risk, recommended actions and owner ROI.

Stateless. The trained models and ROI assumption sets load once at startup; leases,
units and events arrive with each request and are not kept. See docs/api.md.

    python -m training.train          # writes models/ (once)
    uvicorn app.main:app --reload     # SPARC_MODEL_DIR picks another model folder
"""

import os
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Optional

from fastapi import FastAPI
from fastapi.responses import RedirectResponse
from fastapi.staticfiles import StaticFiles

from app.api.engine import Engine, load_assumption_sets, load_engine
from app.api.routes import roi, scenarios, scoring
from app.api.schemas import Health
from app.roi import FORMULA_VERSION

DEFAULT_MODEL_DIR = Path("models")
DEMO_DIR = Path(__file__).resolve().parent.parent / "demo"  # the demo UI and its seed file


def create_app(engine: Optional[Engine] = None, model_dir: Optional[Path] = None) -> FastAPI:
    """`engine` is for tests; otherwise models load from `model_dir`, $SPARC_MODEL_DIR
    or ./models. If they cannot load, the app still starts: /health says why, and
    scoring answers 503. The ROI calculator and the assumption sets need no models."""

    @asynccontextmanager
    async def lifespan(app: FastAPI):
        if app.state.engine is None:
            folder = model_dir or Path(os.environ.get("SPARC_MODEL_DIR", DEFAULT_MODEL_DIR))
            try:
                app.state.engine = load_engine(folder)
                app.state.assumption_sets = app.state.engine.assumption_sets
            except (OSError, ValueError) as e:
                app.state.engine_error = str(e)
        yield

    app = FastAPI(title="KeyPath Resident Retention & NOI Intelligence Engine", version="0.2.0", lifespan=lifespan,
                  description="Decision support only: nothing here writes to a lease, "
                              "ledger or rewards system.")
    app.state.engine = engine
    app.state.engine_error = None
    app.state.assumption_sets = engine.assumption_sets if engine else load_assumption_sets()
    app.include_router(scoring.router)
    app.include_router(roi.router)
    app.include_router(scenarios.router)
    # The demo UI: a static page that calls the endpoints above (docs/demo.md).
    app.mount("/demo", StaticFiles(directory=DEMO_DIR, html=True), name="demo")

    @app.get("/", include_in_schema=False)
    def root() -> RedirectResponse:
        return RedirectResponse("/demo/")

    @app.get("/health", response_model=Health, tags=["meta"])
    def health() -> Health:
        e = app.state.engine
        sets = sorted(app.state.assumption_sets)
        return Health(status="ok" if e else "unavailable", models_loaded=e is not None,
                      detail=app.state.engine_error, assumption_sets=sets,
                      formula_version=FORMULA_VERSION)

    return app


app = create_app()
