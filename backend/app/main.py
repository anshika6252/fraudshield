from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from pathlib import Path

from fastapi import FastAPI, Request
from fastapi.openapi.docs import get_swagger_ui_html
from fastapi.staticfiles import StaticFiles
from fastapi.exceptions import RequestValidationError
from fastapi.responses import HTMLResponse, JSONResponse
from fastapi.middleware.cors import CORSMiddleware

from app.config import Settings
from app.database import initialize_database
from app.inference import load_inference
from app.predictions import router as prediction_router


def create_app(settings: Settings | None = None) -> FastAPI:
    config = settings if settings is not None else Settings()

    @asynccontextmanager
    async def lifespan(application: FastAPI) -> AsyncIterator[None]:
        engine = initialize_database(config.sqlite_path)
        application.state.engine = engine
        try:
            application.state.inference = load_inference(config.model_path)
            yield
        finally:
            engine.dispose()

    application = FastAPI(title="FraudShield API", lifespan=lifespan, docs_url=None)
    application.add_middleware(
        CORSMiddleware,
        allow_origins=config.cors_origins,
        allow_methods=["GET", "POST"],
        allow_headers=["Content-Type"],
    )

    application.mount(
        "/swagger-assets",
        StaticFiles(directory=Path(__file__).parent / "static" / "swagger-ui"),
        name="swagger-assets",
    )

    @application.get("/docs", include_in_schema=False)
    def swagger_docs(request: Request) -> HTMLResponse:
        root = request.scope.get("root_path", "").rstrip("/")
        return get_swagger_ui_html(
            title=f"{application.title} - Swagger UI",
            openapi_url=f"{root}/openapi.json",
            swagger_js_url=f"{root}/swagger-assets/swagger-ui-bundle.js",
            swagger_css_url=f"{root}/swagger-assets/swagger-ui.css",
            swagger_favicon_url=f"{root}/swagger-assets/favicon-32x32.png",
        )

    application.include_router(prediction_router)

    @application.exception_handler(RequestValidationError)
    async def validation_error(_request: Request, error: RequestValidationError) -> JSONResponse:
        # Keep rejected values out of responses, including unexpected identifiers.
        return JSONResponse(
            status_code=422,
            content={"detail": [
                {key: item[key] for key in ("loc", "msg", "type")} for item in error.errors()
            ]},
        )

    @application.get("/api/health")
    def health() -> dict[str, str]:
        return {"status": "ok"}

    return application


app = create_app()
