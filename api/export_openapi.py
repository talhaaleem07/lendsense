"""Export the LendSense OpenAPI schema to reports/openapi.json without external calls."""

from __future__ import annotations

import json
import os
from pathlib import Path

from api.config import PROJECT_ROOT, load_settings

DEFAULT_OPENAPI_PATH = PROJECT_ROOT / "reports" / "openapi.json"


def export_openapi_schema(out_path: Path = DEFAULT_OPENAPI_PATH) -> Path:
    """Build the FastAPI OpenAPI JSON schema and write it deterministically to disk."""
    # Ensure importing api.main works even in clean CI without a .env file
    if not os.getenv("JWT_SECRET"):
        os.environ["JWT_SECRET"] = "openapi-schema-export-placeholder-32-chars"
    from api.main import create_app

    settings = load_settings(
        load_env=False,
        overrides={"JWT_SECRET": os.environ["JWT_SECRET"], "DOCS_ENABLED": "true"},
    )
    app_instance = create_app(settings=settings)
    schema = app_instance.openapi()
    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(schema, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    return out_path


def main() -> int:
    dest = export_openapi_schema()
    print(f"Exported OpenAPI schema to {dest}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
