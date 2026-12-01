# FraudShield contributor guide

- `backend/app/main.py` defines the FastAPI application factory, lifespan, local CORS policy, and health route. `config.py` loads typed environment settings and `database.py` owns SQLAlchemy engine creation. Keep API routes under `/api`.
- `backend/tests/` uses pytest and FastAPI's context-managed TestClient. Use temporary SQLite paths and exercise startup through the app lifespan.
- `frontend/src/` contains a single React dashboard with TypeScript and Tailwind CSS. Keep server URLs configurable, validate API responses, and provide accessible status feedback.
- Keep Python modules small and typed, and use strict TypeScript. Document new settings in the relevant `.env.example`. Keep tracked files free of local databases, real cardholder data, datasets, and trained artifacts.
- Target Windows PowerShell, CPU-only development, and 8 GB RAM. Prefer local open-source tools and add dependencies only for a current feature.
- Run `python -m pytest` from `backend/` with the virtual environment interpreter and `npm run build` from `frontend/` before handing off changes.

## Next phases

1. Add a documented offline dataset workflow for a public, de-identified dataset. Inspect its schema and class imbalance.
2. Define validated transaction inputs and persistence requirements. Keep raw payment card identifiers out of storage and logs.
3. Train and evaluate a lightweight CPU baseline offline after that phase is requested. Guard against data leakage and report precision, recall, and precision-recall AUC.
4. Integrate a validated model artifact and expose prediction endpoints and dashboard results only when a real model is available.
