from contextlib import asynccontextmanager
from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware

from app.schemas import CaseUpdate, ScoreResponse, Transaction
from app.services import cases
from app.services.scoring import fraud_scorer


@asynccontextmanager
async def lifespan(_: FastAPI):
    cases.initialize()
    yield


app = FastAPI(title="Sentinel Fraud API", version="0.1.0", lifespan=lifespan)
app.add_middleware(
    CORSMiddleware, allow_origins=["http://localhost:8501"], allow_methods=["*"], allow_headers=["*"]
)


@app.get("/health")
def health() -> dict:
    return {"status": "ok", "model_loaded": fraud_scorer.model is not None}


@app.post("/v1/score", response_model=ScoreResponse)
def score(transaction: Transaction) -> ScoreResponse:
    result = fraud_scorer.score(transaction)
    cases.save_if_alert(transaction, result)
    return result


@app.get("/v1/cases")
def get_cases(limit: int = 100) -> list[dict]:
    return cases.list_cases(min(limit, 500))


@app.patch("/v1/cases/{transaction_id}")
def patch_case(transaction_id: str, patch: CaseUpdate) -> dict:
    result = cases.update_case(transaction_id, patch)
    if result is None:
        raise HTTPException(status_code=404, detail="Case not found")
    return result
