from fastapi import APIRouter, Depends
from sqlalchemy import func
from sqlalchemy.orm import Session

from database.auth_models import UsageEvent
from database.dependencies import get_db
from services.security import get_current_user


router = APIRouter(
    prefix="/analytics",
    tags=["Analytics"],
    dependencies=[Depends(get_current_user)],
)


@router.get("/usage")
def get_usage_analytics(db: Session = Depends(get_db)):
    summary = db.query(
        func.count(UsageEvent.id),
        func.sum(UsageEvent.total_tokens),
        func.sum(UsageEvent.estimated_cost_usd),
        func.avg(UsageEvent.latency_ms),
    ).one()
    status_counts = dict(
        db.query(UsageEvent.status, func.count(UsageEvent.id))
        .group_by(UsageEvent.status)
        .all()
    )
    model_counts = dict(
        db.query(UsageEvent.model, func.count(UsageEvent.id))
        .group_by(UsageEvent.model)
        .all()
    )
    return {
        "request_count": summary[0] or 0,
        "total_tokens": summary[1],
        "estimated_cost_usd": summary[2],
        "average_latency_ms": round(summary[3]) if summary[3] is not None else None,
        "status_counts": status_counts,
        "model_usage": model_counts,
    }
