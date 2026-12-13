
import os
import time

from fastapi import APIRouter, Depends, HTTPException
from sqlalchemy.orm import Session

from database.auth_models import UsageEvent, User
from database.dependencies import get_db
from schema import AssistantRequest, AssistantResponse
from LLM.agent import agent
from services.security import get_current_user


router = APIRouter(
    prefix="/assistant",
    tags=["AI Assistant"], dependencies=[Depends(get_current_user)]
)


@router.post("/ask", response_model=AssistantResponse)
def ask_assistant(
    request: AssistantRequest,
    db: Session = Depends(get_db),
    user: User = Depends(get_current_user),
):

    config = {
        "configurable": {
            "thread_id": request.conversation_id
        }
    }

    try:
        previous = agent.get_state(config).values.get("messages", [])
        previous_count = len(previous)
    except Exception:
        previous_count = 0
    started = time.perf_counter()
    try:
        response = agent.invoke(
            {"messages": [{"role": "user", "content": request.question}]},
            config=config,
        )
    except Exception:
        db.add(UsageEvent(
            user_id=user.id,
            model=os.getenv("GEMINI_MODEL", "gemini-3.5-flash-lite"),
            status="error",
            latency_ms=round((time.perf_counter() - started) * 1000),
        ))
        db.commit()
        raise HTTPException(status_code=502, detail="The assistant request failed")

    answer = response["messages"][-1].content

    if isinstance(answer, list):
        answer = "".join(
            block.get("text", "")
            for block in answer
            if isinstance(block, dict) and block.get("type") == "text"
        )

    messages = response.get("messages", [])[previous_count:]
    usage = [getattr(message, "usage_metadata", None) for message in messages]
    usage = [item for item in usage if isinstance(item, dict) and item]
    prompt_tokens = sum(item.get("input_tokens", 0) for item in usage) if usage else None
    completion_tokens = sum(item.get("output_tokens", 0) for item in usage) if usage else None
    total_tokens = sum(item.get("total_tokens", 0) for item in usage) if usage else None
    input_rate = os.getenv("GEMINI_INPUT_USD_PER_MILLION_TOKENS")
    output_rate = os.getenv("GEMINI_OUTPUT_USD_PER_MILLION_TOKENS")
    cost = None
    if usage and input_rate is not None and output_rate is not None:
        cost = (prompt_tokens * float(input_rate) + completion_tokens * float(output_rate)) / 1_000_000
    db.add(UsageEvent(
        user_id=user.id,
        model=os.getenv("GEMINI_MODEL", "gemini-3.5-flash-lite"),
        status="success",
        latency_ms=round((time.perf_counter() - started) * 1000),
        prompt_tokens=prompt_tokens,
        completion_tokens=completion_tokens,
        total_tokens=total_tokens,
        estimated_cost_usd=cost,
    ))
    db.commit()

    return {
        "answer": answer
    }

