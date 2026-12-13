import os
from dotenv import load_dotenv
load_dotenv()

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from database import models, auth_models  # noqa: F401
from routers.auth_router import router as auth_router
from routers.analytics_router import router as analytics_router
from routers.documents_router import router as documents_router
from routers.assistant_router import router as assistant_router
from routers.products_router import router as products_router
from routers.suppliers_router import router as suppliers_router
from routers.stock_movements_router import router as stock_movements_router

app = FastAPI(
    title="AI Powered Inventory Management",
    description="An inventory management API with an AI assistant.",
    version="1.0.0"
)

origins = [origin.strip() for origin in os.getenv("CORS_ORIGINS", "http://localhost:5173,http://127.0.0.1:5173").split(",") if origin.strip()]
app.add_middleware(
    CORSMiddleware,
    allow_origins=origins,
    allow_credentials=True,
    allow_methods=["GET", "POST", "PUT", "PATCH", "DELETE", "OPTIONS"],
    allow_headers=["Authorization", "Content-Type"],
)


app.include_router(products_router)
app.include_router(suppliers_router)
app.include_router(stock_movements_router)
app.include_router(assistant_router)
app.include_router(auth_router)
app.include_router(analytics_router)
app.include_router(documents_router)

@app.get("/")
def home():
    return {
        "message": "AI Inventory Management API is running!"
    }




