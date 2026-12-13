
from pydantic import BaseModel


from pydantic import BaseModel, EmailStr


from datetime import datetime
from typing import Literal

from pydantic import BaseModel, EmailStr


# Product Schemas
class ProductCreate(BaseModel):
    name: str
    category: str
    price: float
    quantity: int = 0
    reorder_level: int = 5
    supplier_id: int | None = None


class ProductResponse(BaseModel):
    id: int
    name: str
    category: str
    price: float
    quantity: int
    reorder_level: int
    supplier_id: int | None

    model_config = {
        "from_attributes": True
    }


# Supplier Schemas
class SupplierCreate(BaseModel):
    name: str
    email: EmailStr | None = None
    phone: str | None = None


class SupplierResponse(BaseModel):
    id: int
    name: str
    email: EmailStr | None
    phone: str | None

    model_config = {
        "from_attributes": True
    }


# Stock Movement Schemas
class StockMovementCreate(BaseModel):
    product_id: int
    movement_type: Literal["IN", "OUT"]
    quantity: int


class StockMovementResponse(BaseModel):
    id: int
    product_id: int
    movement_type: str
    quantity: int
    date: datetime

    model_config = {
        "from_attributes": True
    }


class AssistantRequest(BaseModel):
    question: str
    conversation_id : str

class AssistantResponse(BaseModel):
    answer: str

