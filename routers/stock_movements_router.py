
from fastapi import APIRouter, Depends, HTTPException
from sqlalchemy.orm import Session

from database.dependencies import get_db
from database.models import Product, StockMovement
from schema import StockMovementCreate, StockMovementResponse
from services.security import get_current_user


router = APIRouter(
    prefix="/stock-movements",
    tags=["Stock Movements"], dependencies=[Depends(get_current_user)]
)


@router.post("/", response_model=StockMovementResponse)
def create_stock_movement(movement: StockMovementCreate, db: Session = Depends(get_db)):
    product = db.query(Product).filter(Product.id == movement.product_id).first()

    if product is None:
        raise HTTPException(status_code=404, detail="Product not found")

    if movement.movement_type == "IN":
        product.quantity += movement.quantity

    elif movement.movement_type == "OUT":
        if product.quantity < movement.quantity:
            raise HTTPException(status_code=400, detail="Insufficient stock")

        product.quantity -= movement.quantity

    new_movement = StockMovement(**movement.model_dump())

    db.add(new_movement)
    db.commit()
    db.refresh(new_movement)

    return new_movement


@router.get("/", response_model=list[StockMovementResponse])
def get_stock_movements(db: Session = Depends(get_db)):
    return db.query(StockMovement).all()


@router.get("/{movement_id}", response_model=StockMovementResponse)
def get_stock_movement(movement_id: int, db: Session = Depends(get_db)):
    movement = db.query(StockMovement).filter(
        StockMovement.id == movement_id
    ).first()

    if movement is None:
        raise HTTPException(status_code=404, detail="Stock movement not found")

    return movement
