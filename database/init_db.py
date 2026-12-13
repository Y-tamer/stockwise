from database.database import Base, engine
from database import models


Base.metadata.create_all(bind=engine)

print("Database tables created successfully!")
