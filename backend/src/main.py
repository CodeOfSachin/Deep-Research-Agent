from fastapi import FastAPI

from src.routers.research import router as research_router

app = FastAPI()

app.include_router(research_router)

# @app.get("/")
# async def root():
#     return {"message": "Hello World!"}
