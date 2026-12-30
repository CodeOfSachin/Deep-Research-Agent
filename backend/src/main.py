"""FastAPI Application Initialization Module or Application Entry Point"""

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware

from src.routers.research import router as research_router

app = FastAPI()

app.add_middleware(
    CORSMiddleware,
    allow_origins=[],  # Specifies which frontend origins are allowed to access the backend
    allow_credentials=True,  # Allows credentials such as cookies and authentication-related browser credentials
    allow_methods=["*"],  # Allows all HTTP methods, such as GET, POST, PUT, DELETE, and PATCH
    allow_headers=["*"]  # Allows all request headers
)

# Register all API endpoint to app
app.include_router(research_router)