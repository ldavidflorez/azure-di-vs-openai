from contextlib import asynccontextmanager
from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from fastapi.staticfiles import StaticFiles
from fastapi.responses import FileResponse
from app.routers import analyze
from app.services.azure_client import AzureDocumentClient
import os


@asynccontextmanager
async def lifespan(app: FastAPI):
    # Document Intelligence client
    app.state.azure_client = AzureDocumentClient()
    await app.state.azure_client.initialize()

    # Azure OpenAI client (optional; allow missing env for backward compatibility)
    try:
        from app.services.azure_openai_client import AzureOpenAIClient

        app.state.openai_client = AzureOpenAIClient()
        await app.state.openai_client.initialize()
    except ValueError:
        # OpenAI not configured — will return 400 if provider=openai is called
        app.state.openai_client = None

    yield

    await app.state.azure_client.close()
    if app.state.openai_client:
        await app.state.openai_client.close()


app = FastAPI(title="IDP Document Analysis", lifespan=lifespan)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

app.include_router(analyze.router)

static_dir = os.path.join(os.path.dirname(__file__), "..", "static")
app.mount("/static", StaticFiles(directory=static_dir), name="static")


@app.get("/")
async def root():
    return FileResponse(os.path.join(static_dir, "index.html"))


if __name__ == "__main__":
    import uvicorn

    uvicorn.run("main:app", host="0.0.0.0", port=8001)
