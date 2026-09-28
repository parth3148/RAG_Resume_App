from fastapi import FastAPI

app = FastAPI(title="RAG Resume App")


@app.get("/")
def read_root():
    return {"message": "RAG Resume App is running."}


@app.get("/health")
def health_check():
    return {"status": "ok"}
