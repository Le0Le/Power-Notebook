import uvicorn

if __name__ == "__main__":
    uvicorn.run(
        "main:app",
        host="0.0.0.0",
        port=8000,
        reload=True,
        reload_excludes=[
            "*.db*",
            "logs/*",
            "uploads/*",
            "vector_store/*",
            "test/*",
            "*.log"
        ]
    )
