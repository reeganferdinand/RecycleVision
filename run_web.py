"""
=========================================
RecycleVision Web Platform Launcher
=========================================
Launches the unified full-stack application:
- React 19 Single Page Application at http://localhost:8000
- FastAPI REST endpoints at http://localhost:8000/api
- Interactive OpenAPI / Swagger docs at http://localhost:8000/docs
=========================================
"""

import sys
from pathlib import Path
import uvicorn

BASE_DIR = Path(__file__).resolve().parent
if str(BASE_DIR) not in sys.path:
    sys.path.insert(0, str(BASE_DIR))

if __name__ == "__main__":
    print("=" * 70)
    print("RECYCLEVISION WEB PLATFORM")
    print("Serving React Single Page Application & FastAPI REST API")
    print("Web Application: http://localhost:8000")
    print("Swagger API Docs: http://localhost:8000/docs")
    print("=" * 70)
    uvicorn.run("backend.main:app", host="0.0.0.0", port=8000, reload=False)

