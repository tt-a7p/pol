"""Entry point:  uvicorn main:app --host 0.0.0.0 --port $PORT"""
from pm_web import make_app

app = make_app()
