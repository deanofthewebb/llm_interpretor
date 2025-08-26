install:
	pip install -e .[dev]

test:
	pytest -q

lint:
	ruff check src

run-ui:
	streamlit run ui/streamlit_app.py

api:
	uvicorn llm_interpretor.api.server:app --reload --port 8000
