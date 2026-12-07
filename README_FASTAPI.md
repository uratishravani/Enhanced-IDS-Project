# Enhanced IDS — FastAPI version

The Flask REST API has been converted to FastAPI. The trained model, encoder,
normalization arrays, MVO-selected feature indices, prediction threshold,
preprocessing steps, and SHAP calculation are retained.

## API endpoints

- `GET /` — backend health check
- `POST /predict` — returns the Attack/Normal prediction
- `POST /explain` — returns the prediction and top 10 SHAP feature contributions
- `GET /docs` — interactive FastAPI / Swagger API documentation

## Run locally

1. Open a terminal in the project root.
2. Install backend dependencies:

   ```bash
   cd backend
   pip install -r requirements.txt
   ```

3. Start the API:

   ```bash
   uvicorn app:app --host 0.0.0.0 --port 8000
   ```

   Keep this terminal running. The first start loads the model and preprocessing files.

4. Open another terminal, start the frontend:

   ```bash
   cd frontend
   npm install
   npm run dev
   ```

5. Open the Vite URL shown in the terminal (usually `http://localhost:5173`).
   The frontend calls the API at `http://127.0.0.1:8000`.

6. To check the API documentation, open `http://127.0.0.1:8000/docs`.

## Run with Docker

From the project root:

```bash
docker compose up --build
```

- Frontend: `http://localhost:5173`
- FastAPI backend: `http://localhost:8000`
- API documentation: `http://localhost:8000/docs`

To stop the containers, press `Ctrl+C`, then run `docker compose down`.

## Notes

- The frontend still uses the existing `/predict` and `/explain` routes.
- The API accepts the same JSON fields as the original Flask backend.
- Input preprocessing and model inference have been kept intact.
- The SHAP endpoint calculates an explanation for the submitted input.
- This package has been code-converted, but a full runtime test still requires
  installing dependencies and running it in your project environment.
