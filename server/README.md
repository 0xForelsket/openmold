# OpenMold Headless Simulation & Telemetry Daemon (`openmold-server`)

Decoupled FastAPI + WebSocket server exposing OpenMold's OPMS material catalog,
asynchronous Fill + Pack + Cool + Warp job execution, gate-location advisor,
and live WebSocket telemetry streaming for **OpenMold WebGPU Studio**.

## Running the Daemon

From the repository root (`/home/antigravity/openmold`):

```bash
python3 -m server.daemon --host 127.0.0.1 --port 8765
```

## REST API Endpoints

| Method | Path | Description |
| :--- | :--- | :--- |
| `GET` | `/health` | Health check, loaded OPMS material count, active job count, core status |
| `GET` | `/api/materials` | List OPMS v1 resins loaded from `materials_db/resins/` |
| `GET` | `/api/materials/{material_id}` | Full OPMS v1 JSON payload for a resin |
| `POST` | `/api/jobs` | Submit an async Fill + Pack + Cool + Warp simulation job (`201 Created`) |
| `GET` | `/api/jobs` | List all submitted jobs and current status |
| `GET` | `/api/jobs/{job_id}/status` | Detailed progress, stage (`Fill`/`Pack`/`Cool`/`Warp`), and latest telemetry |
| `GET` | `/api/jobs/{job_id}/results` | Surface mesh, per-node fields (`fill_time_s`, `pressure_MPa`, `temperature_K`, `warpage_xyz_mm`), time-series history, and KPI summary |
| `DELETE` | `/api/jobs/{job_id}` | Cancel and delete a job |
| `POST` | `/api/opt/gate-advisor` | Compute flow-resistance suitability heatmap and optimal single/multi-gate positions |

## WebSocket Telemetry Protocol

Connect to `ws://<host>:<port>/ws/jobs/{job_id}`.

Each telemetry frame is a JSON message:

```json
{
  "type": "telemetry",
  "job_id": "job-a1b2c3d4e5",
  "step": 12,
  "total_steps": 24,
  "stage": "Fill",
  "progress_pct": 50.0,
  "time_s": 1.12,
  "fill_pct": 84.6,
  "injection_pressure_MPa": 54.32,
  "clamp_force_kN": 192.4,
  "max_temp_K": 513.15,
  "surface_fields": {
    "stride": 1,
    "fill_fraction": [1.0, 0.98, "..."],
    "pressure_MPa": [54.3, 49.1, "..."],
    "temperature_K": [513.1, 509.4, "..."],
    "warpage_mag_mm": [0.0, 0.0, "..."]
  }
}
```

When the simulation finishes, a terminal `{"type": "completed", "job_id": "...", "summary": {...}}` frame is sent.
