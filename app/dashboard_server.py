"""대시보드 서버: py -m uvicorn app.dashboard_server:app  (DATA_DIR 필요, 모델 경로는 DASHBOARD_MODEL_DIR로 바꿀 수 있음).

분석 요청은 한 줄에 JSON 하나씩(NDJSON) 흘려 보낸다: 진행 단계 {"step": ...} 여러 줄, 마지막에 {"result": ...} 또는 {"error": ...}.
"""

import json
import os
import queue
import shutil
import tempfile
import threading
from pathlib import Path

from fastapi import FastAPI, UploadFile
from fastapi.responses import FileResponse, StreamingResponse
from fastapi.staticfiles import StaticFiles

from src.track_b.dashboard import InputError, analyze, load_model

STATIC = Path(__file__).parent / "dashboard"
MODEL_DIR = os.environ.get("DASHBOARD_MODEL_DIR") or Path(os.environ["DATA_DIR"]) / "models" / "track_b_v2_continuous"
MODELS, META = load_model(MODEL_DIR)

app = FastAPI()


def stream(path, name, cleanup=None):
    """analyze를 작업 스레드에서 돌리며 진행 단계를 줄 단위로 내보낸다."""
    events = queue.Queue()

    def work():
        try:
            result = analyze(path, MODELS, META, progress=lambda step, **d: events.put(dict(step=step, **d)))
            result = dict(result, file=name)
            events.put(dict(result=result))
        except InputError as e:
            events.put(dict(error=str(e)))
        except Exception:  # 사용자에게는 일반 오류로만 알린다(자세한 내용은 서버 로그)
            import traceback
            traceback.print_exc()
            events.put(dict(error="server"))
        finally:
            events.put(None)
            if cleanup:
                cleanup()

    threading.Thread(target=work, daemon=True).start()

    def lines():
        while (event := events.get()) is not None:
            yield json.dumps(event, ensure_ascii=False) + "\n"

    return StreamingResponse(lines(), media_type="application/x-ndjson")


@app.get("/")
def index():
    return FileResponse(STATIC / "index.html")


@app.post("/analyze")
def analyze_upload(file: UploadFile):
    tmp = tempfile.mkdtemp()
    path = Path(tmp) / "upload.pcap"
    with open(path, "wb") as out:
        while chunk := file.file.read(1 << 20):
            out.write(chunk)
    return stream(path, file.filename, cleanup=lambda: shutil.rmtree(tmp, ignore_errors=True))


app.mount("/", StaticFiles(directory=STATIC), name="static")
