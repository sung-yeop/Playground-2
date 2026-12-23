# Python 스웜의 요청과 답변을 하나의 Trace로 읽기

[python_swarm.py](python_swarm.py)는 LangGraph 조정자가 같은 질문을 두 Python 프로세스에 보내고 답변을 모으는 예제다. 두 요청의 내용이 같아도 SDK가 만든 메시지 ID로 각 답변의 출처를 구분할 수 있다.

```text
                       ┌─ draft  ─ OpenAI 클라이언트 ───────┐
조정자 ─ parallel 노드 ─┤                                  ├─ 조정자
                       └─ review ─ Azure OpenAI 클라이언트 ─┘
```

프로세스 사이에서 JSON을 표준 입력과 출력으로 주고받는다. 두 모델 클라이언트는 `httpx.MockTransport`로 고정 응답을 받는다. 기본 실행에는 모델 API 키, GPU, RISO 계정이 필요 없다.

## 코드 읽는 순서

1. [main](python_swarm.py#L130)에서 프로세스마다 한 번 기록을 시작한다. 조정자는 `instrument_langchain()`으로 그래프와 노드를, 작업자는 `instrument_openai()`로 모델 호출을 기록한다.
2. [coordinator](python_swarm.py#L95)의 `asyncio.gather`가 두 작업을 동시에 시작한다.
3. [dispatch](python_swarm.py#L74)는 각 작업자를 별도 프로세스로 띄운다. `send_message`가 생성한 헤더를 본문과 함께 보내고, 답변을 받을 때 `receive_message`로 연결한다.
4. [worker](python_swarm.py#L58)는 요청을 처리하는 범위 안에서 [모델을 호출](python_swarm.py#L27)하고 답변을 보낸다. 이 범위 안에서 답변을 보내야 답변의 `caused_by`에 원래 요청의 `message_id`가 남는다.
5. [verify](python_swarm.py#L111)는 세 프로세스의 기록을 다시 읽어 Trace 1개, 로컬 실행 단위 5개, 송수신 쌍 4개, 실행 단계 12개와 두 모델 응답을 검사한다.

조정자에서 그래프 실행 1개와 답변 수신 2개가 기록된다. 두 작업자도 각각 요청 수신 1개를 기록하므로 로컬 실행 단위가 총 5개다.

## 로컬 실행

Python 3.12와 `risorius-rl` 0.20.0 후보 휠로 검증했다. 이 예제에는 휠이 포함되지 않는다. 0.19.1에는 분산 추적 API가 없으므로 0.20.0 공개 전에는 별도로 받은 휠 경로를 사용한다.

```bash
cd experiments/python-swarm-tracing
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt /path/to/risorius_rl-0.20.0-py3-none-any.whl
python python_swarm.py outputs/demo
```

성공하면 `Verified one trace across three processes and four deliveries`와 Trace ID가 출력된다. 기존 결과를 보존하기 위해 재실행 시 새 디렉터리 이름을 지정한다. 검증에 `assert`를 사용하므로 Python 최적화 옵션은 끈다.

### 누가 어떤 요청에 답했는지 보기

같은 폴더에서 실행하면 요청 ID와 각 답변의 원래 요청 ID를 대조할 수 있다.

```python
from pathlib import Path
import risorius_rl as riso

root = Path("outputs/demo")
paths = [p.parent / p.read_text() for p in root.glob("*/id")]
trace, = riso.read_distributed_traces(*paths)
for link in trace["handoffs"]:
    sender = link["send"][0]
    receiver = link["receive"][0]
    print(link["message_id"], "to", receiver["consumer"],
          "reply to", sender.get("caused_by"), link["status"])
```

## 실제 서비스에 연결할 때

- 공통 발행 함수와 수신 핸들러에서 추적 헤더를 메시지 메타데이터로 전달한다. 예제의 `trusted=True`는 부모가 직접 생성한 프로세스의 전용 파이프에만 적용한다. 원격 서비스에서는 발신자 인증 결과를 사용한다.
- 이 예제는 합성 데이터만 다루므로 `capture_content=True`를 사용한다. 실제 입력과 출력은 수집 가능 범위를 확인한 뒤 켠다. 모델 공급자에게 내부 추적 헤더를 보내지 않는다.
- 중앙 전송을 검증하려면 승인된 프로젝트의 `RISO_PROJECT`와 `RISO_API_TOKEN`을 환경 변수로 설정하고 `python python_swarm.py outputs/central --upload`를 실행한다. 모델 응답은 이때도 모의 응답이다.
- 업로드가 끝나면 로컬 전송 파일이 정리된다. 조회 권한으로 CLI에 로그인한 뒤 각 역할의 실행 ID를 사용해 아래처럼 내려받는다.

```bash
for role in coordinator draft review; do
  folder="outputs/central/$role"
  riso download "$(cat "$folder/id")" --project "$RISO_PROJECT" --output "$folder/download" || break
done
python python_swarm.py outputs/central --replay-downloads
```
