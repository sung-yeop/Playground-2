import argparse
import hashlib
import json
import time
from pathlib import Path
import numpy as np
from risorius_rl import RecordingSession, Run
from tritonclient import http

tasks = [
    (
        "Write the word triton in all capital letters. Respond with the word alone.",
        "text_fm",
    ),
    ("Extract the feature vector of the attached synthetic RGB image.", "image_fm"),
]


def infer(client, model, name, datatype, value, output):
    item = http.InferInput(name, value.shape, datatype)
    item.set_data_from_numpy(value)
    return client.infer(model, [item]).as_numpy(output)


def text(client, prompt):
    value = np.array([[prompt.encode()]], dtype=object)
    return infer(client, "text_fm", "prompt", "BYTES", value, "answer")[0, 0].decode().strip()


def execute(client, selected, task):
    if selected == "text_fm":
        return {"answer": text(client, task)}
    pixels = (np.arange(224 * 224 * 3) % 251).astype(np.uint8).reshape(1, 224, 224, 3)
    embedding = infer(client, "image_fm", "pixels", "UINT8", pixels, "embedding")
    if embedding.shape != (1, 384) or not np.isfinite(embedding).all():
        raise ValueError("Unexpected vision embedding")
    return {
        "dimensions": int(embedding.shape[1]),
        "l2_norm": float(np.linalg.norm(embedding)),
        "sha256": hashlib.sha256(embedding.tobytes()).hexdigest(),
    }


def run_tasks(run):
    phase = "eval" if isinstance(run, Run) else "serve"
    records = []
    for task, expected in tasks:
        inputs = {"task": task}
        attributes = {"session_id": run.run_id}
        if isinstance(run, RecordingSession):
            root_call = run.request(
                "swarm.task", model_version=models["text"]["revision"],
                inputs=inputs, attributes=attributes,
            )
        else:
            root_call = run.span("swarm.task", kind="tool", phase="eval",
                                 inputs=inputs, attributes=attributes)
        with root_call as root:
            with run.span(
                "router.select",
                kind="llm",
                phase=phase,
                inputs=task,
                attributes={
                    "model": models["text"]["repo"],
                    "revision": models["text"]["revision"],
                },
            ) as decision:
                selected = text(
                    client,
                    "Classify the following quoted task by modality.\nTask: "
                    + json.dumps(task)
                    + "\nWhich tool is appropriate for this task? Choose text_fm (language) or image_fm (visual features). Reply with the tool name only."
                )
                decision.set_output(selected)
            model = None
            if selected in {"text_fm", "image_fm"}:
                model = models["text" if selected == "text_fm" else "image"]
                with run.span(
                    "executor." + selected,
                    kind="model",
                    phase=phase,
                    inputs=task,
                    attributes={"model": model["repo"], "revision": model["revision"]},
                ) as call:
                    output = execute(client, selected, task)
                    call.set_output(output)
            else:
                output = {"error": "invalid tool selection"}
            correct = selected == expected and (
                output.get("answer") == "TRITON"
                if expected == "text_fm"
                else output.get("l2_norm", 0) > 0
            )
            root.set_output({"selected": selected, "passed": correct, "reward": int(correct), "result": output})
            records.append(
                {
                    "task": task,
                    "root": str(root),
                    "model": model["repo"] if model else None,
                    "revision": model["revision"] if model else None,
                    "reward": int(correct),
                    "selected": selected,
                    "passed": correct,
                    "result": output,
                }
            )
    passed = sum(record["passed"] for record in records)
    evidence = Path("evidence-" + run.run_id + ".json")
    evidence.write_text(json.dumps(records, indent=2))
    run.log_metrics({"tasks": len(tasks), "passed": passed}, step=2, phase="eval")
    if isinstance(run, Run):
        run.upload(evidence, name="pilot-evidence.json")
    print(f"Evidence: {evidence.resolve()}", flush=True)
    if passed != len(tasks):
        raise RuntimeError(f"{passed}/{len(tasks)} tasks passed. See {evidence}")
    if isinstance(run, Run):
        run.finish(metrics={"tasks_passed": passed})
    print("FM_PILOT_PASSED", run.run_id, evidence.name)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--local", action="store_true", help="Record on this host")
    mode.add_argument("--riso-config", type=Path, help="Use the recording settings from YAML")
    args = parser.parse_args()
    models = json.loads(Path("models.json").read_text())
    client = http.InferenceServerClient("127.0.0.1:18400")
    if args.local:
        session = RecordingSession(project="triton-fm-routing", directory="outputs/records",
                                   kind="serving", upload=False)
    elif args.riso_config:
        session = RecordingSession.from_config(args.riso_config, kind="serving")
    else:
        session = Run()
    with session as run:
        if isinstance(run, RecordingSession):
            print(f"Recording directory: {run.directory}", flush=True)
        run_tasks(run)
    if isinstance(session, RecordingSession):
        deadline = time.monotonic() + 10
        while session.status["writer_active"] and time.monotonic() < deadline:
            time.sleep(0.05)
        status = session.status
        if any(status[k] for k in ("writer_active", "pending_operations", "rejected_operations")):
            raise RuntimeError(f"Recording incomplete. Inspect {session.directory}")
        if session.upload:
            print(f"Delivery status: {session.directory / 'delivery-status.json'}")
