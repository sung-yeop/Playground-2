"""Run independent proposer/critic teams against one shared research question."""

import argparse
from concurrent.futures import ThreadPoolExecutor
import json
from pathlib import Path
import time
from uuid import uuid4

import numpy as np
from risorius_rl import RecordingSession
from tritonclient import http


APPROACHES = (
    "Reduce the question to a precise intermediate claim.",
    "Check a known special case and the gap to the general case.",
    "Look for a counterexample to a tempting shortcut.",
    "Identify necessary assumptions and test one of them.",
)


def generate_text(client, prompt):
    value = np.array([[prompt.encode("utf-8")]], dtype=object)
    item = http.InferInput("prompt", value.shape, "BYTES")
    item.set_data_from_numpy(value)
    result = client.infer("text_fm", [item]).as_numpy("answer")
    return result[0, 0].decode("utf-8").strip()


def investigate(index, args, directory, recording, version):
    team = f"{directory.name}-{index:05d}"
    approach = APPROACHES[index % len(APPROACHES)]
    draft = ""
    critique = ""
    # Each worker owns its HTTP client. Triton's synchronous HTTP client is thread-local.
    with http.InferenceServerClient("127.0.0.1:18400") as client, (
        directory / f"team-{index:05d}.jsonl"
    ).open("x", encoding="utf-8") as log:
        for turn in range(1, args.rounds + 1):
            inputs = {"question": args.question, "approach": approach, "round": turn,
                      "previous_draft": draft, "previous_critique": critique}
            with recording.request("research.round", model_version=version, inputs=inputs,
                                   attributes={"session_id": team}) as root:
                for role in ("proposer", "critic"):
                    if role == "proposer":
                        prompt = (
                            f"Research question: {args.question}\nStrategy: {approach}\n"
                            f"Previous draft: {draft}\nPrevious critique: {critique}\n"
                            "Give one concrete mathematical step and identify its unproved assumptions. "
                            "Revise any error identified by the critic."
                        )
                    else:
                        prompt = (
                            f"Research question: {args.question}\nProposed step: {draft}\n"
                            "Check this step. Identify a precise gap, counterexample, or condition "
                            "to verify next. Distinguish established results from speculation."
                        )
                    with recording.span(role, kind="llm", inputs={"prompt": prompt},
                                        attributes={"model_version": version}) as call:
                        answer = generate_text(client, prompt)
                        call.set_output({"answer": answer})
                    if role == "proposer":
                        draft = answer
                    else:
                        critique = answer
                    log.write(json.dumps({"team": team, "round": turn, "role": role,
                                          "model_version": version, "prompt": prompt,
                                          "answer": answer, "span_id": str(call),
                                          "root_span_id": str(root)}, ensure_ascii=False) + "\n")
                    log.flush()
                root.set_output({"draft": draft, "critique": critique, "verification": "unverified"})


def main():
    parser = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
        epilog="Run from this directory with server.py running. Read each team's conversation "
               "in outputs/swarms/<run>/team-*.jsonl. SDK recording follows riso.yaml.",
    )
    parser.add_argument("--question", required=True, help="Research question shared by all teams")
    parser.add_argument("--teams", type=int, default=4, help="Number of independent teams")
    parser.add_argument("--parallel", type=int, default=2, help="Maximum teams running concurrently")
    parser.add_argument("--rounds", type=int, default=2, help="Proposer/critic rounds per team")
    parser.add_argument("--riso-config", type=Path, help="Override the SDK's riso.yaml path")
    args = parser.parse_args()
    if not args.question.strip() or min(args.teams, args.rounds, args.parallel) < 1:
        parser.error("Provide a nonempty question and positive counts")
    if args.parallel > 32:
        parser.error("Use at most 32 concurrent teams per recording session (two active spans per team)")

    model = json.loads(Path("models.json").read_text())["text"]
    version = f"{model['repo']}@{model['revision']}"
    with http.InferenceServerClient("127.0.0.1:18400") as client:
        if not client.is_model_ready("text_fm"):
            raise RuntimeError("Start server.py and wait for text_fm to become ready")
    directory = Path("outputs/swarms") / uuid4().hex
    directory.mkdir(parents=True)
    if args.riso_config:
        session = RecordingSession.from_config(args.riso_config, kind="serving")
    else:
        session = RecordingSession.from_config(kind="serving")
    print(f"Team logs: {directory}\nSDK records: {session.directory}", flush=True)
    if session.directory is None:
        raise RuntimeError("Recording session could not start")
    with session, ThreadPoolExecutor(max_workers=min(args.parallel, args.teams)) as pool:
        # Submit only one group per worker; memory use stays bounded as team count grows.
        def worker(offset):
            for index in range(offset, args.teams, args.parallel):
                investigate(index, args, directory, session, version)

        list(pool.map(worker, range(min(args.parallel, args.teams))))
    deadline = time.monotonic() + 10
    while session.status["writer_active"] and time.monotonic() < deadline:
        time.sleep(0.05)
    if any(session.status[key] for key in ("writer_active", "pending_operations", "rejected_operations")):
        raise RuntimeError(f"Incomplete SDK recording: inspect {session.directory}")
    print(f"Completed {args.teams} teams, {args.teams * args.rounds * 2} model calls")
    if session.upload:
        print(f"Delivery status: {session.directory / 'delivery-status.json'}")


if __name__ == "__main__":
    main()
