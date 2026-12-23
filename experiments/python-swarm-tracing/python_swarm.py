"""Synthetic three-process trace. Install risorius-rl, langgraph and openai.

Run python python_swarm.py <new-directory> with the installed SDK.
Model calls always use a mock transport. Only --upload enables RISO delivery.
With --upload set RISO_PROJECT and RISO_API_TOKEN. Download each printed run to
<directory>/<role>/download with the CLI, then run again with --replay-downloads.
"""

import argparse
import asyncio
import json
import os
import sys
from pathlib import Path
from typing import TypedDict

import httpx

import risorius_rl as riso


class State(TypedDict, total=False):
    prompt: str
    answers: list[str]


def model_client(role):
    from openai import AsyncAzureOpenAI, AsyncOpenAI

    def reply(request):
        assert not any(name.startswith("x-riso-") for name in request.headers)
        return httpx.Response(
            200,
            json={
                "id": "synthetic-reply",
                "model": "synthetic",
                "object": "chat.completion",
                "created": 1,
                "choices": [
                    {
                        "index": 0,
                        "message": {"role": "assistant", "content": role + " complete"},
                        "finish_reason": "stop",
                    }
                ],
            },
        )

    http = httpx.AsyncClient(transport=httpx.MockTransport(reply), trust_env=False)
    options = dict(api_key="mock-only", http_client=http, max_retries=0)
    if role == "review":
        return AsyncAzureOpenAI(
            azure_endpoint="https://azure.invalid", api_version="2024-10-21", **options
        )
    return AsyncOpenAI(base_url="https://openai.invalid/v1", **options)


async def worker(role):
    packet = json.load(sys.stdin)
    # The parent owns the private subprocess pipes. For services authenticate
    # the peer before accepting context, independently of the headers.
    with riso.receive_message(
        packet["headers"], trusted=True, consumer=role, payload=packet["body"]
    ):
        async with model_client(role) as client:
            result = await client.chat.completions.create(
                model="synthetic", messages=[{"role": "user", "content": packet["body"]}]
            )
        answer = result.choices[0].message.content
        with riso.send_message(answer) as headers:
            print(json.dumps({"headers": headers, "body": answer}), flush=True)


async def dispatch(args, role, body):
    command = [sys.executable, __file__, str(args.directory), "--worker", role]
    if args.upload:
        command.append("--upload")
    process = await asyncio.create_subprocess_exec(
        *command, stdin=asyncio.subprocess.PIPE, stdout=asyncio.subprocess.PIPE
    )
    with riso.send_message(body) as headers:
        process.stdin.write(json.dumps({"headers": headers, "body": body}).encode())
        await process.stdin.drain()
        process.stdin.close()
    output = await process.stdout.read()
    if await process.wait():
        raise RuntimeError("Worker failed")
    packet = json.loads(output)
    with riso.receive_message(
        packet["headers"], trusted=True, consumer="coordinator", payload=packet["body"]
    ):
        return packet["body"]


async def coordinator(args):
    from langgraph.graph import START, StateGraph

    async def parallel(state):
        answers = await asyncio.gather(
            *(dispatch(args, role, state["prompt"]) for role in ("draft", "review"))
        )
        return {"answers": answers}

    graph = StateGraph(State)
    graph.add_node(parallel)
    graph.add_edge(START, "parallel")
    result = await graph.compile().ainvoke({"prompt": "Summarize the synthetic example."})
    assert result["answers"] == ["draft complete", "review complete"]


def verify(paths):
    (trace,) = riso.read_distributed_traces(*paths)
    assert not trace["incomplete"]
    assert len(trace["turns"]) == 5 and len(trace["handoffs"]) == 4
    assert all(edge["status"] == "matched" for edge in trace["handoffs"])
    requests = {
        edge["message_id"] for edge in trace["handoffs"] if "caused_by" not in edge["send"][0]
    }
    replies = {e["send"][0].get("caused_by") for e in trace["handoffs"]} - {None}
    assert len(requests) == 2 and requests == replies
    steps = [step for turn in trace["turns"] for step in turn["steps"]]
    assert len(steps) == 12
    assert {s["attributes"]["distributed_trace_id"] for s in steps} == {trace["trace_id"]}
    assert {
        s["output"]["choices"][0]["message"]["content"] for s in steps if s["kind"] == "llm"
    } == {"draft complete", "review complete"}
    print("Verified one trace across three processes and four deliveries", trace["trace_id"])


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("directory", type=Path)
    parser.add_argument("--worker", choices=("draft", "review"))
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--upload", action="store_true")
    mode.add_argument("--replay-downloads", action="store_true")
    args = parser.parse_args()
    if args.replay_downloads:
        verify([args.directory / role / "download" for role in ("coordinator", "draft", "review")])
        return
    for setting in ("LANGSMITH_TRACING", "LANGCHAIN_TRACING", "LANGCHAIN_TRACING_V2"):
        os.environ[setting] = "false"
    if not args.worker:
        args.directory.mkdir(mode=0o700, parents=True)
    role = args.worker or "coordinator"
    folder = args.directory / role
    folder.mkdir(mode=0o700)
    with riso.init(
        project=os.environ["RISO_PROJECT"] if args.upload else "demo",
        directory=folder,
        upload=args.upload,
        capture_content=True,
    ) as tracer:
        (folder / "id").write_text(tracer.session.run_id)
        if args.worker:
            riso.instrument_openai()
            try:
                asyncio.run(worker(role))
            finally:
                riso.uninstrument_openai()
        else:
            riso.instrument_langchain()
            asyncio.run(coordinator(args))
    if tracer.session.status["rejected_operations"]:
        raise RuntimeError("Local recording incomplete")
    if args.upload and not tracer.session.wait_for_delivery(45):
        raise RuntimeError("Central recording incomplete")
    if not args.worker:
        ids = sorted(args.directory.glob("*/id"))
        if args.upload:
            # Successfully delivered chunks are cleaned from the local spool.
            for path in ids:
                print(path.parent.name, path.read_text(), "download to", path.parent / "download")
        else:
            verify([p.parent / p.read_text() for p in ids])


if __name__ == "__main__":
    main()
