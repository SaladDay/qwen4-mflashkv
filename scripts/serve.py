"""One persistent Qwen4 replica, reached through a private Unix socket."""

import argparse
import asyncio
from concurrent.futures import ThreadPoolExecutor
from contextlib import suppress
import json
import os
from pathlib import Path
import signal
import socket


class Replica:
    """One owner for CUDA, the model, the request pool and the storage queue."""

    def __init__(self, args):
        from prompt_batch import chat_frame
        from text_generation import load

        self.args = args
        self.runner, self.tok, self.ctrl = load(args, args.batch, list(range(1, args.batch + 1)))
        self.before, self.after = chat_frame(self.tok, "")

    def __call__(self, requests):
        import torch
        from bench_fullcard_sglang import prefill_batch
        from text_generation import generate

        replies = [{"error": "context_length_exceeded"} for _ in requests]
        rows, prompts, limits = [], [], []
        for i, (text, limit) in enumerate(requests):
            body = self.tok.encode(text, add_special_tokens=False, allow_special_tokens=False)
            ids = self.before + body + self.after
            if len(ids) <= self.args.context:
                rows.append(i)
                prompts.append(ids)
                limits.append(limit)
        if not rows:
            return replies

        with torch.inference_mode():
            size, n, cap = len(rows), max(map(len, prompts)), max(limits)
            first, batch, *_ = prefill_batch(self.runner, self.ctrl, prompts, size, n, self.args.chunk, cap)
            if self.ctrl:
                self.ctrl.reset_stats()
            bounds = torch.tensor(limits, device=first.device)
            tokens = generate(self.runner, batch, first, cap, bounds)
            sequences = torch.stack(tokens, 1).tolist()
            reads = self.ctrl.get_stats()["misses"] if self.ctrl else 0
            print("BATCH", size, n, len(tokens), reads, torch.cuda.memory_allocated(), flush=True)
        for i, ids, seq, limit in zip(rows, prompts, sequences, limits, strict=True):
            end = next((j for j, t in enumerate(seq[:limit]) if t in (248044, 248046)), limit)
            replies[i] = dict(
                text=self.tok.decode(seq[:end], skip_special_tokens=True),
                finish_reason="stop" if end < limit else "length",
                prompt_tokens=len(ids),
                completion_tokens=end,
                batch_size=size,
            )
        return replies

    def close(self):
        if self.ctrl:
            self.ctrl.close()


def parse(line, maximum):
    req = json.loads(line.decode("utf-8"))
    if not isinstance(req, dict) or req.keys() - {"prompt", "max_tokens"}:
        raise ValueError
    text, cap = req.get("prompt"), req.get("max_tokens", maximum)
    if not isinstance(text, str) or not text.strip() or type(cap) is not int or not 1 <= cap <= maximum:
        raise ValueError
    text.encode("utf-8")  # Reject lone surrogates before the tokenizer sees them.
    return text, cap


async def serve(args, factory=Replica):
    loop = asyncio.get_running_loop()
    pending = asyncio.Queue()
    active = set()

    async def handle(reader, writer):
        try:
            try:
                line = await asyncio.wait_for(reader.readline(), 15)
                request = parse(line, args.max_new)
            except (ValueError, RecursionError, TimeoutError):
                reply = {"error": "invalid_request"}
            else:
                if not server.is_serving():
                    reply = {"error": "shutting_down"}
                else:
                    answer = loop.create_future()
                    pending.put_nowait((request, answer))
                    reply = await answer
            writer.write(json.dumps(reply, ensure_ascii=False).encode() + b"\n")
            await asyncio.wait_for(writer.drain(), 15)
        except (OSError, TimeoutError):
            pass
        finally:
            writer.close()

    def accept(reader, writer):
        if len(active) >= 2 * args.batch:
            writer.write(b'{"error":"busy"}\n')
            writer.close()
            return
        task = group.create_task(handle(reader, writer))
        active.add(task)
        task.add_done_callback(active.discard)

    def stop():
        server.close()
        pending.put_nowait(None)

    directory = args.socket.parent.stat()
    if directory.st_mode & 0o077:
        raise ValueError("Use a private directory (mode 0700) for the socket")
    with ThreadPoolExecutor(1) as gpu, socket.socket(socket.AF_UNIX) as sock:
        sock.bind(str(args.socket))  # Never replace a live socket or a stale file.
        bound = args.socket.lstat()
        try:
            if os.getuid() == 0:
                os.chown(args.socket, directory.st_uid, -1, follow_symlinks=False)
            model = await loop.run_in_executor(gpu, factory, args)
            try:
                server = await asyncio.start_unix_server(accept, sock=sock, limit=8 << 20, start_serving=False)
                for sig in (signal.SIGINT, signal.SIGTERM):
                    loop.add_signal_handler(sig, stop)
                async with server, asyncio.TaskGroup() as group:
                    await server.start_serving()
                    print("READY", args.socket, flush=True)
                    while (item := await pending.get()) is not None:
                        batch = [item]
                        if args.batch > 1 and pending.empty():
                            await asyncio.sleep(args.wait_ms / 1000)
                        while len(batch) < args.batch and not pending.empty():
                            item = pending.get_nowait()
                            if item is None:
                                pending.put_nowait(None)
                                break
                            batch.append(item)
                        requests, answers = zip(*batch)
                        results = await loop.run_in_executor(gpu, model, requests)
                        for answer, result in zip(answers, results, strict=True):
                            answer.set_result(result)
            finally:
                await loop.run_in_executor(gpu, model.close)
        finally:
            with suppress(FileNotFoundError):
                if os.path.samestat(bound, args.socket.lstat()):
                    args.socket.unlink()


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--socket", type=Path, default=Path("/work/qwen4.sock"))
    p.add_argument("--mode", choices=("hbm", "offload_m0_v2", "offload_m3_v2"), required=True)
    p.add_argument("--adaptation")
    p.add_argument("--fp8-linear", required=True)
    p.add_argument("--batch", type=int, default=4)
    p.add_argument("--context", type=int, default=65536)
    p.add_argument("--chunk", type=int, default=8192)
    p.add_argument("--max-new", type=int, default=512)
    p.add_argument("--hbm-slots", type=int, default=196608)
    p.add_argument("--wait-ms", type=int, default=5)
    p.add_argument("--ssd-ngram", action="store_true",
                   help="Put the entire N-gram table after KV on the scratch partition (19.07 GiB extra)")
    p.add_argument("--bonus", type=float, choices=(0, 0.075, 0.15), default=0.0,
                   help="Extra weight for resident pages during SSD prefetch")
    p.set_defaults(early_index=None, fraction=0.94)
    config = p.parse_args()
    if config.mode != "offload_m3_v2" and (config.ssd_ngram or config.bonus):
        p.error("--ssd-ngram and the residency bonus require offload_m3_v2")
    if not 0 <= config.wait_ms <= 1000 or not 1 <= config.batch <= 128:
        p.error("Expected a 0–1000 ms coalescing delay and 1–128 rows")
    asyncio.run(serve(config))
