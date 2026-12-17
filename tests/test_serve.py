"""Exercise queue bounds and shutdown without loading the GPU model."""

import asyncio
import json
from pathlib import Path
import signal
import tempfile
import threading
from types import SimpleNamespace
import unittest
from unittest.mock import patch

from serve import serve


class Serving(unittest.IsolatedAsyncioTestCase):
    async def asyncSetUp(self):
        directory = tempfile.TemporaryDirectory(dir="/tmp")
        self.addCleanup(directory.cleanup)
        self.cfg = SimpleNamespace(socket=Path(directory.name) / "test.sock", batch=1, wait_ms=0, max_new=64)
        self.started, self.release, self.closed = asyncio.Event(), threading.Event(), asyncio.Event()

    async def start(self, fail=False):
        loop = asyncio.get_running_loop()
        started, release, closed = self.started, self.release, self.closed

        class Echo:
            def __init__(self, args):
                pass

            def __call__(self, requests):
                loop.call_soon_threadsafe(started.set)
                if not release.wait(timeout=5):
                    raise TimeoutError
                if fail:
                    raise RuntimeError("GPU error")
                return [dict(text=text) for text, limit in requests]

            def close(self):
                loop.call_soon_threadsafe(closed.set)

        with patch.object(loop, "add_signal_handler") as handlers:
            self.server = asyncio.create_task(serve(self.cfg, Echo))
            async with asyncio.timeout(2):
                while handlers.call_count < 2:
                    if self.server.done():
                        await self.server
                    await asyncio.sleep(0)
            self.stop = dict(call.args for call in handlers.call_args_list)[signal.SIGTERM]
        await asyncio.sleep(0)

    async def request(self, text):
        reader, writer = await asyncio.open_unix_connection(str(self.cfg.socket))
        try:
            writer.write(json.dumps(dict(prompt=text)).encode() + b"\n")
            return await asyncio.wait_for(reader.readline(), 2)
        finally:
            writer.close()
            await writer.wait_closed()

    async def test_drain(self):
        await self.start()
        self.assertEqual(json.loads(await self.request(""))["error"], "invalid_request")
        one = asyncio.create_task(self.request("one"))
        await asyncio.wait_for(self.started.wait(), 2)
        waiting = {asyncio.create_task(self.request(text)): text for text in ("two", "three")}
        (busy,), (queued,) = await asyncio.wait(waiting, return_when=asyncio.FIRST_COMPLETED)
        self.assertEqual(json.loads(await busy), {"error": "busy"})
        self.stop()
        self.release.set()
        self.assertEqual(json.loads(await one), {"text": "one"})
        self.assertEqual(json.loads(await queued), {"text": waiting[queued]})
        await asyncio.wait_for(self.server, 2)
        self.assertTrue(self.closed.is_set())
        self.assertFalse(self.cfg.socket.exists())

    async def test_worker_failure(self):
        await self.start(fail=True)
        self.release.set()
        self.assertFalse(await self.request("test"))
        with self.assertRaises(ExceptionGroup) as raised:
            await asyncio.wait_for(self.server, 2)
        self.assertIsInstance(raised.exception.exceptions[0], RuntimeError)
        self.assertTrue(self.closed.is_set())
        self.assertFalse(self.cfg.socket.exists())


if __name__ == "__main__":
    unittest.main()
