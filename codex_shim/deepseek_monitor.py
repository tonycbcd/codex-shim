"""Idle-only DeepSeek supervision; never overlaps an adapter lease."""
import asyncio

from . import deepseek_status as ds


class DeepSeekMonitor:
    async def _monitor_deepseek(self, app):
        async def monitor():
            while True:
                if self._firefox:
                    self._firefox.check()
                    await asyncio.sleep(30)
                    continue
                try:
                    async with self._deepseek_lock:
                        # The active adapter owns BiDi. Never compete with it or stop a live request.
                        if not self._deepseek_users and self._ds.block != ds.RESTRICTED:
                            if self._deepseek_process is None:
                                self._ds.observe(await ds.probe_firefox())
                            elif not await self._deepseek_healthcheck():
                                self._ds.notice("adapter_failed")
                                await self._stop_deepseek_service()
                except Exception:
                    self._ds.observe("unknown")
                await asyncio.sleep(300)
        task = asyncio.create_task(monitor())
        try:
            yield
        finally:
            task.cancel()
            await asyncio.gather(task, return_exceptions=True)
