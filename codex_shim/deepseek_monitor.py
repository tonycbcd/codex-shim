"""Idle-only DeepSeek supervision; never overlaps an adapter lease."""
import asyncio

from . import deepseek_status as ds


class DeepSeekMonitor:
    async def _probe_deepseek(self, *, restore=True):
        if not self._firefox:
            return await ds.probe_firefox()
        if not restore and not self._firefox.running:
            return "offline"
        if not await self._firefox.ensure():
            return "offline"
        connection = self._firefox.connection()
        state = await ds.probe_firefox(connection)
        if restore and state == "missing" and self._firefox.can_restore():
            state = await ds.probe_firefox(connection, restore=True)
        if state in ("absent", "present"):
            self._firefox.backoff = 5
        return state

    async def _monitor_deepseek(self, app):
        async def monitor():
            while True:
                try:
                    async with self._deepseek_lock:
                        # The active adapter owns BiDi. Never compete with it or stop a live request.
                        if not self._deepseek_users and self._ds.block != ds.RESTRICTED:
                            if self._deepseek_process is None:
                                self._ds.observe(await self._probe_deepseek())
                            elif not await self._deepseek_healthcheck():
                                self._ds.notice("adapter_failed")
                                await self._stop_deepseek_service()
                except Exception:
                    self._ds.observe("unknown")
                if self._firefox and self._ds.block != ds.RESTRICTED:
                    await self._firefox.wait_for_check(self._ds.block)
                else:
                    await asyncio.sleep(300)
        task = asyncio.create_task(monitor())
        try:
            yield
        finally:
            task.cancel()
            await asyncio.gather(task, return_exceptions=True)
