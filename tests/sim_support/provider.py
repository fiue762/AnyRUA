"""Scripted input only for the test suite."""

import asyncio


class SimDemoProvider:
    name = "fake:sim-demo"
    supports_images = True
    supports_audio_in = False
    coordinate_space = "pixels"

    def __init__(self, controller):
        self.controller = controller
        self.turn = 0

    async def stream(self, messages, **kwargs):
        # Fixed pointer gestures on test-only images. No object lookup or simulator planner.
        assert kwargs["images"]
        while self.controller.adapter.rtc_status()["queue_depth"]:
            await asyncio.sleep(1 / 30)
        source, destination = {
            "libero": ("471 323", "277 281"),
            "robotwin": ("288 224", "533 412"),
            "robodojo": ("507 203", "727 406"),
        }[self.controller.adapter.benchmark]
        plan = (
            f"click {source}",
            "press g",
            "drag_z 400 300 400 230",
            f"drag {source} {destination}",
            "drag_z 400 230 400 385" if self.controller.adapter.benchmark == "robodojo" else "drag_z 400 230 400 300",
            "press v",
            'done "gesture complete"',
        )
        line = plan[min(self.turn, len(plan) - 1)]
        self.turn += 1
        yield line + "\n"
