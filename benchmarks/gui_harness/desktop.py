import json
import math
import os
import shutil
import signal
import subprocess
import sys
import tempfile
import time
import urllib.request
from pathlib import Path

from PIL import Image
from websockets.sync.client import connect
from Xlib import XK, X, display
from Xlib.ext import xtest

W, H = 1536, 864


class Desktop:
    def __init__(self, port):
        self.tmp = Path(tempfile.mkdtemp(dir="state")).resolve()
        self.log = (self.tmp / "browser.log").open("ab")
        r, w = os.pipe()
        self.x = subprocess.Popen(
            ["Xvfb", "-displayfd", str(w), "-screen", "0", f"{W}x{H}x24", "-nolisten", "tcp", "-noreset"],
            pass_fds=[w],
            stderr=self.log,
        )
        os.close(w)
        self.name = ":" + os.read(r, 12).decode().strip()
        os.close(r)
        self.env = {**os.environ, "DISPLAY": self.name, "LANG": "en_US.UTF-8"}
        self.d = display.Display(self.name)
        self.root = self.d.screen().root
        url = "http://127.0.0.1:" + str(port) + "/"
        chrome_bin = (
            os.environ.get("ANYRUA_CHROME_BIN")
            or ("./chrome-linux64/chrome" if Path("./chrome-linux64/chrome").exists() else None)
            or shutil.which("google-chrome")
            or shutil.which("chromium")
            or shutil.which("chromium-browser")
            or "./chrome-linux64/chrome"
        )
        self.chrome = subprocess.Popen(
            [
                chrome_bin,
                "--no-sandbox",
                "--disable-infobars",
                "--disable-dev-shm-usage",
                "--disable-gpu",
                "--no-first-run",
                "--no-default-browser-check",
                "--disable-extensions",
                "--disable-sync",
                "--disable-background-networking",
                "--disable-features=Translate,OptimizationHints,MediaRouter",
                "--no-service-autorun",
                "--disable-component-update",
                "--ozone-platform=x11",
                "--test-type",
                "--force-device-scale-factor=1",
                "--remote-debugging-address=127.0.0.1",
                "--remote-debugging-port=0",
                "--user-data-dir=" + str(self.tmp),
                "--kiosk",
                "--window-position=0,0",
                f"--window-size={W},{H}",
                "--app=" + url,
            ],
            stdin=subprocess.DEVNULL,
            stdout=self.log,
            stderr=self.log,
            env=self.env,
        )
        self.ws = None
        self.encoder = None
        for _i in range(350):
            try:
                debug = (self.tmp / "DevToolsActivePort").read_text().splitlines()[0]
                pages = json.load(urllib.request.urlopen(f"http://127.0.0.1:{debug}/json/list", timeout=2))
                page = next(p for p in pages if p.get("url", "").startswith(url))
                self.ws = connect(
                    page["webSocketDebuggerUrl"], proxy=None, compression=None, close_timeout=1
                )
                break
            except Exception:
                time.sleep(0.06)
        if not self.ws:
            raise RuntimeError("Chrome startup " + str(self.tmp))
        for _i in range(300):
            if self.read('document.querySelector("#head-img.loaded")!=null'):
                break
            time.sleep(0.1)
        else:
            raise RuntimeError("not loaded")
        self.events = []
        self.clock = time.monotonic()
        time.sleep(0.55)
        self.layout = self.read(
            """(()=>{
                let o={};
                for(let el of document.querySelectorAll('button,#head-img,#left-wrist-img,#right-wrist-img,#srl-input,#prompt,#tcp,#pipeline,#provider,#head-overlay')){
                    const r=el.getBoundingClientRect();
                    if(r.width&&r.height){
                        const key=el.dataset.arm||(el.dataset.scale?'scale_'+el.dataset.scale:el.id);
                        if(key)o[key]=[r.x,r.y,r.width,r.height];
                    }
                }
                for(const [key,id] of [['head','head-img'],['left_wrist','left-wrist-img'],['right_wrist','right-wrist-img']]){
                    const a=document.getElementById(id);
                    if(a&&a.width&&a.height&&o[id]){
                        const [x,y,w,h]=o[id],s=Math.min(w/a.width,h/a.height);
                        o[key]=[x+(w-a.width*s)/2,y+(h-a.height*s)/2,a.width*s,a.height*s];
                    }
                }
                o.viewport=[innerWidth,innerHeight,outerWidth,outerHeight,screenX,screenY,document.documentElement.scrollHeight];
                return o;
            })()"""
        )
        print("UI", self.layout["viewport"], self.layout["head"], flush=True)
        self.capture().save(self.tmp / "initial.jpg", quality=90)

    def read(self, expr):
        self.ws.send(
            json.dumps(
                {"id": 1, "method": "Runtime.evaluate", "params": dict(expression=expr, returnByValue=True)}
            )
        )
        while True:
            p = json.loads(self.ws.recv(timeout=12))
            if p.get("id") == 1:
                return p["result"]["result"].get("value")

    def text(self, id):
        if id not in [
            "tcp",
            "prompt",
            "pipeline",
            "left-open",
            "right-open",
            "provider",
            "skydive-bubble",
            "status",
            "srl-input",
            "error",
        ]:
            raise ValueError(id)
        if id == "error":
            return self.read("(()=>{let e=document.getElementById('error');return e?e.innerText.trim():''})()")
        return self.read(
            "(()=>{let e=document.getElementById('"
            + id
            + "');return e&&e.getBoundingClientRect().width?(e.value||e.innerText):''})()"
        )

    def capture(self):
        r = self.root.get_image(0, 0, W, H, X.ZPixmap, 0xFFFFFFFF)
        return Image.frombytes("RGB", (W, H), r.data, "raw", "BGRX")

    def begin(self, path):
        self.encoder = subprocess.Popen(
            [
                "ffmpeg",
                "-nostdin",
                "-v",
                "error",
                "-y",
                "-f",
                "x11grab",
                "-draw_mouse",
                "1",
                "-framerate",
                "20",
                "-video_size",
                f"{W}x{H}",
                "-i",
                self.name + ".0+0,0",
                "-an",
                "-vf",
                "format=yuv420p",
                "-c:v",
                "libx264",
                "-preset",
                "veryfast",
                "-threads",
                "3",
                "-crf",
                "16",
                "-maxrate",
                "9000k",
                "-bufsize",
                "14000k",
                "-g",
                "60",
                "-movflags",
                "+faststart",
                str(path),
            ],
            env=self.env,
            stdin=subprocess.DEVNULL,
            stderr=self.log,
        )
        self.clock = time.monotonic()
        time.sleep(0.55)
        if self.encoder.poll() is not None:
            raise RuntimeError("ffmpeg")

    def end(self):
        if self.encoder:
            self.encoder.send_signal(signal.SIGINT)
            result = self.encoder.wait(timeout=30)
            self.encoder = None
            if result not in (0, 255):
                raise RuntimeError("recorder " + str(result))

    def close(self):
        self.end()
        if self.ws:
            self.ws.close()
        self.chrome.terminate()
        try:
            self.chrome.wait(timeout=5)
        except subprocess.TimeoutExpired:
            self.chrome.kill()
        self.d.close()
        self.x.terminate()
        self.x.wait(timeout=5)
        self.log.close()
        shutil.rmtree(self.tmp, ignore_errors=True)

    def event(self, kind, *args):
        self.events.append([round(time.monotonic() - self.clock, 3), kind, *args])

    def key(self, k, down):
        xtest.fake_input(
            self.d, X.KeyPress if down else X.KeyRelease, self.d.keysym_to_keycode(XK.string_to_keysym(k))
        )
        self.d.sync()
        self.event("down" if down else "up", k)

    def tap(self, k):
        self.key(k, True)
        time.sleep(0.016)
        self.key(k, False)

    def move(self, x, y, seconds=0.28):
        pos = self.root.query_pointer()
        n = max(1, round(seconds * 60))
        start = time.monotonic()
        xi, yi = round(x), round(y)
        for i in range(1, n + 1):
            t = (1 - math.cos(math.pi * i / n)) * 0.5
            xi = round(pos.root_x + (x - pos.root_x) * t)
            yi = round(pos.root_y + (y - pos.root_y) * t)
            xtest.fake_input(self.d, X.MotionNotify, x=xi, y=yi)
            self.d.flush()
            self.event("pointer", xi, yi)
            time.sleep(max(0, start + i * seconds / n - time.monotonic()))
        self.d.sync()
        self.event("move", xi, yi)

    def button(self, down):
        xtest.fake_input(self.d, X.ButtonPress if down else X.ButtonRelease, 1)
        self.d.sync()
        p = self.root.query_pointer()
        self.event("press" if down else "release", p.root_x, p.root_y)

    def click(self, x, y):
        self.move(x, y)
        time.sleep(0.03)
        self.button(True)
        time.sleep(0.08)
        self.button(False)

    def control(self, name):
        x, y, w, h = self.layout[name]
        self.click(x + w * 0.5, y + h * 0.5)
        self.event("button", name)

    def drag(self, src, dst, z=False):
        self.move(*src)
        time.sleep(0.03)
        if z:
            self.key("Shift_L", True)
        self.button(True)
        time.sleep(0.05)
        self.move(*dst, seconds=0.45)
        time.sleep(0.05)
        self.button(False)
        if z:
            self.key("Shift_L", False)
        self.event("drag_z" if z else "drag_xy", list(src), list(dst))


if __name__ == "__main__":
    host = json.load(open("state/" + sys.argv[1] + ".ready"))
    b = Desktop(host["port"])
    try:
        print("controls", b.layout, flush=True)
        print(b.text("provider"), b.text("prompt"), b.text("tcp"), flush=True)
        b.capture().save("state/" + sys.argv[1] + ".jpg", quality=89)
        b.begin("state/" + sys.argv[1] + ".mp4")
        b.move(210, 180, 0.75)
        time.sleep(0.3)
        b.end()
    finally:
        b.close()
