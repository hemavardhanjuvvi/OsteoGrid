# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
"""Film the browser viewer into docs/bone.gif. Needs playwright and Pillow, and WebGL 2 in the browser."""

import functools
import http.server
import io
import threading
from pathlib import Path

from PIL import Image
from playwright.sync_api import sync_playwright

root = Path(__file__).parent.parent
handler = functools.partial(http.server.SimpleHTTPRequestHandler, directory=str(root / "demo"))
server = http.server.ThreadingHTTPServer(("127.0.0.1", 0), handler)
threading.Thread(target=server.serve_forever, daemon=True).start()
with sync_playwright() as p:
    page = p.chromium.launch(args=["--use-gl=angle", "--use-angle=swiftshader", "--enable-unsafe-swiftshader"]).new_page(
        viewport={"width": 760, "height": 1100}, reduced_motion="reduce", color_scheme="light")  # fmt: skip
    page.goto(f"http://127.0.0.1:{server.server_port}/index.html")
    page.wait_for_function("vol && !$('load').textContent.startsWith('Loading')")
    page.add_style_tag(content="#view{width:360px!important}")
    shots = []
    for i in range(72):
        page.evaluate(f"now={min(i * 0.85, 51)}; yaw={-0.75 + 0.012 * i}; draw()")
        shots.append(Image.open(io.BytesIO(page.locator("#view").screenshot())).convert("RGB"))
palette = shots[30].quantize(40)
frames = [s.quantize(palette=palette, dither=Image.Dither.NONE) for s in shots]
frames[0].save(root / "docs/bone.gif", save_all=True, append_images=frames[1:], duration=[110] * 71 + [1800], loop=0, optimize=False)
