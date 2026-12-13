import sys
from playwright.sync_api import sync_playwright
url = sys.argv[1]; out = sys.argv[2]
with sync_playwright() as p:
    b = p.chromium.launch(executable_path="/usr/bin/google-chrome", args=["--no-sandbox"]+["--use-gl=angle", "--use-angle=swiftshader", "--enable-unsafe-swiftshader", "--ignore-gpu-blocklist"])
    pg = b.new_page(viewport={"width": 1500, "height": 900})
    pg.on("console", lambda m: print("console:", m.type, m.text[:200]))
    pg.on("pageerror", lambda e: print("pageerror:", e))
    pg.goto(url)
    pg.wait_for_function("window.__ready===true", timeout=60000)
    pg.wait_for_timeout(1500)
    pg.screenshot(path=out)
    b.close()
