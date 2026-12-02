"""Captures the HTTP requests openai-python (3.60) sends for images.generate / images.edit,
as the fixture of the server tests: `python -I openai_capture.py openai_requests.json`."""
import base64, io, json, sys, zlib, struct
import httpx2 as httpx, openai

def png(w, h, rgb):
    raw = b"".join(b"\x00" + bytes(rgb) * w for _ in range(h))
    def chunk(t, d):
        return struct.pack(">I", len(d)) + t + d + struct.pack(">I", zlib.crc32(t + d) & 0xffffffff)
    return b"\x89PNG\r\n\x1a\n" + chunk(b"IHDR", struct.pack(">IIBBBBB", w, h, 8, 2, 0, 0, 0)) + chunk(b"IDAT", zlib.compress(raw)) + chunk(b"IEND", b"")

captured = []
def handler(req: httpx.Request):
    captured.append({"method": req.method, "path": req.url.path,
                     "content_type": req.headers["content-type"],
                     "authorization": req.headers.get("authorization"),
                     "body_b64": base64.b64encode(req.read()).decode()})
    return httpx.Response(200, json={"created": 0, "data": [{"b64_json": ""}]})

client = openai.OpenAI(api_key="sk-test", base_url="http://localhost/v1",
                       http_client=httpx.Client(transport=httpx.MockTransport(handler)))
client.images.generate(prompt="a fox", model="quality", n=2, size="64x48", response_format="b64_json",
                       extra_body={"seed": 5, "steps": 3})
client.images.edit(image=("a.png", png(32, 32, [255, 0, 0]), "image/png"), prompt="one", size="64x48")
client.images.edit(image=[("a.png", png(32, 32, [255, 0, 0]), "image/png"),
                          ("b.png", png(16, 16, [0, 0, 255]), "image/png")],
                   prompt="two", n=1, size="64x48", response_format="url",
                   extra_body={"image_mode": "init", "strength": "0.5"})
json.dump(captured, open(sys.argv[1], "w"), indent=1)
for c in captured:
    print(c["path"], c["content_type"])
    body = base64.b64decode(c["body_b64"])
    print([l for l in body.split(b"\r\n") if l.startswith(b"Content-Disposition")] if b"Content-Disposition" in body else body)
