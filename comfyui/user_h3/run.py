#!/usr/bin/env python3
"""Submit an API-format workflow to the local ComfyUI and wait for it.

    python user/h3/run.py user/h3/api/motion_transfer.api.json
    python user/h3/build.py --print debug_pose | python user/h3/run.py -
"""
import json
import sys
import time
import urllib.error
import urllib.request
import uuid

BASE = "http://127.0.0.1:8188"


def call(path, payload=None):
    req = urllib.request.Request(BASE + path, data=json.dumps(payload).encode() if payload is not None else None,
                                 headers={"Content-Type": "application/json"})
    try:
        with urllib.request.urlopen(req, timeout=30) as r:
            return json.load(r)
    except urllib.error.HTTPError as e:
        sys.exit(f"HTTP {e.code}: {e.read().decode()[:3000]}")


def main():
    src = sys.argv[1]
    wf = json.load(sys.stdin if src == "-" else open(src))
    pid = call("/prompt", {"prompt": wf, "client_id": str(uuid.uuid4())})["prompt_id"]
    print("queued", pid, flush=True)
    t0 = time.time()
    while True:
        time.sleep(5)
        h = call(f"/history/{pid}").get(pid)
        if not h:
            continue
        st = h.get("status", {})
        if not st.get("completed") and st.get("status_str") != "error":
            continue
        for kind, data in st.get("messages", []):
            if kind == "execution_error":
                print("ERROR in node", data.get("node_id"), data.get("node_type"), ":", data.get("exception_message"))
                print("".join(data.get("traceback", [])[-6:]))
        for nid, out in h.get("outputs", {}).items():
            for key in ("images", "gifs", "video", "videos"):
                files = [f"{f.get('subfolder', '')}/{f.get('filename')}" for f in out.get(key, []) or []]
                if files:
                    more = f" (+{len(files) - 1} more)" if len(files) > 1 else ""
                    print("output", files[0] + more)
        print(f"{st.get('status_str')} after {time.time() - t0:.0f}s")
        sys.exit(0 if st.get("status_str") == "success" else 1)


if __name__ == "__main__":
    main()
