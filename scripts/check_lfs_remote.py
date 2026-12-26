"""Check that the LFS objects of committed files exist on the LFS remote (standard library only).

usage: python3 scripts/check_lfs_remote.py PATH [PATH ...]

Reads the pointers from git (HEAD:<path>), not from the working tree, and asks the batch API of the
endpoint in .lfsconfig for a download action per object. Exit 0: all present; 1: some object is missing;
2: nothing could be checked (bad path, no pointer, request failed). Credentials are taken from
`git credential fill` only if the server demands them; they stay in memory and are never printed.
"""
import base64
import json
import os
import re
import subprocess
import sys
import urllib.error
import urllib.parse
import urllib.request

POINTER = re.compile(rb"\Aversion https://git-lfs\.github\.com/spec/v1\noid sha256:([0-9a-f]{64})\nsize (\d+)\n\Z")
BATCH = 100
MEDIA = "application/vnd.git-lfs+json"


def git(root, *args, data=None):
    return subprocess.run(["git", "-C", root, *args], input=data, stdout=subprocess.PIPE, check=True).stdout


def read_pointers(root, paths):
    """{path: (oid, size)} for every LFS pointer at HEAD under `paths`, and the given paths with none."""
    pointers, empty = {}, []
    for path in paths:
        rel = os.path.relpath(os.path.abspath(path), root)
        names = [n for n in git(root, "ls-tree", "-r", "-z", "--name-only", "HEAD", "--", rel).split(b"\0") if n]
        out = git(root, "cat-file", "--batch", data=b"".join(b"HEAD:" + n + b"\n" for n in names))
        pos, found = 0, 0
        for name in names:
            end = out.index(b"\n", pos)
            size = int(out[pos:end].split()[2])
            match = POINTER.match(out[end + 1:end + 1 + size])
            pos = end + size + 2
            if match:
                pointers[name.decode()] = (match.group(1).decode(), int(match.group(2)))
                found += 1
        if not found:
            empty.append(path)
    return pointers, empty


def credential_header(root, url):
    parts = urllib.parse.urlsplit(url)
    query = f"protocol={parts.scheme}\nhost={parts.netloc}\npath={parts.path.lstrip('/')}\n\n"
    env = dict(os.environ, GIT_TERMINAL_PROMPT="0")
    out = subprocess.run(["git", "-C", root, "credential", "fill"], input=query.encode(), env=env,
                         stdout=subprocess.PIPE, stderr=subprocess.DEVNULL, check=True).stdout.decode()
    got = dict(line.split("=", 1) for line in out.splitlines() if "=" in line)
    token = base64.b64encode(f"{got['username']}:{got['password']}".encode()).decode()
    return f"Basic {token}"


def remote_present(root, endpoint, objects):
    """Set of oids for which the remote offers a download action. `objects` is {oid: size}."""
    url = endpoint.rstrip("/") + "/objects/batch"
    headers = {"Accept": MEDIA, "Content-Type": MEDIA, "User-Agent": "check-lfs-remote"}
    items = [{"oid": o, "size": s} for o, s in sorted(objects.items())]
    present = set()
    for start in range(0, len(items), BATCH):
        body = json.dumps({"operation": "download", "transfers": ["basic"], "hash_algo": "sha256",
                           "objects": items[start:start + BATCH]}).encode()
        for attempt in range(2):
            try:
                with urllib.request.urlopen(urllib.request.Request(url, body, headers), timeout=60) as reply:
                    answer = json.load(reply)
                break
            except urllib.error.HTTPError as error:
                if error.code not in (401, 403) or attempt:
                    raise
                headers["Authorization"] = credential_header(root, url)
        for obj in answer["objects"]:
            if "download" in obj.get("actions", {}) and "error" not in obj:
                present.add(obj["oid"])
            elif obj.get("error", {}).get("code", 404) != 404:
                raise RuntimeError(f"batch API error {obj['error'].get('code')} for {obj['oid']}")
    return present


def main(paths):
    if not paths:
        print(__doc__, file=sys.stderr)
        return 2
    try:
        root = git(".", "rev-parse", "--show-toplevel").decode().strip()
        endpoint = git(root, "config", "-f", ".lfsconfig", "remote.origin.lfsurl").decode().strip()
        pointers, empty = read_pointers(root, paths)
        present = remote_present(root, endpoint, dict(pointers.values()))
    except (subprocess.CalledProcessError, OSError, KeyError, ValueError, RuntimeError) as error:
        print(f"check failed: {error}", file=sys.stderr)
        return 2
    missing = 0
    for path, (oid, _) in sorted(pointers.items()):
        state = "present" if oid in present else "missing"
        missing += state == "missing"
        print(f"{state} {oid} {path}")
    for path in empty:
        print(f"no LFS pointer at HEAD: {path}", file=sys.stderr)
    missing_json = sum(1 for p, (o, _) in pointers.items() if p.endswith(".json") and o not in present)
    print(f"total {len(pointers)}: present {len(pointers) - missing}, missing {missing} (result JSON {missing_json})")
    if missing:
        return 1
    return 2 if empty else 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
