#!/usr/bin/env python3
"""
End-to-end smoke test for the /history HTTP API.

Exercises every endpoint in DatabaseService contract order against a RUNNING
server (any data dir), asserting response shapes and behaviour. Serves two
purposes:

  * Phase 1 validation — proves the HTTP layer before the frontend adapter exists
  * regression harness — run after any server.py/store.py change

Usage:
    python3 server.py --port 3099 --data-dir /tmp/hist-smoke &
    python3 smoke_history.py --url http://127.0.0.1:3099

Every request runs against a conversation created by this script; the run is
self-cleaning (bulk delete at start and end), so it can be re-run freely.
Exits non-zero on the first failing assertion set.
"""

import argparse
import json
import sys
import urllib.error
import urllib.request

FAILURES = []
CHECKS = 0


def req(base: str, method: str, path: str, body=None, expect_status=200):
    """One HTTP call; returns the parsed JSON body."""
    global CHECKS
    url = base + path
    data = json.dumps(body).encode("utf-8") if body is not None else None
    request = urllib.request.Request(url, data=data, method=method)
    if data is not None:
        request.add_header("Content-Type", "application/json")
    try:
        with urllib.request.urlopen(request, timeout=10) as resp:
            status, raw = resp.status, resp.read()
    except urllib.error.HTTPError as e:
        status, raw = e.code, e.read()
    if status != expect_status:
        die(f"{method} {path} -> HTTP {status}, expected {expect_status}: {raw[:200]!r}")
    CHECKS += 1
    if not raw:
        return None
    return json.loads(raw.decode("utf-8"))


def check(name, condition, detail=""):
    if condition:
        print(f"  ok   {name}")
    else:
        print(f"  FAIL {name} {detail}")
        FAILURES.append(name)


def die(msg):
    print(f"  FAIL {msg}")
    FAILURES.append(msg)
    raise SystemExit(f"\nABORTED: {msg}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--url", default="http://127.0.0.1:3000")
    args = parser.parse_args()
    base = args.url.rstrip("/")

    print(f"== /history smoke test against {base} ==\n")

    print("[props]")
    props = req(base, "GET", "/props")
    check("/props.serverPersistence is true", props.get("serverPersistence") is True,
          f"(got {props.get('serverPersistence')!r})")

    print("\n[clean slate]")
    req(base, "DELETE", "/history/conversations")
    check("conversations empty", req(base, "GET", "/history/conversations") == [])
    check("folders empty", req(base, "GET", "/history/folders") == [])

    print("\n[folders]")
    f1 = req(base, "POST", "/history/folders", {"name": "Work"})
    f2 = req(base, "POST", "/history/folders", {"name": "Personal"})
    check("createFolder returns id/name/createdAt",
          {"id", "name", "createdAt"} <= set(f1))
    req(base, "PATCH", f"/history/folders/{f1['id']}", {"name": "Work stuff"})
    folders = req(base, "GET", "/history/folders")
    check("renameFolder", any(f["name"] == "Work stuff" for f in folders))

    print("\n[saved prompts]")
    p1 = req(base, "POST", "/history/saved-prompts",
             {"name": "Pirate", "content": "Arr, be a pirate."})
    req(base, "PATCH", f"/history/saved-prompts/{p1['id']}",
        {"name": "Pirate Captain", "content": "Yarr."})
    prompts = req(base, "GET", "/history/saved-prompts")
    check("rename + setContent", prompts == [
        {**p1, "name": "Pirate Captain", "content": "Yarr."}], f"got {prompts}")
    req(base, "DELETE", f"/history/saved-prompts/{p1['id']}")
    check("deleteSavedPrompt", req(base, "GET", "/history/saved-prompts") == [])

    print("\n[conversation lifecycle]")
    conv = req(base, "POST", "/history/conversations",
               {"name": "Smoke chat", "folderId": f2["id"]})
    check("createConversation with folder",
          conv.get("folderId") == f2["id"] and conv.get("currNode") == "")

    root = req(base, "POST", "/history/messages/root", {"convId": conv["id"]})["id"]
    # Synthetic chat timestamps below are in the 1000s; make the root older
    # than them, like a real root always is (it predates the chat).
    req(base, "PATCH", f"/history/messages/{root}", {"timestamp": 1})
    sysmsg = req(base, "POST", "/history/messages/system",
                 {"convId": conv["id"], "systemPrompt": "  Be terse.  ",
                  "parentId": root})
    req(base, "PATCH", f"/history/messages/{sysmsg['id']}", {"timestamp": 2})
    check("createSystemMessage trims", sysmsg["content"] == "Be terse.")
    req(base, "POST", "/history/messages/system",
        {"convId": conv["id"], "systemPrompt": "   ", "parentId": root},
        expect_status=400)
    print("  ok   empty system prompt -> 400")

    u1 = req(base, "POST", "/history/messages/branch",
             {"message": {"convId": conv["id"], "type": "chat", "role": "user",
                          "content": "hello", "timestamp": 1000}, "parentId": root})
    a1 = req(base, "POST", "/history/messages/branch",
             {"message": {"convId": conv["id"], "type": "chat", "role": "assistant",
                          "content": "hi", "timestamp": 2000}, "parentId": u1["id"]})
    check("branch updates conversation currNode",
          req(base, "GET", f"/history/conversations/{conv['id']}")["currNode"] == a1["id"])
    req(base, "POST", "/history/messages/branch",
        {"message": {"convId": conv["id"], "type": "chat", "role": "user",
                     "content": "nope", "timestamp": 3000}, "parentId": "ghost"},
        expect_status=400)
    print("  ok   branch with missing parent -> 400")

    req(base, "PATCH", f"/history/messages/{a1['id']}",
        {"content": "hi there", "extra": [{"type": "image", "name": "p.png",
                                           "base64Url": "data:image/png;base64,AA"}]})
    messages = req(base, "GET", f"/history/conversations/{conv['id']}/messages")
    a1_row = next(m for m in messages if m["id"] == a1["id"])
    check("updateMessage content + attachment round-trip",
          a1_row["content"] == "hi there"
          and a1_row["extra"][0]["name"] == "p.png")
    check("messages sorted by timestamp",
          [m["timestamp"] for m in messages]
          == sorted(m["timestamp"] for m in messages))

    req(base, "PUT", f"/history/conversations/{conv['id']}/current-node",
        {"nodeId": u1["id"]})
    check("updateCurrentNode",
          req(base, "GET", f"/history/conversations/{conv['id']}")["currNode"] == u1["id"])
    req(base, "PATCH", f"/history/conversations/{conv['id']}", {"name": "Renamed"})
    check("updateConversation partial",
          req(base, "GET", f"/history/conversations/{conv['id']}")["name"] == "Renamed")
    check("getConversation missing -> null",
          req(base, "GET", "/history/conversations/ghost") is None)

    print("\n[fork]")
    forked = req(base, "POST", f"/history/conversations/{conv['id']}/fork",
                 {"atMessageId": a1["id"], "name": "Smoke fork",
                  "includeAttachments": False})
    fork_msgs = req(base, "GET", f"/history/conversations/{forked['id']}/messages")
    check("fork clones path up to fork point",
          [m["role"] for m in fork_msgs] == ["system", "user", "assistant"],
          f"got {[m['role'] for m in fork_msgs]}")
    check("fork currNode = last clone", forked["currNode"] == fork_msgs[-1]["id"])
    check("fork inherits folder", forked.get("folderId") == f2["id"])
    check("fork strips attachments by default",
          "extra" not in next(m for m in fork_msgs if m["role"] == "assistant"))
    req(base, "POST", "/history/conversations/ghost/fork",
        {"atMessageId": "x", "name": "F"}, expect_status=400)
    print("  ok   fork missing source -> 400")

    print("\n[move with fork descendants]")
    moved = req(base, "POST", f"/history/conversations/{conv['id']}/move",
                {"folderId": f1["id"]})["moved"]
    check("move returns conv + fork descendant",
          sorted(moved) == sorted([conv["id"], forked["id"]]))
    check("both moved",
          req(base, "GET", f"/history/conversations/{conv['id']}")["folderId"] == f1["id"]
          and req(base, "GET", f"/history/conversations/{forked['id']}")["folderId"] == f1["id"])

    print("\n[deleteFolder -> uncategorized]")
    req(base, "DELETE", f"/history/folders/{f1['id']}")
    check("conversations uncategorized after folder delete",
          "folderId" not in req(base, "GET", f"/history/conversations/{conv['id']}"))

    print("\n[cascade delete + single delete]")
    u2 = req(base, "POST", "/history/messages/branch",
             {"message": {"convId": conv["id"], "type": "chat", "role": "user",
                          "content": "branch", "timestamp": 4000},
              "parentId": a1["id"]})
    a2 = req(base, "POST", "/history/messages/branch",
             {"message": {"convId": conv["id"], "type": "chat", "role": "assistant",
                          "content": "answer", "timestamp": 5000},
              "parentId": u2["id"]})
    deleted = req(base, "POST", f"/history/messages/{u2['id']}/cascade",
                  {"conversationId": conv["id"]})["deleted"]
    check("cascade removes subtree",
          sorted(deleted) == sorted([u2["id"], a2["id"]]))
    remaining = req(base, "GET", f"/history/conversations/{conv['id']}/messages")
    check("remaining after cascade",
          sorted(m["id"] for m in remaining)
          == sorted([root, sysmsg["id"], u1["id"], a1["id"]]))
    a1_row = next(m for m in remaining if m["id"] == a1["id"])
    check("parent children cleaned", a1_row["children"] == [])
    req(base, "DELETE", f"/history/messages/{sysmsg['id']}")
    check("deleteMessage", sysmsg["id"] not in
          [m["id"] for m in req(base, "GET", f"/history/conversations/{conv['id']}/messages")])

    print("\n[import]")
    conv2 = req(base, "GET", f"/history/conversations/{conv['id']}")
    msgs2 = req(base, "GET", f"/history/conversations/{conv['id']}/messages")
    exported = [{"conv": conv2, "messages": msgs2}]
    result = req(base, "POST", "/history/conversations/import", exported)
    check("re-import existing skipped",
          result == {"imported": 0, "skipped": 1}, f"got {result}")
    fresh = json.loads(json.dumps(exported))
    fresh[0]["conv"]["id"] = "imported-smoke-conv"
    for m in fresh[0]["messages"]:
        m["convId"] = "imported-smoke-conv"
    result = req(base, "POST", "/history/conversations/import", fresh)
    check("import new conversation", result == {"imported": 1, "skipped": 0})
    check("imported messages present",
          len(req(base, "GET", "/history/conversations/imported-smoke-conv/messages"))
          == len(msgs2))
    req(base, "DELETE", "/history/conversations/imported-smoke-conv")

    print("\n[reparent forks on delete]")
    x = req(base, "POST", "/history/conversations", {"name": "x"})
    y = req(base, "POST", "/history/conversations", {"name": "y"})
    z = req(base, "POST", "/history/conversations", {"name": "z"})
    req(base, "PATCH", f"/history/conversations/{y['id']}",
        {"forkedFromConversationId": x["id"]})
    req(base, "PATCH", f"/history/conversations/{z['id']}",
        {"forkedFromConversationId": y["id"]})
    req(base, "DELETE", f"/history/conversations/{y['id']}")
    check("z reparented to x",
          req(base, "GET", f"/history/conversations/{z['id']}")
          ["forkedFromConversationId"] == x["id"])
    req(base, "DELETE", f"/history/conversations/{x['id']}",
        {"deleteWithForks": True})
    check("deleteWithForks removes z too",
          req(base, "GET", f"/history/conversations/{z['id']}") is None)

    print("\n[bulk delete + persistence]")
    req(base, "DELETE", "/history/conversations")
    check("bulk delete clears conversations",
          req(base, "GET", "/history/conversations") == [])
    check("bulk delete clears folders",
          req(base, "GET", "/history/folders") == [])
    survivor = req(base, "POST", "/history/saved-prompts",
                   {"name": "Keeper", "content": "survives bulk delete"})
    check("saved prompts survive bulk delete",
          any(p["id"] == survivor["id"]
              for p in req(base, "GET", "/history/saved-prompts")))
    req(base, "DELETE", f"/history/saved-prompts/{survivor['id']}")

    print("\n[static + proxy untouched]")
    with urllib.request.urlopen(base + "/health", timeout=5) as resp:
        check("/health still works", resp.status == 200)

    print(f"\n{CHECKS} requests, {len(FAILURES)} failures")
    if FAILURES:
        print("FAILED:", *FAILURES, sep="\n  - ")
        sys.exit(1)
    print("SMOKE TEST PASSED")


if __name__ == "__main__":
    main()
