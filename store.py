"""
SQLite-backed history store for llama-webui server-side persistence.

This is a faithful port of the browser-side ``DatabaseService`` (Dexie/IndexedDB)
contract, so the frontend can swap storage backends without touching stores or
components. Method names mirror the TypeScript contract 1:1 (camelCase is
deliberate); every method here corresponds to exactly one DatabaseService
method. See server-side.md for the full mapping.

Storage layout (inside --data-dir):
    llama-webui.db          the whole history (single source of truth)
    llama-webui.db-wal/-shm WAL sidecars, present only while the server runs

Thread-safety: ThreadingHTTPServer is thread-per-request, so a single
connection is shared under an RLock (single-user scale, serialized writes are
fine). WAL mode keeps readers fast.

Only the Python standard library is used, matching the rest of this project.
"""

import json
import sqlite3
import threading
import time
import uuid
from contextlib import contextmanager
from pathlib import Path

DB_FILENAME = "llama-webui.db"

SCHEMA = """
CREATE TABLE IF NOT EXISTS conversations (
    id                      TEXT PRIMARY KEY,
    name                    TEXT NOT NULL,
    lastModified            INTEGER NOT NULL,
    currNode                TEXT NOT NULL DEFAULT '',
    folderId                TEXT,
    forkedFromConversationId TEXT,
    mcpServerOverrides      TEXT
);
CREATE INDEX IF NOT EXISTS idx_conversations_last_modified
    ON conversations(lastModified);
CREATE INDEX IF NOT EXISTS idx_conversations_folder
    ON conversations(folderId);
CREATE INDEX IF NOT EXISTS idx_conversations_forked_from
    ON conversations(forkedFromConversationId);

CREATE TABLE IF NOT EXISTS messages (
    id               TEXT PRIMARY KEY,
    convId           TEXT NOT NULL,
    type             TEXT NOT NULL,
    role             TEXT NOT NULL,
    content          TEXT NOT NULL DEFAULT '',
    timestamp        INTEGER NOT NULL,
    parent           TEXT,
    children         TEXT NOT NULL DEFAULT '[]',
    thinking         TEXT,
    reasoningContent TEXT,
    toolCalls        TEXT,
    toolCallId       TEXT,
    extra            TEXT,
    timings          TEXT,
    model            TEXT
);
CREATE INDEX IF NOT EXISTS idx_messages_conv ON messages(convId);

CREATE TABLE IF NOT EXISTS folders (
    id        TEXT PRIMARY KEY,
    name      TEXT NOT NULL,
    createdAt INTEGER NOT NULL
);

CREATE TABLE IF NOT EXISTS saved_prompts (
    id        TEXT PRIMARY KEY,
    name      TEXT NOT NULL,
    content   TEXT NOT NULL,
    createdAt INTEGER NOT NULL
);
"""


class StoreError(Exception):
    """Business-rule violation mirroring a thrown Error in DatabaseService.

    The HTTP layer maps these to 400 responses.
    """


def _now_ms() -> int:
    return int(time.time() * 1000)


def _new_id() -> str:
    return str(uuid.uuid4())


def _dumps(value) -> str:
    return json.dumps(value, ensure_ascii=False)


def _loads(text, default):
    if text is None or text == "":
        return default
    try:
        return json.loads(text)
    except (json.JSONDecodeError, TypeError):
        return default


# Fields stored as JSON TEXT columns (encode/decode on the way in/out).
_MESSAGE_JSON_FIELDS = ("children", "extra", "timings")
# Optional message columns: omitted from API responses when NULL, so the JSON
# shape matches a Dexie record where the key is simply absent (undefined).
_MESSAGE_OPTIONAL_FIELDS = (
    "thinking", "reasoningContent", "toolCalls", "toolCallId",
    "extra", "timings", "model",
)
# Keys accepted by updateMessage(); anything else is ignored.
_MESSAGE_UPDATABLE = (
    "convId", "type", "role", "content", "timestamp", "parent", "children",
    "thinking", "reasoningContent", "toolCalls", "toolCallId", "extra",
    "timings", "model",
)
# Optional conversation columns omitted from responses when NULL.
_CONVERSATION_OPTIONAL_FIELDS = ("folderId", "forkedFromConversationId", "mcpServerOverrides")
# Keys accepted by updateConversation().
_CONVERSATION_UPDATABLE = (
    "name", "currNode", "folderId", "forkedFromConversationId",
    "mcpServerOverrides",
)


def _row_to_message(row: sqlite3.Row) -> dict:
    msg = {
        "id": row["id"],
        "convId": row["convId"],
        "type": row["type"],
        "role": row["role"],
        "content": row["content"],
        "timestamp": row["timestamp"],
        "parent": row["parent"],  # always present, may be None (typed string|null)
        "children": _loads(row["children"], []),
    }
    for field in _MESSAGE_OPTIONAL_FIELDS:
        if field == "children":
            continue
        value = row[field]
        if value is None:
            continue
        if field in _MESSAGE_JSON_FIELDS:
            value = _loads(value, None)
            if value is None:
                continue
        msg[field] = value
    return msg


def _row_to_conversation(row: sqlite3.Row) -> dict:
    conv = {
        "id": row["id"],
        "name": row["name"],
        "lastModified": row["lastModified"],
        "currNode": row["currNode"],
    }
    for field in _CONVERSATION_OPTIONAL_FIELDS:
        value = row[field]
        if value is None:
            continue
        if field == "mcpServerOverrides":
            value = _loads(value, None)
            if value is None:
                continue
        conv[field] = value
    return conv


# ---------------------------------------------------------------------------
# Tree helpers — ports of src/lib/utils/branching.ts, kept algorithm-for-
# algorithm identical so HTTP mode and IndexedDB mode behave the same.
# ---------------------------------------------------------------------------

def _filter_by_leaf_node_id(messages: list, leaf_node_id, include_root: bool) -> list:
    """Port of filterByLeafNodeId(): path from root to leaf_node_id."""
    node_map = {m["id"]: m for m in messages}
    result = []

    start = node_map.get(leaf_node_id)
    if start is None:
        latest = -1
        for m in messages:
            ts = m.get("timestamp") or 0
            if ts > latest:
                start = m
                latest = ts

    current = start
    while current is not None:
        if current.get("type") != "root" or include_root:
            result.append(current)
        if current.get("parent") is None:
            break
        current = node_map.get(current["parent"])

    # System messages first, then by timestamp (stable, like Array.sort).
    result.sort(key=lambda m: (0 if m.get("role") == "system" else 1,
                               m.get("timestamp") or 0))
    return result


def _find_descendant_messages(messages: list, message_id: str) -> list:
    """Port of findDescendantMessages(): BFS over children arrays."""
    node_map = {m["id"]: m for m in messages}
    descendants = []
    queue = [message_id]
    while queue:
        current = node_map.get(queue.pop(0))
        if current:
            for child_id in current.get("children") or []:
                descendants.append(child_id)
                queue.append(child_id)
    return descendants


def _fork_descendants(conversations: list, conv_id: str) -> list:
    """Fork-tree descendants of conv_id, traversal order matching Dexie impl
    (stack via queue.pop()). Returns IDs, excluding conv_id itself."""
    ids = []
    queue = [conv_id]
    while queue:
        current_id = queue.pop()
        for c in conversations:
            if c["forkedFromConversationId"] == current_id:
                ids.append(c["id"])
                queue.append(c["id"])
    return ids


class HistoryStore:
    """Server-side equivalent of the browser DatabaseService (25 methods)."""

    def __init__(self, data_dir: str):
        directory = Path(data_dir).expanduser()
        directory.mkdir(parents=True, exist_ok=True)  # OSError propagates: caller must fail loudly
        self.path = directory / DB_FILENAME
        self._lock = threading.RLock()
        self._db = sqlite3.connect(str(self.path), check_same_thread=False,
                                   isolation_level=None)
        self._db.row_factory = sqlite3.Row
        self._db.execute("PRAGMA journal_mode=WAL")
        self._db.execute("PRAGMA synchronous=NORMAL")
        self._db.execute("PRAGMA foreign_keys=ON")
        self._db.executescript(SCHEMA)

    def close(self):
        with self._lock:
            try:
                self._db.execute("PRAGMA wal_checkpoint(TRUNCATE)")
            except sqlite3.Error:
                pass
            self._db.close()

    @contextmanager
    def _tx(self):
        """Serialized explicit transaction (compound methods only)."""
        with self._lock:
            self._db.execute("BEGIN IMMEDIATE")
            try:
                yield self._db
                self._db.execute("COMMIT")
            except BaseException:
                self._db.execute("ROLLBACK")
                raise

    def _read(self, sql: str, params=()):
        with self._lock:
            return self._db.execute(sql, params).fetchall()

    def _read_one(self, sql: str, params=()):
        with self._lock:
            return self._db.execute(sql, params).fetchone()

    def _write(self, sql: str, params=()):
        with self._lock:
            return self._db.execute(sql, params)

    # ------------------------------------------------------------------
    # Conversations
    # ------------------------------------------------------------------

    def createConversation(self, name: str, folderId=None) -> dict:
        conv = {
            "id": _new_id(),
            "name": name,
            "lastModified": _now_ms(),
            "currNode": "",
            "folderId": folderId or None,
        }
        self._write(
            "INSERT INTO conversations (id, name, lastModified, currNode, folderId) "
            "VALUES (?, ?, ?, ?, ?)",
            (conv["id"], conv["name"], conv["lastModified"], conv["currNode"],
             conv["folderId"]),
        )
        return {k: v for k, v in conv.items() if v is not None}

    def getAllConversations(self) -> list:
        # orderBy('lastModified').reverse() == lastModified DESC, id DESC
        rows = self._read(
            "SELECT * FROM conversations ORDER BY lastModified DESC, id DESC")
        return [_row_to_conversation(r) for r in rows]

    def getConversation(self, conv_id: str):
        row = self._read_one("SELECT * FROM conversations WHERE id = ?", (conv_id,))
        return _row_to_conversation(row) if row else None

    def updateConversation(self, conv_id: str, updates: dict) -> None:
        """Partial update; lastModified is always refreshed (mirrors the
        Dexie impl spreading `lastModified: Date.now()` over the updates)."""
        sets, params = [], []
        for key in _CONVERSATION_UPDATABLE:
            if key in updates:
                value = updates[key]
                if key == "mcpServerOverrides":
                    value = _dumps(value) if value else None
                sets.append(f"{key} = ?")
                params.append(value)
        sets.append("lastModified = ?")
        params.append(_now_ms())
        params.append(conv_id)
        self._write(f"UPDATE conversations SET {', '.join(sets)} WHERE id = ?", params)

    def updateCurrentNode(self, conv_id: str, node_id: str) -> None:
        self.updateConversation(conv_id, {"currNode": node_id})

    def deleteConversation(self, conv_id: str, delete_with_forks: bool = False) -> None:
        with self._tx():
            if delete_with_forks:
                rows = self._read(
                    "SELECT id, forkedFromConversationId FROM conversations")
                convs = [dict(r) for r in rows]
                for fork_id in _fork_descendants(convs, conv_id):
                    self._db.execute("DELETE FROM conversations WHERE id = ?", (fork_id,))
                    self._db.execute("DELETE FROM messages WHERE convId = ?", (fork_id,))
            else:
                row = self._db.execute(
                    "SELECT forkedFromConversationId FROM conversations WHERE id = ?",
                    (conv_id,)).fetchone()
                new_parent = row["forkedFromConversationId"] if row else None
                self._db.execute(
                    "UPDATE conversations SET forkedFromConversationId = ? "
                    "WHERE forkedFromConversationId = ?",
                    (new_parent, conv_id))
            self._db.execute("DELETE FROM conversations WHERE id = ?", (conv_id,))
            self._db.execute("DELETE FROM messages WHERE convId = ?", (conv_id,))

    def deleteAllConversations(self) -> None:
        """Bulk delete equivalent to the store's deleteAll(): all conversations
        and messages, plus all folders. Saved prompts are user assets and are
        never deleted with conversations."""
        with self._tx():
            self._db.execute("DELETE FROM messages")
            self._db.execute("DELETE FROM conversations")
            self._db.execute("DELETE FROM folders")

    def importConversations(self, data: list) -> dict:
        """Import [{conv, messages}]; conversations whose id already exists are
        skipped (mirrors DatabaseService.importConversations)."""
        imported = 0
        skipped = 0
        with self._tx():
            for item in data:
                conv = item.get("conv") or {}
                messages = item.get("messages") or []
                if not conv.get("id"):
                    skipped += 1
                    continue
                existing = self._db.execute(
                    "SELECT 1 FROM conversations WHERE id = ?", (conv["id"],)).fetchone()
                if existing:
                    skipped += 1
                    continue
                self._db.execute(
                    "INSERT INTO conversations (id, name, lastModified, currNode, "
                    "folderId, forkedFromConversationId, mcpServerOverrides) "
                    "VALUES (?, ?, ?, ?, ?, ?, ?)",
                    (conv["id"], conv.get("name", ""),
                     conv.get("lastModified", _now_ms()), conv.get("currNode") or "",
                     conv.get("folderId") or None,
                     conv.get("forkedFromConversationId") or None,
                     _dumps(conv["mcpServerOverrides"]) if conv.get("mcpServerOverrides") else None))
                for msg in messages:
                    if not msg.get("id"):
                        continue
                    self._db.execute(
                        "INSERT OR REPLACE INTO messages (id, convId, type, role, "
                        "content, timestamp, parent, children, thinking, "
                        "reasoningContent, toolCalls, toolCallId, extra, timings, model) "
                        "VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
                        (msg["id"], msg.get("convId", conv["id"]), msg.get("type", ""),
                         msg.get("role", ""), msg.get("content") or "",
                         msg.get("timestamp", _now_ms()), msg.get("parent"),
                         _dumps(msg.get("children") or []), msg.get("thinking"),
                         msg.get("reasoningContent"), msg.get("toolCalls"),
                         msg.get("toolCallId"),
                         _dumps(msg["extra"]) if msg.get("extra") else None,
                         _dumps(msg["timings"]) if msg.get("timings") else None,
                         msg.get("model")))
                imported += 1
        return {"imported": imported, "skipped": skipped}

    def forkConversation(self, source_conv_id: str, at_message_id: str,
                         options: dict) -> dict:
        name = options.get("name", "")
        include_attachments = bool(options.get("includeAttachments", False))
        with self._tx():
            row = self._db.execute(
                "SELECT * FROM conversations WHERE id = ?", (source_conv_id,)).fetchone()
            if row is None:
                raise StoreError(f"Source conversation {source_conv_id} not found")
            source = _row_to_conversation(row)

            msg_rows = self._db.execute(
                "SELECT * FROM messages WHERE convId = ?", (source_conv_id,)).fetchall()
            all_messages = [_row_to_message(r) for r in msg_rows]

            path_messages = _filter_by_leaf_node_id(all_messages, at_message_id, True)
            if not path_messages:
                raise StoreError(f"Could not resolve message path to {at_message_id}")

            id_map = {m["id"]: _new_id() for m in path_messages}
            new_conv_id = _new_id()

            cloned = []
            for msg in path_messages:
                clone = dict(msg)
                clone["id"] = id_map[msg["id"]]
                clone["convId"] = new_conv_id
                clone["parent"] = id_map.get(msg["parent"]) if msg.get("parent") else None
                clone["children"] = [id_map[c] for c in (msg.get("children") or [])
                                     if c in id_map]
                if not include_attachments:
                    clone.pop("extra", None)
                cloned.append(clone)

            new_conv = {
                "id": new_conv_id,
                "name": name,
                "lastModified": _now_ms(),
                "currNode": cloned[-1]["id"],
                "forkedFromConversationId": source_conv_id,
            }
            if source.get("folderId"):
                new_conv["folderId"] = source["folderId"]
            overrides = source.get("mcpServerOverrides")
            if overrides:
                new_conv["mcpServerOverrides"] = [
                    {"serverId": o.get("serverId"), "enabled": o.get("enabled")}
                    for o in overrides]

            self._db.execute(
                "INSERT INTO conversations (id, name, lastModified, currNode, folderId, "
                "forkedFromConversationId, mcpServerOverrides) VALUES (?, ?, ?, ?, ?, ?, ?)",
                (new_conv["id"], new_conv["name"], new_conv["lastModified"],
                 new_conv["currNode"], new_conv.get("folderId"),
                 new_conv["forkedFromConversationId"],
                 _dumps(new_conv["mcpServerOverrides"]) if overrides else None))
            for clone in cloned:
                self._db.execute(
                    "INSERT INTO messages (id, convId, type, role, content, timestamp, "
                    "parent, children, thinking, reasoningContent, toolCalls, "
                    "toolCallId, extra, timings, model) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
                    (clone["id"], new_conv_id, clone.get("type", ""), clone.get("role", ""),
                     clone.get("content") or "", clone.get("timestamp", _now_ms()),
                     clone.get("parent"), _dumps(clone.get("children") or []),
                     clone.get("thinking"), clone.get("reasoningContent"),
                     clone.get("toolCalls"), clone.get("toolCallId"),
                     _dumps(clone["extra"]) if clone.get("extra") else None,
                     _dumps(clone["timings"]) if clone.get("timings") else None,
                     clone.get("model")))
            return new_conv

    def moveConversationToFolder(self, conv_id: str, folder_id) -> list:
        """Move conversation + all fork descendants (stack traversal, matching
        the Dexie impl). lastModified untouched."""
        with self._tx():
            rows = self._db.execute(
                "SELECT id, forkedFromConversationId FROM conversations").fetchall()
            convs = [dict(r) for r in rows]
            if not any(c["id"] == conv_id for c in convs):
                return []
            moved_ids = [conv_id] + _fork_descendants(convs, conv_id)
            placeholders = ",".join("?" * len(moved_ids))
            self._db.execute(
                f"UPDATE conversations SET folderId = ? WHERE id IN ({placeholders})",
                [folder_id or None] + moved_ids)
            return moved_ids

    # ------------------------------------------------------------------
    # Messages
    # ------------------------------------------------------------------

    def createMessageBranch(self, message: dict, parent_id) -> dict:
        if not message.get("convId"):
            raise StoreError("Message is missing convId")
        with self._tx():
            if parent_id is not None:
                parent = self._db.execute(
                    "SELECT id FROM messages WHERE id = ?", (parent_id,)).fetchone()
                if parent is None:
                    raise StoreError(f"Parent message {parent_id} not found")

            new_message = dict(message)
            new_message["id"] = _new_id()
            new_message["parent"] = parent_id
            new_message["toolCalls"] = message.get("toolCalls") or ""
            new_message["children"] = []

            self._db.execute(
                "INSERT INTO messages (id, convId, type, role, content, timestamp, "
                "parent, children, thinking, reasoningContent, toolCalls, "
                "toolCallId, extra, timings, model) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
                (new_message["id"], new_message["convId"],
                 new_message.get("type", ""), new_message.get("role", ""),
                 new_message.get("content") or "",
                 new_message.get("timestamp", _now_ms()), parent_id, "[]",
                 new_message.get("thinking"), new_message.get("reasoningContent"),
                 new_message["toolCalls"], new_message.get("toolCallId"),
                 _dumps(new_message["extra"]) if new_message.get("extra") else None,
                 _dumps(new_message["timings"]) if new_message.get("timings") else None,
                 new_message.get("model")))

            if parent_id is not None:
                self._append_child(parent_id, new_message["id"])

            self.updateConversation(new_message["convId"],
                                    {"currNode": new_message["id"]})
            return self._message_dict(new_message["id"]) or new_message

    def createRootMessage(self, conv_id: str) -> str:
        msg_id = _new_id()
        self._write(
            "INSERT INTO messages (id, convId, type, role, content, timestamp, "
            "parent, children, toolCalls) VALUES (?, ?, 'root', 'system', '', ?, NULL, '[]', '')",
            (msg_id, conv_id, _now_ms()))
        return msg_id

    def createSystemMessage(self, conv_id: str, system_prompt: str,
                            parent_id: str) -> dict:
        trimmed = (system_prompt or "").strip()
        if not trimmed:
            raise StoreError("Cannot create system message with empty content")
        msg_id = _new_id()
        with self._tx():
            self._write(
                "INSERT INTO messages (id, convId, type, role, content, timestamp, "
                "parent, children) VALUES (?, ?, 'system', 'system', ?, ?, ?, '[]')",
                (msg_id, conv_id, trimmed, _now_ms(), parent_id))
            self._append_child(parent_id, msg_id)
        return self._message_dict(msg_id)

    def getConversationMessages(self, conv_id: str) -> list:
        rows = self._read(
            "SELECT * FROM messages WHERE convId = ? ORDER BY timestamp ASC, id ASC",
            (conv_id,))
        return [_row_to_message(r) for r in rows]

    def updateMessage(self, message_id: str, updates: dict) -> None:
        sets, params = [], []
        for key in _MESSAGE_UPDATABLE:
            if key in updates:
                value = updates[key]
                if key in _MESSAGE_JSON_FIELDS and value is not None:
                    value = _dumps(value)
                sets.append(f"{key} = ?")
                params.append(value)
        if not sets:
            return
        params.append(message_id)
        self._write(f"UPDATE messages SET {', '.join(sets)} WHERE id = ?", params)

    def deleteMessage(self, message_id: str) -> None:
        with self._tx():
            row = self._db.execute(
                "SELECT parent FROM messages WHERE id = ?", (message_id,)).fetchone()
            if row is None:
                return
            if row["parent"]:
                self._remove_child(row["parent"], message_id)
            self._db.execute("DELETE FROM messages WHERE id = ?", (message_id,))

    def deleteMessageCascading(self, conversation_id: str, message_id: str) -> list:
        with self._tx():
            rows = self._db.execute(
                "SELECT * FROM messages WHERE convId = ?", (conversation_id,)).fetchall()
            all_messages = [_row_to_message(r) for r in rows]
            descendants = _find_descendant_messages(all_messages, message_id)
            to_delete = [message_id] + descendants

            row = self._db.execute(
                "SELECT parent FROM messages WHERE id = ?", (message_id,)).fetchone()
            if row and row["parent"]:
                self._remove_child(row["parent"], message_id)

            placeholders = ",".join("?" * len(to_delete))
            self._db.execute(
                f"DELETE FROM messages WHERE id IN ({placeholders})", to_delete)
            return to_delete

    # -- message helpers (must run inside _tx when paired with writes) --

    def _append_child(self, parent_id: str, child_id: str) -> None:
        row = self._db.execute(
            "SELECT children FROM messages WHERE id = ?", (parent_id,)).fetchone()
        if row is not None:
            children = _loads(row["children"], [])
            children.append(child_id)
            self._db.execute("UPDATE messages SET children = ? WHERE id = ?",
                             (_dumps(children), parent_id))

    def _remove_child(self, parent_id: str, child_id: str) -> None:
        row = self._db.execute(
            "SELECT children FROM messages WHERE id = ?", (parent_id,)).fetchone()
        if row is not None:
            children = [c for c in _loads(row["children"], []) if c != child_id]
            self._db.execute("UPDATE messages SET children = ? WHERE id = ?",
                             (_dumps(children), parent_id))

    def _message_dict(self, message_id: str):
        row = self._read_one("SELECT * FROM messages WHERE id = ?", (message_id,))
        return _row_to_message(row) if row else None

    # ------------------------------------------------------------------
    # Folders
    # ------------------------------------------------------------------

    def createFolder(self, name: str) -> dict:
        folder = {"id": _new_id(), "name": name, "createdAt": _now_ms()}
        self._write("INSERT INTO folders (id, name, createdAt) VALUES (?, ?, ?)",
                    (folder["id"], folder["name"], folder["createdAt"]))
        return folder

    def getAllFolders(self) -> list:
        rows = self._read("SELECT * FROM folders ORDER BY id")
        return [dict(r) for r in rows]

    def renameFolder(self, folder_id: str, name: str) -> None:
        self._write("UPDATE folders SET name = ? WHERE id = ?", (name, folder_id))

    def deleteFolder(self, folder_id: str) -> None:
        with self._tx():
            self._db.execute(
                "UPDATE conversations SET folderId = NULL WHERE folderId = ?",
                (folder_id,))
            self._db.execute("DELETE FROM folders WHERE id = ?", (folder_id,))

    def deleteAllFolders(self) -> None:
        with self._tx():
            self._db.execute("UPDATE conversations SET folderId = NULL")
            self._db.execute("DELETE FROM folders")

    # ------------------------------------------------------------------
    # Saved prompts
    # ------------------------------------------------------------------

    def createSavedPrompt(self, name: str, content: str) -> dict:
        prompt = {"id": _new_id(), "name": name, "content": content,
                  "createdAt": _now_ms()}
        self._write(
            "INSERT INTO saved_prompts (id, name, content, createdAt) VALUES (?, ?, ?, ?)",
            (prompt["id"], prompt["name"], prompt["content"], prompt["createdAt"]))
        return prompt

    def getAllSavedPrompts(self) -> list:
        rows = self._read("SELECT * FROM saved_prompts ORDER BY id")
        return [dict(r) for r in rows]

    def renameSavedPrompt(self, prompt_id: str, name: str) -> None:
        self._write("UPDATE saved_prompts SET name = ? WHERE id = ?", (name, prompt_id))

    def setSavedPromptContent(self, prompt_id: str, content: str) -> None:
        self._write("UPDATE saved_prompts SET content = ? WHERE id = ?",
                    (content, prompt_id))

    def deleteSavedPrompt(self, prompt_id: str) -> None:
        self._write("DELETE FROM saved_prompts WHERE id = ?", (prompt_id,))
