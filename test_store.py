#!/usr/bin/env python3
"""
Contract tests for store.HistoryStore.

One test per DatabaseService method (plus edge cases for the transactional
tree operations). Mirrors the behaviour of the browser-side Dexie
implementation — see server-side.md for the 1:1 mapping.

Run with:  python3 -m unittest test_store -v
"""

import shutil
import tempfile
import unittest
from pathlib import Path

from store import HistoryStore, StoreError


class StoreTestCase(unittest.TestCase):
    def setUp(self):
        self.tmpdir = tempfile.mkdtemp(prefix="llama-webui-test-")
        self.store = HistoryStore(self.tmpdir)

    def tearDown(self):
        self.store.close()
        shutil.rmtree(self.tmpdir, ignore_errors=True)

    # -- helpers ------------------------------------------------------

    def new_conversation(self, name="Test chat", folder_id=None):
        return self.store.createConversation(name, folder_id)

    def seed_chat(self, conv=None):
        """Create a conversation with root -> user -> assistant, plus a second
        user branch off the assistant. Returns (conv, ids dict)."""
        conv = conv or self.new_conversation()
        root = self.store.createRootMessage(conv["id"])
        # Real roots predate the chat; make that true so timestamp ordering
        # (getConversationMessages) matches real-world shape.
        self.store.updateMessage(root, {"timestamp": 500})
        user1 = self.store.createMessageBranch(
            {"convId": conv["id"], "type": "chat", "role": "user",
             "content": "hello", "timestamp": 1000}, root)
        asst1 = self.store.createMessageBranch(
            {"convId": conv["id"], "type": "chat", "role": "assistant",
             "content": "hi there", "timestamp": 2000}, user1["id"])
        user2 = self.store.createMessageBranch(
            {"convId": conv["id"], "type": "chat", "role": "user",
             "content": "branch question", "timestamp": 3000}, asst1["id"])
        return conv, {"root": root, "user1": user1["id"],
                      "asst1": asst1["id"], "user2": user2["id"]}


class TestConversations(StoreTestCase):
    def test_createConversation(self):
        conv = self.store.createConversation("My chat")
        self.assertIsInstance(conv["id"], str)
        self.assertEqual(conv["name"], "My chat")
        self.assertEqual(conv["currNode"], "")
        self.assertIsInstance(conv["lastModified"], int)
        # Optional fields must be absent (undefined parity with Dexie records)
        self.assertNotIn("folderId", conv)
        self.assertNotIn("forkedFromConversationId", conv)

    def test_createConversation_withFolder(self):
        folder = self.store.createFolder("Work")
        conv = self.store.createConversation("Work chat", folder["id"])
        self.assertEqual(conv["folderId"], folder["id"])

    def test_getAllConversations_ordering(self):
        a = self.new_conversation("a")
        b = self.new_conversation("b")
        c = self.new_conversation("c")
        # Force deterministic lastModified values; c and a tie, b is newest.
        self.store._write("UPDATE conversations SET lastModified = 100 WHERE id = ?", (a["id"],))
        self.store._write("UPDATE conversations SET lastModified = 300 WHERE id = ?", (b["id"],))
        self.store._write("UPDATE conversations SET lastModified = 100 WHERE id = ?", (c["id"],))
        order = [c_["id"] for c_ in self.store.getAllConversations()]
        # lastModified DESC, id DESC tiebreak (Dexie reverse cursor)
        self.assertEqual(order, [b["id"], max(a["id"], c["id"], key=lambda s: s),
                                 min(a["id"], c["id"], key=lambda s: s)])

    def test_getConversation(self):
        conv = self.new_conversation()
        self.assertEqual(self.store.getConversation(conv["id"])["name"], "Test chat")
        self.assertIsNone(self.store.getConversation("nope"))

    def test_updateConversation_partial_and_touches_lastModified(self):
        conv = self.new_conversation("Old name")
        original = conv["lastModified"]
        self.store._write("UPDATE conversations SET lastModified = 1 WHERE id = ?",
                          (conv["id"],))
        self.store.updateConversation(conv["id"], {"name": "New name"})
        updated = self.store.getConversation(conv["id"])
        self.assertEqual(updated["name"], "New name")
        self.assertEqual(updated["currNode"], "")  # untouched
        self.assertGreater(updated["lastModified"], 1)  # always refreshed
        del original

    def test_updateConversation_mcpOverrides_roundtrip(self):
        conv = self.new_conversation()
        overrides = [{"serverId": "s1", "enabled": True}]
        self.store.updateConversation(conv["id"], {"mcpServerOverrides": overrides})
        got = self.store.getConversation(conv["id"])
        self.assertEqual(got["mcpServerOverrides"], overrides)

    def test_updateCurrentNode(self):
        conv, ids = self.seed_chat()
        self.store._write("UPDATE conversations SET lastModified = 1 WHERE id = ?",
                          (conv["id"],))
        self.store.updateCurrentNode(conv["id"], ids["user1"])
        conv = self.store.getConversation(conv["id"])
        self.assertEqual(conv["currNode"], ids["user1"])
        self.assertGreater(conv["lastModified"], 1)

    def test_deleteConversation_reparents_forks(self):
        parent = self.new_conversation("parent")
        child = self.store.createConversation("child")
        grandchild = self.store.createConversation("grandchild")
        self.store._write("UPDATE conversations SET forkedFromConversationId = ? WHERE id = ?",
                          (parent["id"], child["id"]))
        self.store._write("UPDATE conversations SET forkedFromConversationId = ? WHERE id = ?",
                          (child["id"], grandchild["id"]))
        self.store.deleteConversation(child["id"])
        # Grandchild reparented to deleted child's parent
        self.assertEqual(self.store.getConversation(grandchild["id"])["forkedFromConversationId"],
                         parent["id"])
        self.assertIsNone(self.store.getConversation(child["id"]))
        self.assertIsNotNone(self.store.getConversation(parent["id"]))

    def test_deleteConversation_deletes_messages(self):
        conv, _ = self.seed_chat()
        self.store.deleteConversation(conv["id"])
        self.assertEqual(self.store.getConversationMessages(conv["id"]), [])

    def test_deleteConversation_withForks(self):
        parent, ids = self.seed_chat()
        child = self.store.createConversation("fork of parent")
        self.store._write("UPDATE conversations SET forkedFromConversationId = ? WHERE id = ?",
                          (parent["id"], child["id"]))
        grandchild = self.store.createConversation("fork of fork")
        self.store._write("UPDATE conversations SET forkedFromConversationId = ? WHERE id = ?",
                          (child["id"], grandchild["id"]))
        self.store.deleteConversation(parent["id"], delete_with_forks=True)
        self.assertIsNone(self.store.getConversation(parent["id"]))
        self.assertIsNone(self.store.getConversation(child["id"]))
        self.assertIsNone(self.store.getConversation(grandchild["id"]))

    def test_deleteAllConversations(self):
        conv, _ = self.seed_chat()
        folder = self.store.createFolder("Work")
        prompt = self.store.createSavedPrompt("Persona", "You are X")
        self.store.deleteAllConversations()
        self.assertEqual(self.store.getAllConversations(), [])
        self.assertEqual(self.store.getAllFolders(), [])
        self.assertEqual(self.store.getConversationMessages(conv["id"]), [])
        # Saved prompts are user assets — never deleted with conversations
        self.assertEqual([p["id"] for p in self.store.getAllSavedPrompts()],
                         [prompt["id"]])
        del folder

    def test_importConversations_skip_duplicates(self):
        conv, _ = self.seed_chat()
        messages = self.store.getConversationMessages(conv["id"])
        payload = [{"conv": conv, "messages": messages}]
        self.store.deleteConversation(conv["id"])  # simulate fresh server

        result = self.store.importConversations(payload)
        self.assertEqual(result, {"imported": 1, "skipped": 0})

        result = self.store.importConversations(payload)
        self.assertEqual(result, {"imported": 0, "skipped": 1})
        # Original preserved, not overwritten
        self.assertEqual(self.store.getConversation(conv["id"])["lastModified"],
                         conv["lastModified"])

    def test_importConversations_preserves_fields(self):
        folder = self.store.createFolder("Imported folder")
        conv = {"id": "conv-fixed-id", "name": "From browser", "lastModified": 42,
                "currNode": "msg-a", "folderId": folder["id"],
                "forkedFromConversationId": "gone"}
        msg = {"id": "msg-a", "convId": "conv-fixed-id", "type": "chat",
               "role": "user", "content": "old message", "timestamp": 7,
               "parent": None, "children": [], "toolCalls": "",
               "extra": [{"type": "image", "name": "p.png", "base64Url": "data:,"}],
               "timings": {"predicted_ms": 5}, "model": "gemma"}
        result = self.store.importConversations([{"conv": conv, "messages": [msg]}])
        self.assertEqual(result, {"imported": 1, "skipped": 0})
        got_conv = self.store.getConversation("conv-fixed-id")
        self.assertEqual(got_conv["lastModified"], 42)
        self.assertEqual(got_conv["folderId"], folder["id"])
        got_msg = self.store.getConversationMessages("conv-fixed-id")[0]
        self.assertEqual(got_msg["extra"], msg["extra"])
        self.assertEqual(got_msg["timings"], msg["timings"])
        self.assertEqual(got_msg["model"], "gemma")

    def test_forkConversation(self):
        conv, ids = self.seed_chat()
        self.store.updateMessage(ids["asst1"], {"extra": [
            {"type": "image", "name": "p.png", "base64Url": "data:img"}]})
        new_conv = self.store.forkConversation(
            conv["id"], ids["asst1"], {"name": "Fork", "includeAttachments": False})

        self.assertEqual(new_conv["name"], "Fork")
        self.assertEqual(new_conv["forkedFromConversationId"], conv["id"])
        self.assertNotIn("folderId", new_conv)

        forked = self.store.getConversationMessages(new_conv["id"])
        # root + user1 + asst1 (path up to and including the fork point)
        self.assertEqual([m["role"] for m in forked], ["system", "user", "assistant"])
        self.assertEqual(new_conv["currNode"], forked[-1]["id"])
        # All ids remapped, parents/children consistent
        self.assertNotIn(ids["asst1"], [m["id"] for m in forked])
        for m in forked:
            if m["parent"]:
                self.assertIn(m["parent"], [f["id"] for f in forked])
        # Attachments stripped by default
        asst = next(m for m in forked if m["role"] == "assistant")
        self.assertNotIn("extra", asst)
        # Source untouched
        self.assertEqual(len(self.store.getConversationMessages(conv["id"])), 4)

    def test_forkConversation_withAttachments_and_folder(self):
        folder = self.store.createFolder("Work")
        conv, ids = self.seed_chat(self.new_conversation("Folder chat", folder["id"]))
        self.store.updateMessage(ids["user2"], {"extra": [
            {"type": "text", "name": "a.txt", "content": "hi"}]})
        new_conv = self.store.forkConversation(
            conv["id"], ids["user2"], {"name": "F", "includeAttachments": True})
        self.assertEqual(new_conv["folderId"], folder["id"])
        forked = self.store.getConversationMessages(new_conv["id"])
        last = forked[-1]
        self.assertEqual(last["extra"], [{"type": "text", "name": "a.txt", "content": "hi"}])

    def test_forkConversation_missing_source_raises(self):
        with self.assertRaises(StoreError):
            self.store.forkConversation("nope", "nope2", {"name": "F"})

    def test_moveConversationToFolder_moves_fork_tree(self):
        folder = self.store.createFolder("Work")
        parent, _ = self.seed_chat()
        child = self.store.createConversation("fork")
        self.store._write("UPDATE conversations SET forkedFromConversationId = ? WHERE id = ?",
                          (parent["id"], child["id"]))
        untouched = self.new_conversation("other")
        before = self.store.getConversation(parent["id"])["lastModified"]

        moved = self.store.moveConversationToFolder(parent["id"], folder["id"])
        self.assertEqual(sorted(moved), sorted([parent["id"], child["id"]]))
        self.assertEqual(self.store.getConversation(parent["id"])["folderId"], folder["id"])
        self.assertEqual(self.store.getConversation(child["id"])["folderId"], folder["id"])
        self.assertNotIn("folderId", self.store.getConversation(untouched["id"]))
        # Ordering preserved: lastModified untouched
        self.assertEqual(self.store.getConversation(parent["id"])["lastModified"], before)

        moved = self.store.moveConversationToFolder(parent["id"], None)
        self.assertNotIn("folderId", self.store.getConversation(parent["id"]))
        self.assertNotIn("folderId", self.store.getConversation(child["id"]))
        self.assertEqual(self.store.moveConversationToFolder("ghost", folder["id"]), [])


class TestFolders(StoreTestCase):
    def test_folder_crud(self):
        folder = self.store.createFolder("Work")
        self.assertEqual(self.store.getAllFolders(), [folder])
        self.store.renameFolder(folder["id"], "Work stuff")
        self.assertEqual(self.store.getAllFolders()[0]["name"], "Work stuff")
        self.store.renameFolder("ghost", "no-op")  # silent no-op like Dexie

    def test_deleteFolder_moves_chats_to_uncategorized(self):
        folder = self.store.createFolder("Work")
        other = self.store.createFolder("Other")
        conv = self.new_conversation("Work chat", folder["id"])
        conv2 = self.new_conversation("Other chat", other["id"])

        self.store.deleteFolder(folder["id"])
        self.assertNotIn("folderId", self.store.getConversation(conv["id"]))
        self.assertEqual(self.store.getConversation(conv2["id"])["folderId"], other["id"])
        self.assertEqual([f["id"] for f in self.store.getAllFolders()], [other["id"]])

    def test_deleteAllFolders(self):
        f1 = self.store.createFolder("A")
        f2 = self.store.createFolder("B")
        self.new_conversation("c1", f1["id"])
        self.new_conversation("c2", f2["id"])
        self.store.deleteAllFolders()
        self.assertEqual(self.store.getAllFolders(), [])
        for conv in self.store.getAllConversations():
            self.assertNotIn("folderId", conv)


class TestSavedPrompts(StoreTestCase):
    def test_saved_prompt_crud(self):
        p = self.store.createSavedPrompt("Pirate", "Arr, be a pirate.")
        self.assertEqual(self.store.getAllSavedPrompts(), [p])
        self.store.renameSavedPrompt(p["id"], "Pirate Captain")
        self.store.setSavedPromptContent(p["id"], "Yarr.")
        got = self.store.getAllSavedPrompts()[0]
        self.assertEqual(got["name"], "Pirate Captain")
        self.assertEqual(got["content"], "Yarr.")
        self.store.deleteSavedPrompt(p["id"])
        self.assertEqual(self.store.getAllSavedPrompts(), [])
        # Silent no-ops on missing ids
        self.store.renameSavedPrompt("ghost", "x")
        self.store.setSavedPromptContent("ghost", "x")
        self.store.deleteSavedPrompt("ghost")


class TestMessages(StoreTestCase):
    def test_createRootMessage(self):
        conv = self.new_conversation()
        root_id = self.store.createRootMessage(conv["id"])
        msgs = self.store.getConversationMessages(conv["id"])
        self.assertEqual(len(msgs), 1)
        self.assertEqual(msgs[0]["id"], root_id)
        self.assertEqual(msgs[0]["type"], "root")
        self.assertEqual(msgs[0]["role"], "system")
        self.assertIsNone(msgs[0]["parent"])

    def test_createMessageBranch_null_parent(self):
        conv = self.new_conversation()
        msg = self.store.createMessageBranch(
            {"convId": conv["id"], "type": "chat", "role": "user",
             "content": "hi", "timestamp": 10}, None)
        self.assertIsNone(msg["parent"])
        self.assertEqual(msg["children"], [])
        self.assertEqual(msg["toolCalls"], "")  # ?? '' default
        self.assertEqual(self.store.getConversation(conv["id"])["currNode"], msg["id"])

    def test_createMessageBranch_updates_parent_children_and_currNode(self):
        conv, ids = self.seed_chat()
        parent = next(m for m in self.store.getConversationMessages(conv["id"])
                      if m["id"] == ids["asst1"])
        self.assertIn(ids["user2"], parent["children"])
        conv_row = self.store.getConversation(conv["id"])
        self.assertEqual(conv_row["currNode"], ids["user2"])

    def test_createMessageBranch_missing_parent_raises(self):
        conv = self.new_conversation()
        with self.assertRaises(StoreError):
            self.store.createMessageBranch(
                {"convId": conv["id"], "type": "chat", "role": "user",
                 "content": "hi", "timestamp": 1}, "ghost")

    def test_createSystemMessage(self):
        conv = self.new_conversation()
        root = self.store.createRootMessage(conv["id"])
        msg = self.store.createSystemMessage(conv["id"], "  Be terse.  ", root)
        self.assertEqual(msg["content"], "Be terse.")  # trimmed
        self.assertEqual(msg["role"], "system")
        self.assertEqual(msg["type"], "system")
        root_row = next(m for m in self.store.getConversationMessages(conv["id"])
                        if m["id"] == root)
        self.assertEqual(root_row["children"], [msg["id"]])
        # createSystemMessage leaves toolCalls absent (unlike createMessageBranch)
        self.assertNotIn("toolCalls", msg)

    def test_createSystemMessage_empty_raises(self):
        conv = self.new_conversation()
        root = self.store.createRootMessage(conv["id"])
        with self.assertRaises(StoreError):
            self.store.createSystemMessage(conv["id"], "   ", root)

    def test_getConversationMessages_ordering(self):
        conv, ids = self.seed_chat()
        msgs = self.store.getConversationMessages(conv["id"])
        self.assertEqual([m["timestamp"] for m in msgs],
                         sorted(m["timestamp"] for m in msgs))
        self.assertEqual(msgs[0]["type"], "root")

    def test_updateMessage_partial(self):
        conv, ids = self.seed_chat()
        self.store.updateMessage(ids["asst1"], {"content": "edited"})
        asst = next(m for m in self.store.getConversationMessages(conv["id"])
                    if m["id"] == ids["asst1"])
        self.assertEqual(asst["content"], "edited")
        self.assertEqual(asst["timestamp"], 2000)  # untouched
        self.assertIn(ids["user2"], asst["children"])  # untouched
        # children serialized as JSON array
        self.store.updateMessage(ids["asst1"], {"children": []})
        asst = next(m for m in self.store.getConversationMessages(conv["id"])
                    if m["id"] == ids["asst1"])
        self.assertEqual(asst["children"], [])
        # Missing id: silent no-op
        self.store.updateMessage("ghost", {"content": "x"})

    def test_deleteMessage_removes_from_parent(self):
        conv, ids = self.seed_chat()
        self.store.deleteMessage(ids["user2"])
        asst = next(m for m in self.store.getConversationMessages(conv["id"])
                    if m["id"] == ids["asst1"])
        self.assertEqual(asst["children"], [])
        self.assertIsNone(next((m for m in self.store.getConversationMessages(conv["id"])
                                if m["id"] == ids["user2"]), None))
        self.store.deleteMessage("ghost")  # silent no-op

    def test_deleteMessageCascading(self):
        conv, ids = self.seed_chat()
        # Extend the user2 branch: assistant reply + follow-up
        asst2 = self.store.createMessageBranch(
            {"convId": conv["id"], "type": "chat", "role": "assistant",
             "content": "answer", "timestamp": 4000}, ids["user2"])
        user3 = self.store.createMessageBranch(
            {"convId": conv["id"], "type": "chat", "role": "user",
             "content": "and then", "timestamp": 5000}, asst2["id"])

        deleted = self.store.deleteMessageCascading(conv["id"], ids["user2"])
        self.assertEqual(sorted(deleted), sorted([ids["user2"], asst2["id"], user3["id"]]))
        remaining = {m["id"] for m in self.store.getConversationMessages(conv["id"])}
        self.assertEqual(remaining, {ids["root"], ids["user1"], ids["asst1"]})
        asst = next(m for m in self.store.getConversationMessages(conv["id"])
                    if m["id"] == ids["asst1"])
        self.assertEqual(asst["children"], [])
        # Unknown message: returns [id], deletes nothing (matches Dexie impl)
        self.assertEqual(self.store.deleteMessageCascading(conv["id"], "ghost"), ["ghost"])


class TestDurability(StoreTestCase):
    def test_reopen(self):
        conv, ids = self.seed_chat()
        folder = self.store.createFolder("Work")
        prompt = self.store.createSavedPrompt("P", "C")
        self.store.close()
        reopened = HistoryStore(self.tmpdir)
        self.addCleanup(reopened.close)
        self.assertEqual([c["id"] for c in reopened.getAllConversations()], [conv["id"]])
        self.assertEqual(len(reopened.getConversationMessages(conv["id"])), 4)
        self.assertEqual([f["id"] for f in reopened.getAllFolders()], [folder["id"]])
        self.assertEqual([p["id"] for p in reopened.getAllSavedPrompts()], [prompt["id"]])

    def test_creates_missing_directory(self):
        nested = str(Path(self.tmpdir) / "a" / "b" / "conversation_data")
        st = HistoryStore(nested)
        self.addCleanup(st.close)
        self.assertTrue((Path(nested) / "llama-webui.db").is_file())


if __name__ == "__main__":
    unittest.main()
