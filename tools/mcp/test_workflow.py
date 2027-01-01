"""MCP guard and dispatch tests. No app, files or models required."""

import base64
import unittest
from unittest.mock import Mock, patch

import ghest_mcp as server
from ghest_workflow import Workflow
from ghest_text import text_mask


class WorkflowTests(unittest.TestCase):
    def setUp(self):
        self.state = {"photo": {"id": "p1", "path": "/p1.jpg"}, "revision": "r1"}
        self.call = Mock(return_value=self.state)
        self.render = Mock(return_value=(1, 1, bytes(3)))
        self.flow = Workflow(self.call, self.render)

    def test_conflict_keeps_session_until_discarded(self):
        key = self.flow.handle("ghest_begin_session", {})["session"]
        trial = {"session": key, "candidate": "A"}
        self.flow.handle("ghest_try_edit", {**trial, "patch": {"contrast": 8}})
        self.call.side_effect = lambda method, params: (
            self.state if method == "get" else (_ for _ in ()).throw(ValueError("revision conflict")))
        with self.assertRaisesRegex(ValueError, "conflict"):
            self.flow.handle("ghest_commit_session", trial)
        self.call.assert_called_with("set", {"photo": "p1", "revision": "r1",
                                            "patches": [{"contrast": 8}], "name": "AI Grade"})
        self.flow.handle("ghest_discard_session", {"session": key})
        with self.assertRaisesRegex(ValueError, "closed"):
            self.flow.handle("ghest_commit_session", trial)

    def test_outside_edit_needs_rebase(self):
        key = self.flow.handle("ghest_begin_session", {})["session"]
        trial = {"session": key, "candidate": "A", "patch": {"contrast": 8}}
        self.flow.handle("ghest_try_edit", trial)
        self.call.return_value = {**self.state, "revision": "r2"}
        with self.assertRaisesRegex(ValueError, "rebase: true"):
            self.flow.handle("ghest_try_edit", trial)
        self.render.reset_mock()
        self.flow.handle("ghest_try_edit", {**trial, "rebase": True})
        self.render.assert_called_once_with(photo="p1", revision="r2", patches=[{"contrast": 8}])
        self.assertEqual(self.flow.summary()[0]["revision"], "r2")
        self.assertEqual(self.flow.summary()[0]["candidates"], ["A"])

    def test_mask_ids_follow_the_first_component(self):
        masks = [{"name": "Sky", "adjust": {}, "components": [{"uid": 7.0, "kind": "sky"}]},
                 {"name": "Empty", "adjust": {}, "components": []}]
        self.call.return_value = {**self.state, "edit": {"masks": masks}}
        listed = self.flow.handle("ghest_list_masks", {})["masks"]
        self.assertEqual([m["id"] for m in listed], ["m7", "i1"])
        for key in ("m7", "r1:0"):
            self.flow.handle("ghest_edit_mask", {"id": key, "patch": {"adjust": {"exposure": -1}}})
        with self.assertRaisesRegex(ValueError, "unknown mask"):
            self.flow.handle("ghest_edit_mask", {"id": "old:0", "delete": True})

    def test_write_results_are_short(self):
        full = {**self.state, "edit": {"exposure": 1}, "changes": {"exposure": 1},
                "history": {"steps": ["Import", "A", "B"], "cursor": 2, "can_undo": True, "can_redo": True}}
        with patch.object(server, "call_ghest", return_value=dict(full)) as native:
            text = server.tool_call("ghest_set_edit", {"patch": {"exposure": 1}})["content"][0]["text"]
            native.assert_called_once_with("set", {"patch": {"exposure": 1}, "edit": "changes"})
            self.assertIn('"history":{"cursor":2,"can_undo":true,"can_redo":true,"count":3,"step":"B"}', text)
            native.reset_mock()
            native.return_value = dict(full)
            server.tool_call("ghest_set_edit", {"patch": {"exposure": 1}, "return_edit": True})
            native.assert_called_once_with("set", {"patch": {"exposure": 1}})

    def test_mask_results_name_the_masks(self):
        groups = [{"name": "Sky", "adjust": {}, "components": [{"uid": 3, "kind": "sky"}]},
                  {"name": "Subject", "adjust": {}, "components": [{"uid": 9, "kind": "subject"}]}]
        full = {**self.state, "mask": {"group": 1, "component": 0, "uid": 9}, "changes": {"masks": groups}}
        with patch.object(server, "call_ghest", return_value=full):
            result = server.dispatch("ghest_mask", {"kind": "subject"})
        self.assertEqual(result["mask"]["id"], "m9")
        self.assertEqual(result["changes"]["masks"], [{"id": "m3", "name": "Sky"}, {"id": "m9", "name": "Subject"}])

    def test_unknown_control_gets_a_hint(self):
        def native(method, params):
            if method == "schema":
                return {"fields": {"exposure": {}, "contrast": {}, "sharpen_amount": {}}}
            raise ValueError('unknown key: "brightness"')
        with patch.object(server, "call_ghest", side_effect=native):
            text = server.tool_call("ghest_set_edit", {"patch": {"brightness": 1}})["content"][0]["text"]
        self.assertIn("Did you mean: exposure?", text)

    def test_unknown_key_of_an_object_lists_its_keys(self):
        def native(method, params):
            if method == "schema":
                return {"fields": {"exposure": {}, "crop": {"type": "object", "x": {}, "y": {}, "angle": {}}}}
            raise ValueError('patches[1]: crop: unknown key "rotate"')
        with patch.object(server, "call_ghest", side_effect=native):
            text = server.tool_call("ghest_set_edit", {"patches": [{}, {"crop": {"rotate": 1}}]})["content"][0]["text"]
        self.assertIn("Keys of crop: x, y, angle.", text)

    def test_preview_failure_after_commit_is_not_a_write_failure(self):
        key = self.flow.handle("ghest_begin_session", {})["session"]
        trial = {"session": key, "candidate": "A"}
        self.flow.handle("ghest_try_edit", {**trial, "patch": {"contrast": 8}})
        self.render.side_effect = ValueError("photo changed")
        result = self.flow.handle("ghest_commit_session", {**trial, "preview": True})
        self.assertEqual(result["preview_error"], "photo changed")
        self.assertNotIn(key, self.flow.sessions)

    def test_text_selection_uses_upright_photo_and_guarded_raster(self):
        reference = Mock(return_value=self.render.return_value)
        with patch("ghest_text._segment", return_value=(2, 1, b"\x00\xff")) as segment:
            text_mask({"target": "window", "exclude": ["curtain"], "adjust": {"exposure": -1}},
                      self.call, reference)
        reference.assert_called_once_with("/p1.jpg", 768)
        segment.assert_called_once_with(reference.return_value, ["window", "curtain"])
        self.call.assert_called_with("region_mask", {"target": "raster", "upright": True, "revision": "r1",
            "name": "window", "width": 2, "height": 1, "refine": True, "adjust": {"exposure": -1},
            "data": base64.b64encode(b"\x00\xff").decode()})

    def test_text_conflict_before_inference(self):
        with self.assertRaisesRegex(ValueError, "conflict"):
            text_mask({"target": "sky", "revision": "old"}, self.call, self.render)
        self.render.assert_not_called()
        self.call.assert_called_once_with("get", {"edit": "none"})

    def test_invalid_args_do_not_reach_ghest(self):
        with patch.object(server, "call_ghest") as native:
            for name, args in [
                ("compare", {"variants": [None]}), ("mask", {"opts": {"bad": 1}}),
                ("preview", {"mask": True}), ("preview", {"path": "/tmp/a.jpg"}),
                ("taste_grade", {"apply": "false"}), ("export", {"max_size": 512}),
                ("set_edit", {"patches": []}), ("undo", {"revision": 0}),
            ]:
                self.assertTrue(server.tool_call("ghest_" + name, args)["isError"])
            native.assert_not_called()


if __name__ == "__main__":
    unittest.main()
