"""Run after ./build.sh. Exercise the real control server in a scratch catalog."""

import base64
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import time

from ghest_workflow import png


ROOT = Path(__file__).resolve().parents[2]


def exercise(folder):
    sky = os.environ.get("GHEST_TEST_SKY")
    if sky:
        models = folder / "support/models"
        models.mkdir(parents=True)
        (models / "skyseg.onnx").symlink_to(Path(sky).resolve(strict=True))
    photo = folder / "chart.png"
    rgb = b"".join(bytes((x, 180, y)) for y in range(192) for x in range(128))
    photo.write_bytes(png(128, 192, rgb))
    script = folder / "frames.txt"
    script.write_text("frames 3600\n")
    env = dict(os.environ, GHEST_ROOT=str(folder), GHEST_CLI=str(ROOT / "build/ghest-cli"), GHEST_PACE="30")
    env.pop("GHEST_LIVE", None)
    env.pop("GHEST_CLIPSEG", None)
    mcp = subprocess.Popen([sys.executable, "-B", str(ROOT / "tools/mcp/ghest_mcp.py")],
                           stdin=subprocess.PIPE, stdout=subprocess.PIPE, text=True, env=env)

    def request(name, /, error=False, **args):
        body = {"id": 1, "jsonrpc": "2.0", "method": "tools/call",
                "params": {"name": "ghest_" + name, "arguments": args}}
        print(json.dumps(body), file=mcp.stdin, flush=True)
        result = json.loads(mcp.stdout.readline())["result"]
        text, *images = result["content"]
        assert result["isError"] == error, (name, text["text"][:500])
        if error:
            return text["text"]
        value = json.loads(text["text"])
        if images:
            for img in images:
                magic = b"\xff\xd8\xff" if img["mimeType"] == "image/jpeg" else b"\x89PNG"
                assert base64.b64decode(img["data"]).startswith(magic)
            value["images"] = [img["data"] for img in images]
            value["mime"] = [img["mimeType"] for img in images]
        return value

    def start():
        (folder / "support/control.json").unlink(missing_ok=True)
        app = subprocess.Popen([str(ROOT / "build/ghest"), "--root", str(folder), "--module", "develop",
                                "--open", str(photo), "--script", str(script), "--dpi", "1", "--size", "900x600"],
                               cwd=ROOT, env=env)
        try:
            end = time.monotonic() + 15
            while time.monotonic() < end and app.poll() is None:
                if (folder / "support/control.json").exists() and request("status").get("photo"):
                    return app
                time.sleep(.1)
            raise RuntimeError("test catalog did not open")
        except BaseException:
            app.terminate()
            app.wait()
            raise

    app = None
    try:
        app = start()
        state = request("get_edit")
        assert request("get_edit", modified_only=True)["edit"] == {}
        assert "masks" in request("schema")["fields"]
        before = request("preview")
        assert (before["width"], before["height"]) == (128, 192) and before["mime"] == ["image/jpeg"]
        assert request("preview", format="png")["mime"] == ["image/png"]
        assert request("preview", region=[0, .25, .5, .5])["height"] == 96
        assert "path" not in before
        request("preview", clipping=True)
        request("preview", error=True, region=[.75, 0, .5, .5])
        assert "ghest_export" in request("preview", error=True, path=str(folder / "out.jpg"))
        assert "exposure" in request("set_edit", error=True, patch={"brightness": 1})
        status = request("status")
        assert status["sessions"] == [] and status["photo"]["width"] == 128
        assert [m["id"] for m in request("models")["models"]][:2] == ["subject", "people"]
        request("compare", error=True, variants=["invalid"])
        request("set_edit", error=True, patches=[])
        request("mask", error=True, kind="object", point=[2, 0])
        request("mask", error=True, target="boat", exclude=["water"])
        request("mask", error=True, kind="subject")
        request("region_mask", error=True, target="depth", range=[0, .5])
        request("set_edit", error=True, patch={"masks": [{"components": [{"kind": "sky"}]}]})
        request("set_edit", error=True, patches=[{"exposure": .1}, {"unknown": 1}])
        session = request("begin_session", name="Smoke test")["session"]
        trial = request("try_edit", session=session, candidate="A", patch={"exposure": -.8})
        assert trial["images"] != before["images"]
        request("try_edit", session=session, candidate="B", patch={"contrast": 15}, **{"from": "A"})
        assert len(request("compare", session=session)["images"]) == 3
        assert request("get_edit") == state
        assert request("status")["sessions"][0]["candidates"] == ["A", "B"]
        saved = request("commit_session", session=session, candidate="B", preview=True)
        assert saved["history"]["cursor"] == state["history"]["cursor"] + 1
        assert saved["history"]["step"] == "Smoke test" and "edit" not in saved
        assert saved["changes"] == {"exposure": -.8, "contrast": 15}
        full = request("get_edit")["edit"]
        assert full["exposure"] == -.8 and full["contrast"] == 15
        request("set_edit", error=True, revision=state["revision"], patch={"contrast": 9})
        request("undo", error=True, revision=state["revision"])
        assert request("undo")["revision"] == state["revision"]
        request("redo")
        for tool in ("analyze", "histogram", "palette", "waveform", "vectorscope"):
            request(tool)
        request("sample", x=.5, y=.5)
        for tool in ("analyze_reference", "compare_reference", "match_palette"):
            match = request(tool, path=str(photo))
        # The reference is the photo without its edit: the match goes back to it.
        request("validate_edit", patch=match["patch"], revision=match["revision"])
        distance = match["match"]["distance"]
        assert distance["after"]["total"] < .25 * distance["before"]["total"], match
        assert abs(match["patch"]["exposure"]) < .15, match
        assert request("match_palette", path=str(photo), strength=0)["patch"] == {}
        listed = request("photos", detail=True)
        assert listed["count"] == listed["total"] == 1 and listed["photos"][0]["rating"] == 0
        assert request("rate", rating=4, label="red")["photos"][0]["rating"] == 4
        assert request("photos", min_rating=4, label="red")["total"] == 1
        assert request("photos", min_rating=5)["total"] == 0
        request("rate", rating=0, label="none")
        exported = request("export", path=str(folder / "out.jpg"), max_size=64)
        assert (exported["width"], exported["height"]) == (43, 64) and (folder / "out.jpg").stat().st_size > 0
        assert "overwrite" in request("export", error=True, path=str(folder / "out.jpg"))
        assert request("export", path=str(folder / "out.jpg"), overwrite=True)["width"] == 128
        # A mask large enough to use the CLI stdin transport.
        data = base64.b64encode(bytes([255]) * 256 ** 2).decode()
        request("raw", method="region_mask", params={"target": "raster", "data": data,
                                                   "width": 256, "height": 256, "adjust": {"exposure": 1}})
        assert request("preview")["images"] != saved["images"]
        assert request("undo")["revision"] == saved["revision"]
        mask = request("region_mask", target="vegetation", adjust={"exposure": -1})
        assert mask["mask"]["kind"] == "brush" and mask["mask"]["coverage"] > 0
        mid = request("list_masks")["masks"][0]["id"]
        assert mask["mask"]["id"] == mid and mask["changes"]["masks"][0]["id"] == mid
        request("edit_mask", id=mid, patch={"adjust": {"saturation": -35}})
        # The ID of a mask stays the same after an edit.
        assert request("list_masks")["masks"][0]["id"] == mid
        request("edit_mask", error=True, id="m0", delete=True)
        masked = request("preview")["images"]
        assert masked != saved["images"]
        assert request("preview", mask=0)["images"] != masked
        assert request("undo", return_edit=True)["edit"]["masks"][0]["adjust"] == {"exposure": -1}
        request("redo")
        assert not request("taste_status")["enabled"]
        request("taste_opt_in", enabled=True)
        request("taste_record_approval", tags=["sample"])
        request("taste_record_correction", ai_patch={"exposure": -.4})
        other = folder / "dark.png"
        other.write_bytes(png(192, 128, bytes([15, 20, 35]) * 192 * 128))
        request("select_photo", photo=str(other))
        request("select_photo", photo=str(photo))
        batch = request("taste_grade", photos=[str(photo), str(other)])
        assert batch["dry_run"] and not batch["summary"]["error"], batch
        applied = request("taste_grade", photos=[str(other)], apply=True)
        assert applied["summary"]["applied"] == 1 and applied["selection_restored"], applied
        assert request("status")["photo"]["id"] == saved["photo"]["id"]
        request("taste_forget")
        if sky:
            sky_mask = request("mask", target="sky", opts={"feather": 10, "expand": 3},
                               adjust={"exposure": -.1})
            assert sky_mask["mask"]["kind"] == "sky"
            request("preview", mask=1)
            assert request("mask", kind="sky", opts={"group": 1, "op": "subtract"})["mask"]["cached"]
            request("undo")
        prior = request("get_edit")
        point = request("sample", x=.15, y=.28)
        app.terminate()
        app.wait()
        app = start()
        reloaded = request("get_edit")
        assert reloaded["edit"] == prior["edit"], {k: (v, reloaded["edit"][k]) for k, v in prior["edit"].items()
                                                   if v != reloaded["edit"][k]}
        # A cached preview may differ slightly from the original decode.
        check = request("sample", x=.15, y=.28)
        clear = request("sample", x=.15, y=.28, patch={"masks": []})
        assert abs(point["luma"] - check["luma"]) < 4 and check["luma"] + 8 < clear["luma"], (point, check, clear)
        print("Ghest MCP smoke test passed")
    finally:
        if app is not None and app.poll() is None:
            app.terminate()
            app.wait()
        mcp.stdin.close()
        mcp.wait()


if __name__ == "__main__":
    with tempfile.TemporaryDirectory(prefix="ghest-mcp-") as directory:
        exercise(Path(directory))
