"""The DXF writers' template: everything in the file but its entities, made once by ezdxf.

Fusion's Insert DXF refused our own minimal R2000 file (the Fusion run, 2026-12-03:
experiments/dxf_fusion.py, files 1 and 2) and took ezdxf's full R2000 document (files 3 and 4).
So the writers (splinelink/dxf.py, web/src/pipeline/dxf.ts) put their entities into ezdxf's
document, made here with its fixed metadata for testing (no dates, zero GUIDs), so the same
curve still gives the same file, in Python and the browser, byte for byte (D19).

Writes splinelink/dxf_template.py and web/src/pipeline/dxf-template.ts. Run after an ezdxf
upgrade or a change here, then the DXF golden files (web/scripts/golden_dxf.py):

    uv run python web/scripts/dxf_template.py
"""
from __future__ import annotations

import io
import json
import re
from pathlib import Path

import ezdxf

ROOT = Path(__file__).resolve().parents[2]
PY = ROOT / "splinelink" / "dxf_template.py"
TS = ROOT / "web" / "src" / "pipeline" / "dxf-template.ts"
ENTITIES = "  0\nSECTION\n  2\nENTITIES\n"
END = "  0\nENDSEC\n"


def document() -> str:
    ezdxf.options.write_fixed_meta_data_for_testing = True
    doc = ezdxf.new("R2000", setup=False)
    doc.units = ezdxf.units.MM
    doc.header["$MEASUREMENT"] = 1
    doc.layers.add("CURVE", color=7)
    doc.layers.add("CURVE_POINTS", color=1)
    text = io.StringIO()
    doc.write(text)
    return text.getvalue()


def parts(text: str) -> dict:
    seed = re.search(r"  9\n\$HANDSEED\n  5\n([0-9A-F]+)\n", text)
    model = re.search(r"  0\nBLOCK_RECORD\n  5\n([0-9A-F]+)\n(?:(?!  0\n).*\n)*?  2\n\*Model_Space\n", text)
    assert seed and model, "ezdxf's document changed shape"
    start = text.index(ENTITIES) + len(ENTITIES)
    assert text.startswith(END, start), "the template has entities"
    return {
        "head_1": text[:seed.start(1)],                 # up to $HANDSEED's value
        "head_2": text[seed.end(1):start],              # after it, to the ENTITIES section's start
        "tail": text[start:],                           # the ENTITIES section's end and the rest
        "first_handle": int(seed.group(1), 16),         # the entities' handles start here
        "model_record": model.group(1),                 # their owner, *Model_Space's block record
        "ezdxf": ezdxf.__version__,
    }


def main() -> None:
    p = parts(document())
    note = (f"Made by web/scripts/dxf_template.py (ezdxf {p['ezdxf']}): don't edit. ezdxf's R2000 document "
            "without its entities, which Fusion's Insert DXF takes (the Fusion run, 2026-12-03).")
    PY.write_text(
        f'"""{note}"""\n'
        f"HEAD_1 = {json.dumps(p['head_1'])}\n"
        f"HEAD_2 = {json.dumps(p['head_2'])}\n"
        f"TAIL = {json.dumps(p['tail'])}\n"
        f"FIRST_HANDLE = 0x{p['first_handle']:X}\n"
        f"MODEL_RECORD = {json.dumps(p['model_record'])}\n", encoding="utf-8", newline="\n")
    TS.write_text(
        f"// {note}\n"
        f"export const HEAD_1 = {json.dumps(p['head_1'])};\n"
        f"export const HEAD_2 = {json.dumps(p['head_2'])};\n"
        f"export const TAIL = {json.dumps(p['tail'])};\n"
        f"export const FIRST_HANDLE = 0x{p['first_handle']:X};\n"
        f"export const MODEL_RECORD = {json.dumps(p['model_record'])};\n", encoding="utf-8", newline="\n")
    print(f"template: {len(p['head_1']) + len(p['head_2']) + len(p['tail'])} B, entities from "
          f"{p['first_handle']:X}, owner {p['model_record']} -> {PY.relative_to(ROOT)}, {TS.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
