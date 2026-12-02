"""Generate an Excel labeling workbook for benchmark clips.

Sheets:
  1. "Label here"   - one row per clip, one column per quality question.
                      Dropdowns (Yes/No/Partial), clip thumbnails embedded,
                      notes column. THIS is the sheet you fill in.
  2. "Clips"        - clip index: timestamps, selection scores, file paths.
  3. "Timings"      - per-stage pipeline timings (auto-filled from
                      timings.json; read-only reference).
  4. "Tracks"       - per-person audit rows from every clip's audit JSON
                      (votes Woman/Man/uncertain + decision) - why each
                      person was or wasn't blurred.
  5. "How to use"   - instructions + question definitions.

Usage:
  python review_sheet_xlsx.py --bench output/bench --out output/bench/review_labels.xlsx
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

from openpyxl import Workbook
from openpyxl.drawing.image import Image as XLImage
from openpyxl.formatting.rule import CellIsRule
from openpyxl.styles import Alignment, Border, Font, PatternFill, Side
from openpyxl.utils import get_column_letter
from openpyxl.worksheet.datavalidation import DataValidation

HEAD_FILL = PatternFill("solid", fgColor="1F4E4F")
HEAD_FONT = Font(bold=True, color="FFFFFF", size=11)
TITLE_FONT = Font(bold=True, size=14, color="1F4E4F")
SUB_FILL = PatternFill("solid", fgColor="D9EDEC")
THIN = Border(*[Side(style="thin", color="BBBBBB")] * 4)
WRAP = Alignment(wrap_text=True, vertical="top")
CENTER = Alignment(horizontal="center", vertical="center", wrap_text=True)

# the labeling questions (user-facing wording)
QUESTIONS = [
    ("women_blurred",
     "Were ALL women blurred for the whole clip?"),
    ("men_not_blurred",
     "Were all men left unblurred (no false blurs)?"),
    ("music_removed",
     "Was the background music removed properly?"),
    ("talking_audible",
     "Is the talking/dialogue still clearly audible?"),
    ("dialogue_natural",
     "Does the dialogue sound natural (no robotic artifacts)?"),
    ("ambience_ok",
     "Are background sounds (SFX/room) acceptably preserved?"),
    ("blur_quality",
     "Is the blur stable (no flicker, correct person, good coverage)?"),
    ("overall_rating",
     "Overall result 1 (bad) - 5 (perfect)"),
]
DV_YESNO = '"Yes,No,Partial,N/A"'
DV_RATING = '"1,2,3,4,5"'


def style_header(ws, row, ncols, height=32):
    for c in range(1, ncols + 1):
        cell = ws.cell(row=row, column=c)
        cell.fill = HEAD_FILL
        cell.font = HEAD_FONT
        cell.alignment = CENTER
        cell.border = THIN
    ws.row_dimensions[row].height = height


def sheet_label_here(wb: Workbook, bench: Path, manifest: dict,
                     timings: dict | None, thumb_w=170):
    ws = wb.create_sheet("Label here")
    times = {}
    if timings:
        for c in timings.get("clips", []):
            times[c.get("clip")] = c

    cols = ["Clip", "Preview", "Start", "Pipeline time (s)"] + \
        [q[0] for q in QUESTIONS] + ["Notes"]
    ws.append(cols)
    style_header(ws, 1, len(cols), height=42)

    dv = DataValidation(type="list", formula1=DV_YESNO, allow_blank=True,
                        showDropDown=False)
    dv.error = "Pick Yes / No / Partial / N/A"
    dv.errorTitle = "Invalid answer"
    ws.add_data_validation(dv)
    dvr = DataValidation(type="list", formula1=DV_RATING, allow_blank=True,
                         showDropDown=False)
    ws.add_data_validation(dvr)

    # question wording as a hint row (row 2)
    ws.append(["", "", "", ""] + [q[1] for q in QUESTIONS] + [""])
    for c in range(5, 5 + len(QUESTIONS)):
        cell = ws.cell(row=2, column=c)
        cell.fill = SUB_FILL
        cell.font = Font(italic=True, size=9, color="406060")
        cell.alignment = WRAP
    ws.row_dimensions[2].height = 46

    row = 3
    for clip in manifest["clips"]:
        name = clip["name"]
        t = times.get(name, {}).get("timings_s", {})
        ws.cell(row=row, column=1, value=name)
        thumb = clip.get("thumbnail")
        if thumb and Path(thumb).is_file():
            try:
                img = XLImage(thumb)
                w0 = float(img.width or thumb_w)
                h0 = float(img.height or 100)
                scale = min(thumb_w / w0, 95.0 / h0)   # fit row height too
                img.width = max(20, int(w0 * scale))
                img.height = max(20, int(h0 * scale))
                ws.add_image(img, f"B{row}")
            except Exception:
                pass
        ws.cell(row=row, column=3, value=clip.get("start_ts", ""))
        ws.cell(row=row, column=4,
                value=t.get("total") if t else None)
        row += 1
    n_clips = len(manifest["clips"])

    # validation + formatting on answer cells
    first_q_col = 5
    for r in range(3, 3 + n_clips):
        ws.row_dimensions[r].height = 110
        for c in range(first_q_col, first_q_col + len(QUESTIONS)):
            cell = ws.cell(row=r, column=c)
            cell.alignment = CENTER
            cell.border = THIN
            if QUESTIONS[c - first_q_col][0] == "overall_rating":
                dvr.add(cell)
            else:
                dv.add(cell)
        ws.cell(row=r, column=len(cols)).alignment = WRAP
    last_answer_row = 2 + n_clips

    # red/green highlights for quick scanning
    ws.conditional_formatting.add(
        f"E3:E{last_answer_row}",
        CellIsRule(operator="equal", formula=['"Yes"'],
                   fill=PatternFill("solid", fgColor="C6EFCE")))
    ws.conditional_formatting.add(
        f"E3:E{last_answer_row}",
        CellIsRule(operator="equal", formula=['"No"'],
                   fill=PatternFill("solid", fgColor="FFC7CE")))
    ws.conditional_formatting.add(
        f"E3:E{last_answer_row}",
        CellIsRule(operator="equal", formula=['"Partial"'],
                   fill=PatternFill("solid", fgColor="FFEB9C")))

    widths = [30, thumb_w // 7, 10, 14] + [13] * len(QUESTIONS) + [40]
    for i, w in enumerate(widths, 1):
        ws.column_dimensions[get_column_letter(i)].width = w
    ws.freeze_panes = "E3"
    return ws


def sheet_clips(wb: Workbook, manifest: dict):
    ws = wb.create_sheet("Clips")
    ws.append(["Clip", "Start time", "Start (s)", "Duration (s)", "File",
               "Score", "Mixed-gender frames", "Woman frames", "Multi-person",
               "Motion", "Speech", "Music", "Thumbnail"])
    style_header(ws, 1, 13)
    for c in manifest["clips"]:
        s = c.get("scores", {})
        ws.append([c["name"], c.get("start_ts"), c["start_s"],
                   c["duration_s"], c["file"], c.get("score"),
                   s.get("both_frac"), s.get("woman_frac"),
                   s.get("multi_frac"), s.get("motion_frac"),
                   s.get("speech"), s.get("music"), c.get("thumbnail")])
    for i, w in enumerate([28, 10, 9, 11, 46, 8, 10, 10, 10, 9, 8, 8, 40], 1):
        ws.column_dimensions[get_column_letter(i)].width = w
    ws.freeze_panes = "A2"
    ws.auto_filter.ref = f"A1:M{ws.max_row}"


def sheet_timings(wb: Workbook, timings: dict | None):
    ws = wb.create_sheet("Timings")
    if not timings or not timings.get("runs"):
        ws.append(["No timings.json found - run bench_pipeline.py first"])
        return ws
    ws.append(["Run", "Clip", "Style", "Duration (s)", "Style detect (s)",
               "Audio (s)", "Video (s)", "Mux (s)", "TOTAL (s)",
               "x realtime", "Tracks", "Blurred", "Audio engine"])
    style_header(ws, 1, 13)
    for q in sorted(timings["runs"]):
        rd = timings["runs"][q]
        for c in rd["clips"]:
            t = c.get("timings_s", {})
            xr = (c.get("duration_s") / t["total"]) if t.get("total") else None
            ws.append([q, c.get("clip"), c.get("style"), c.get("duration_s"),
                       t.get("style_detect"), t.get("audio"), t.get("video"),
                       t.get("mux"), t.get("total"),
                       round(xr, 3) if xr else None,
                       c.get("tracks"), c.get("blurred"),
                       c.get("audio_engine")])
        avg_row = ws.max_row + 1
        ws.cell(row=avg_row, column=1, value=f"AVERAGE ({q})").font = Font(bold=True)
        for col, letter in [(7, "F"), (8, "G"), (9, "H"), (10, "I")]:
            ws.cell(row=avg_row, column=col,
                    value=f"=ROUND(AVERAGE({letter}2:{letter}{avg_row - 1}),1)")
    for i, w in enumerate([12, 28, 7, 11, 12, 10, 10, 8, 10, 11, 8, 8, 44], 1):
        ws.column_dimensions[get_column_letter(i)].width = w
    ws.freeze_panes = "A2"
    return ws


def sheet_tracks(wb: Workbook, bench: Path, manifest: dict):
    ws = wb.create_sheet("Tracks")
    ws.append(["Clip", "Track", "Frames seen", "Det frames", "Woman votes",
               "Man votes", "Uncertain", "Conf mean", "Conf max",
               "Decision"])
    style_header(ws, 1, 10)
    for c in manifest["clips"]:
        # audit json lives in bench/work/<stem>/<stem>.audit.json
        stem = Path(c["file"]).stem
        for cand in [bench / "work" / stem / f"{stem}.audit.json",
                     Path(c["file"]).with_suffix(".audit.json")]:
            if cand.is_file():
                doc = json.load(open(cand, encoding="utf-8"))
                for t in doc.get("tracks", []):
                    v = t.get("votes", {})
                    ws.append([c["name"], t["track_id"],
                               t.get("frames_seen"), t.get("det_frames_count"),
                               v.get("Woman", 0), v.get("Man", 0),
                               v.get("uncertain", 0),
                               t.get("conf_mean"), t.get("conf_max"),
                               t.get("decision")])
                break
    for i, w in enumerate([28, 7, 11, 11, 11, 10, 10, 10, 9, 60], 1):
        ws.column_dimensions[get_column_letter(i)].width = w
    ws.freeze_panes = "A2"
    ws.auto_filter.ref = f"A1:J{ws.max_row}"
    return ws


def sheet_howto(wb: Workbook, manifest: dict):
    ws = wb.create_sheet("How to use", 0)
    lines = [
        ("Halal Cut - benchmark clip review", TITLE_FONT),
        ("", None),
        ("Play each clip pair (original vs processed) from output\\bench\\clips\\ and "
         "output\\bench\\final\\, then fill the 'Label here' sheet.", None),
        ("Every answer cell has a dropdown: Yes / No / Partial / N/A.", None),
        ("", None),
        ("Question definitions:", Font(bold=True, size=12)),
    ]
    for row in lines:
        ws.append([row[0]])
        if row[1]:
            ws.cell(row=ws.max_row, column=1).font = row[1]
    for key, text in QUESTIONS:
        ws.append([f"  {key}: {text}"])
        ws.cell(row=ws.max_row, column=1).alignment = WRAP
    extra = [
        ("", None),
        ("men_not_blurred = 'No' means a man was WRONGLY blurred (the worst "
         "failure for this project).", None),
        ("women_blurred = 'No' means a woman was missed (fail-open miss).", None),
        ("music_removed = 'Partial' typically means quiet music residue.", None),
        ("", None),
        ("'Timings' and 'Tracks' sheets are auto-generated reference data "
         "(pipeline stage timings and per-person decisions).", None),
        ("", None),
        (f"{len(manifest['clips'])} clips selected by clip_selector.py from: "
         f"{manifest.get('source', '?')}", None),
        ("Each clip is 20 s with music+dialogue and mixed-gender frames "
         "(selection scores in 'Clips').", None),
    ]
    for row, font in extra:
        ws.append([row])
        if font:
            ws.cell(row=ws.max_row, column=1).font = font
    ws.column_dimensions["A"].width = 120
    return ws


def main() -> int:
    ap = argparse.ArgumentParser(
        description="Build the Excel labeling workbook for benchmark clips")
    ap.add_argument("--bench", default=str(WORKSPACE / "output" / "bench"))
    ap.add_argument("--out", default=None)
    args = ap.parse_args()

    bench = Path(args.bench)
    manifest_p = bench / "clips_manifest.json"
    timings_p = bench / "timings.json"
    if not manifest_p.is_file():
        print(f"Missing {manifest_p} - run clip_selector.py first")
        return 1
    manifest = json.load(open(manifest_p, encoding="utf-8"))
    timings = None
    if timings_p.is_file():
        timings = json.load(open(timings_p, encoding="utf-8"))

    wb = Workbook()
    wb.remove(wb.active)
    sheet_howto(wb, manifest)
    ws = sheet_label_here(wb, bench, manifest, timings)
    sheet_clips(wb, manifest)
    sheet_timings(wb, timings)
    sheet_tracks(wb, bench, manifest)

    out = Path(args.out) if args.out else bench / "review_labels.xlsx"
    out.parent.mkdir(parents=True, exist_ok=True)
    wb.save(out)
    print(f"Workbook: {out}")
    print(f"  Label here: {len(manifest['clips'])} clips x {len(QUESTIONS)} questions")
    return 0


if __name__ == "__main__":
    import sys
    sys.exit(main())
