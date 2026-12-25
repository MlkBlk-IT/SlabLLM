import json
import shutil
from datetime import datetime
from pathlib import Path
from xml.sax.saxutils import escape

from reportlab.lib import colors
from reportlab.lib.pagesizes import landscape, A4
from reportlab.lib.styles import getSampleStyleSheet
from reportlab.platypus import SimpleDocTemplate, Paragraph, Spacer, Table, TableStyle, PageBreak

root = Path("D:/SlabLLM/docs/reports")
data = json.loads((root / "qwen38_177b_megatest_2026-12-24.json").read_text(encoding="utf-8-sig"))
md = root / "QWEN38_177B_MEGATEST_2026-12-24.md"
pdf = md.with_suffix(".pdf")
for path in (md, pdf):
    if path.exists():
        backup = Path(str(path) + ".bak." + datetime.now().strftime("%Y%m%d-%H%M%S"))
        if backup.exists():
            raise FileExistsError(backup)
        shutil.copy2(path, backup)

def fmt(value, digits=2):
    return "—" if value is None else f"{value:,.{digits}f}"

def excerpt(text):
    value = (text or "").strip()
    if len(value) <= 450:
        return value
    cut = value.rfind("\n", 0, 450)
    return value[:cut if cut > 80 else 450].strip()

progress = [
    ["Baseline", "14.43", "67.36", "1.11", "25.54"],
    ["XPF + lookahead smoke", "9.71", "74.92", "1.41", "48.16"],
    ["Official 5-run", fmt(data["cold_s"]), fmt(data["peak_ram_pct"]), "see runs", "see runs"],
]
headers = ["Run", "TTFT ms", "pp t/s", "tg t/s", "RAM %", "WS GiB", "Hit %", "Parked", "Trims", "XPF", "Lookahead", "NVMe MB/s", "Repack ms", "Raw"]
rows = []
for r in data["runs"]:
    d = r["stats_delta"]
    rows.append([str(r["run"]), fmt(r["ttft_ms"], 0), fmt(r["pp"]), fmt(r["tg"]), fmt(r["peak_ram_pct"]), fmt(r["peak_ws_gib"]), fmt(r["hit_rate_pct"]), str(r["parked_slots"]), fmt(d.get("ram_trims"), 0), fmt(d.get("xpf_submitted"), 0), fmt(d.get("lookahead_submitted"), 0), fmt(r["nvme_bw_mb_s"]), fmt(d.get("repack_ms")), fmt(d.get("raw_computes"), 0)])

def table(head, body):
    return "\n".join(["| " + " | ".join(head) + " |", "| " + " | ".join(["---"] * len(head)) + " |"] + ["| " + " | ".join(row) + " |" for row in body])

notes = (
    "Hardware and model as supplied — Dell Latitude 5420, 31.39 GiB RAM, CPU-only inference; "
    "Qwen3.8-Flash-Next 177B UD-Q4_K_XL, 103.68 GiB, 512 experts / 10 active.\n\n"
    "The trim experiment was rolled back after its watchdog sampled 75.26% RAM. "
    "The restored XPF/lookahead build completed five runs. RAM peaks are 1-second samples and cannot guarantee the absence of between-sample spikes. "
    "Trim changes were not retained. No Defender status or exclusions were assessed. "
    "Physical NVMe write delta was not measured. NVMe bandwidth is the engine's cumulative statistic; other event counters are per-run deltas. "
    "Parked slots are end-of-run gauges. The earlier smoke test used a different prompt, limiting direct comparison."
)
text = "# Qwen3.8 177B benchmark — 2026-12-24\n\n" + notes
text += "\n\n## Optimization progression\n\n" + table(["Stage", "Cold s", "Peak RAM %", "tg t/s", "Hit %"], progress)
text += "\n\n## Five sequential runs\n\n" + table(headers, rows)
for number in (2, 5):
    r = next(r for r in data["runs"] if r["run"] == number)
    text += f"\n\n## Run {number} — final content excerpt\n\n" + "\n".join("> " + line for line in excerpt(r["content"]).splitlines())
text += "\n\nServer exited: " + str(data["server_exited"]) + ". Port 8099 free: " + str(data["port_free"]) + ". No Git commit or push.\n"
text = text.replace("\\n", "\n")
md.write_text(text, encoding="utf-8")

styles = getSampleStyleSheet()
doc = SimpleDocTemplate(str(pdf), pagesize=landscape(A4), leftMargin=30, rightMargin=30, topMargin=28, bottomMargin=28)
flow = [Paragraph("Qwen3.8 177B benchmark — 2026-12-24", styles["Title"]), Spacer(1, 8), Paragraph(escape(notes.replace("\\n", " ")), styles["BodyText"]), Spacer(1, 14)]

def add_table(head, body, widths=None):
    t = Table([head] + body, colWidths=widths, repeatRows=1, hAlign="LEFT")
    t.setStyle(TableStyle([
        ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#18324a")),
        ("TEXTCOLOR", (0, 0), (-1, 0), colors.white),
        ("FONTNAME", (0, 0), (-1, 0), "Helvetica-Bold"),
        ("FONTSIZE", (0, 0), (-1, -1), 8),
        ("ROWBACKGROUNDS", (0, 1), (-1, -1), [colors.white, colors.HexColor("#eef3f7")]),
        ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
        ("BOTTOMPADDING", (0, 0), (-1, -1), 6),
        ("TOPPADDING", (0, 0), (-1, -1), 6),
    ]))
    flow.append(t)

flow.append(Paragraph("Optimization progression", styles["Heading2"]))
add_table(["Stage", "Cold s", "Peak RAM %", "tg t/s", "Hit %"], progress, [230, 100, 120, 100, 100])
flow.append(Spacer(1, 12))
flow.append(Paragraph("Five sequential runs", styles["Heading2"]))
add_table(headers[:8], [r[:8] for r in rows], [50, 95, 85, 85, 85, 85, 85, 85])
flow.append(PageBreak())
add_table([headers[0]] + headers[8:], [[r[0]] + r[8:] for r in rows], [50, 85, 105, 105, 105, 100, 100, 75])
# Excerpts follow the counter table.
for number in (2, 5):
    r = next(r for r in data["runs"] if r["run"] == number)
    flow.append(Paragraph(f"Run {number} — final content excerpt", styles["Heading2"]))
    flow.append(Paragraph(escape(excerpt(r["content"])).replace("\n", "<br/>"), styles["BodyText"]))
    flow.append(Spacer(1, 14))
flow.append(Paragraph("Server exited and port 8099 free: " + str(data["server_exited"] and data["port_free"]), styles["BodyText"]))
doc.build(flow)
print("Reports generated:", md.name, pdf.name)
