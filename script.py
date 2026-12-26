# make_index.py — کنار lcdp_viewer.html اجرا کنید
import json, glob, os

# مسیرها را نسبت به محل اجرای اسکریپت در نظر می‌گیریم
ROOT = os.path.dirname(os.path.abspath(__file__))

tt_files = sorted(glob.glob(os.path.join(ROOT, "out2", "templates", "TT-*.json")))
report = os.path.join(ROOT, "out2", "report.json")
bpmn_files = sorted(
    glob.glob(os.path.join(ROOT, "sample", "*.bpmn")) +
    glob.glob(os.path.join(ROOT, "sample", "*.xml"))
)

files = []
if os.path.exists(report):
    files.append("out2/report.json")
else:
    print("⚠️  report.json پیدا نشد:", report)

files += [os.path.relpath(p, ROOT).replace(os.sep, "/") for p in tt_files]
files += [os.path.relpath(p, ROOT).replace(os.sep, "/") for p in bpmn_files]

if not tt_files:
    print("⚠️  هیچ TT-*.json در out2/template پیدا نشد")
if not bpmn_files:
    print("⚠️  هیچ فایل BPMN در sample پیدا نشد")

out_path = os.path.join(ROOT, "index.json")
with open(out_path, "w", encoding="utf-8") as f:
    json.dump({"files": files}, f, ensure_ascii=False, indent=2)

print(f"✅ index.json ساخته شد ({len(files)} فایل):")
for x in files:
    print("   ", x)