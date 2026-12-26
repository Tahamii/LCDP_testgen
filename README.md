# lcdp_testgen — فاز ۱: تحلیل مدل و ساخت قالب آزمون (Test Template)

تحلیل BPMN + DMN (سبک Camunda) و تولید قالب‌های آزمون JSON (نسخهٔ ۰٫۱) که ورودی فاز ۲ (پایپ‌لاین LLM) هستند.
فقط کتابخانهٔ استاندارد پایتون (۳٫۹+)؛ بدون وابستگی خارجی.

## اجرا

    python3 -m lcdp_testgen --bpmn sample/return_process.bpmn \
        --dmn sample/determine_product_value.dmn --out out --max-iterations 1
    python3 -m unittest discover -s tests -v

## کارهایی که فاز ۱ انجام می‌دهد

| ماژول          | وظیفه                                                                                                                                                                   |
| -------------- | ----------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| `bpmn.py`       | خواندن گراف BPMN، فرم‌های Camunda (`formField`, enum, validation) و `decisionRef`                         |
| `dmn.py`        | خواندن جدول DMN و سلول‌ها (`> 100`, `"Good"`, `[1..12]`, لیست مقادیر)                                     |
| `conditions.py` | تبدیل شرط‌های Sequence Flow به DNF (`                                                                     |     | `→ تکثیر مسیر،`!` با دمورگان و وارونه‌کردن عملگر) |
| `domain.py`     | دامنهٔ مقادیر هر متغیر (بازه / مجموعه)، تشخیص تناقض، مقادیر پیشنهادی و مرزی                               |
| `engine.py`     | شمارش مسیرهای انتها‌به‌انتها: دروازه‌های انحصاری، موازی (ترتیبی)، حلقه (سقف تکرار)، هر قاعدهٔ DMN جداگانه |
| `template.py`   | ساخت قالب، اعتبارسنجی ساختاری، گزارش پوشش (گره/جریان/قاعدهٔ DMN)                                          |

## تصمیم‌های طراحی

- هر بار ورود به User Task نسخهٔ جدیدی از متغیر می‌سازد (`PackedCorrectly`, `PackedCorrectly@2`)، پس در حلقه هر دور ورودی متفاوت دارد.
- شاخه‌های موازی ترتیبی بررسی می‌شوند (فرض عدم Race Condition).
- حلقه‌ها: یال برگشتی به‌صورت ایستا (DFS) پیدا می‌شود و حداکثر `--max-iterations` بار طی می‌شود.
- شرط پشتیبانی‌نشده (مثلاً عبارت حسابی) → هشدار و بدون محدودیت. `inclusiveGateway` و `eventBasedGateway` هنوز پشتیبانی نمی‌شوند.
- فیلدهای `suggestedValues` / `boundaryValues` / `cases` / `oracle.assertions` برای فاز ۲ (LLM) هستند؛ `cases` فعلاً خالی است.

## نتیجه روی نمونه (فرایند بازگشت کالا)

۴۲ قالب با `--max-iterations 1` (۵۶ با ۲)؛ پوشش ۱۰۰٪ گره‌ها، جریان‌ها و قواعد DMN. مثال: قاعدهٔ ۲ + انبار + استرداد → `Price > 100` (پیشنهاد ۱۰۱)، `VeryGood`، `ProductBroken=false`.

---

# فاز ۲: پایپ‌لاین تولید داده و سناریوی آزمون با LLM

ورودی: قالب‌های فاز ۱. خروجی: همان قالب‌ها با `cases` و `oracle.assertions` پرشده (`schemaVersion` = ‎0.2‎، طرح: `schema/test_case.schema.json`).

## اجرا

    # فاز ۱
    python3 -m lcdp_testgen --bpmn sample/return_process.bpmn --dmn sample/determine_product_value.dmn --out out
    # فاز ۲ — بدون API (خط پایهٔ ابتکاری، فقط برای تست و مقایسه)
    python3 -m lcdp_testgen generate --bpmn sample/return_process.bpmn --dmn sample/determine_product_value.dmn \
        --templates out/templates --out out2 --provider offline
    # فاز ۲
    export GEMINI_API_KEY=...
    python3 -m lcdp_testgen generate ... --provider Gemini --model <نام مدل> --cache-dir .llm_cache --lang fa
    python3 -m unittest discover -s tests -v

گزینه‌ها: `--max-cases` (پیش‌فرض ۱۲)، `--retries` (دور بازخورد، پیش‌فرض ۱)، `--limit N` (فقط N قالب اول؛ برای آزمایش ارزان)، `--cache-dir` (فراخوانی‌های تکراری رایگان و تکرارپذیر)، `--lang fa|en` (زبان `title`/`rationale`). مدل پیش‌فرض از `LCDP_MODEL` خوانده می‌شود.

## معماری

| ماژول          | وظیفه                                                                                                                                                                   |
| -------------- | ----------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| `simulator.py` | اجرای **واقعی** BPMN+DMN با ورودی مشخص (دروازه‌ها، شاخه‌های موازی، حلقه، اعتبارسنجی فرم، جدول DMN). همان معنای `engine.py` را دارد، پس مسیرها مستقیماً قابل مقایسه‌اند. |
| `prompt.py`    | پرامپت سیستمی (نقش، دسته‌ها، قواعد، Schema خروجی، مثال Few-shot) + پیام کاربر (قالب فشرده + جدول‌های DMN به متن).                                                       |
| `llm.py`       | کلاینت Gemini (فقط `urllib`)، کلاینت `offline`، کش دیسکی.                                                                                                               |
| `validator.py` | اعتبارسنجی چندلایه و ساخت `assertions` قطعی.                                                                                                                            |
| `pipeline.py`  | قالب → پرامپت → LLM → اعتبارسنجی → بازخورد → ثبت؛ و محاسبهٔ معیارها (`report.json`, `report.md`).                                                                       |

## هیچ چیزِ LLM بدون تأیید پذیرفته نمی‌شود

هر مورد آزمون با `Simulator` اجرا می‌شود و این کدها را می‌گیرد: `PARSE/SCHEMA` (ساختار)، `UNKNOWN_FIELD` (توهم: فیلد ناموجود)، `MISSING_FIELD`، `INTENT_OUTCOME`، `OUTCOME_MISMATCH`، `PATH_MISMATCH`، `ORACLE_MISMATCH` (خروجی مورد انتظار با جدول DMN نمی‌خواند)، `DUPLICATE`. موارد ردشده با شرح خطا به مدل برگردانده می‌شوند (حداکثر `--retries` بار؛ فقط موارد ردشده اصلاح می‌شوند)؛ موارد باقی‌مانده در `rejected/` ثبت می‌شوند. `assertions` را شبیه‌ساز می‌سازد، نه LLM.

## سه پیامد ممکن برای هر مورد

- `completes_on_path` — همان مسیر **و** همان قواعد DMN قالب. (عبور از مرز یک قاعده، مسیر گره‌ها را عوض نمی‌کند اما قاعدهٔ دیگری فعال می‌شود؛ پس قالب با «مسیر + قواعد» تعریف می‌شود.)
- `rejected_by_form` — فرم مقدار را نمی‌پذیرد (نوع/enum/min/max)؛ `rejectedField` الزامی است.
- `diverges_from_path` — فرم می‌پذیرد ولی فرایند مسیر/قاعدهٔ دیگری را اجرا می‌کند (مقدار مرزیِ بیرون از دامنه).

## معیارهای گزارش (`report.json`)

نوبت اول (پیش از بازخورد): اعتبار ساختاری، دقت Oracle، نرخ توهم، «کاملاً درست»، شمارش کدهای خطا. نهایی: موارد پذیرفته/ردشده، موارد بازیابی‌شده با بازخورد، پوشش قواعد DMN، پوشش مقادیر مرزی، توزیع نوع/پیامد، توکن‌های مصرفی.

## محدودیت‌های فعلی

گره‌های Service Task بدون Mock و بی‌اثر شبیه‌سازی می‌شوند (فاز ۳)؛ `inclusiveGateway`/`eventBasedGateway` پشتیبانی نمی‌شوند؛ جدول DMN با سیاست‌های جمع‌کننده (COLLECT...) اولین قاعدهٔ منطبق را برمی‌گرداند؛ شرط‌های پیچیدهٔ فاز ۱ (عبارت حسابی) در شبیه‌ساز نیز `unsupported` هستند.
