"""Transcript parsing sample from a collaborative course equivalency project.

Run python sample.py for a fictional example. No database or live student records.
The original group application, university assets and service integrations are excluded.
"""


import re
from typing import Dict, List

CODE_RE = re.compile(r"\b([A-Z]{2,5}\s*[-]?\s*\d{2,4}|\d{6,9})\b", re.IGNORECASE)
GRADE_RE = re.compile(r"\b(A|A\+|A-|B\+|B|B-|C\+|C|C-|D\+|D|F|P|PASS|[5-9][0-9]|100)\b", re.IGNORECASE)
CREDIT_RE = re.compile(r"(?<!\d)([0-6](?:\.\d)?)\s*(?:ساعات|ساعة|credit(?:s)?|cr|hrs?)?\b", re.IGNORECASE)
HAS_LETTERS_RE = re.compile(r"[\u0600-\u06FFa-zA-Z]")

SKIP_WORDS = (
    "المعدل", "المجموع", "الاجمالي", "الإجمالي", "gpa", "total", "semester",
    "الفصل", "السنة", "الجامعة", "student", "name", "كشف", "علامة", "grade",
)

NAME_HINTS = (
    "مقدمة", "برمجة", "خوارزميات", "حوسبة", "حاسوب", "ذكاء", "تعلم", "بيانات",
    "شبكات", "رياضيات", "تفاضل", "تكامل", "احصاء", "إحصاء", "نظم", "قواعد",
    "analysis", "programming", "algorithm", "database", "network", "calculus",
    "statistics", "machine", "learning", "artificial", "intelligence",
)


def _clean(text: str) -> str:
    text = text.replace("|", " ").replace(":", " ")
    text = re.sub(r"[،,؛]+", " ", text)
    text = re.sub(r"\s+", " ", text)
    return text.strip(" -_")


def _looks_like_course(line: str) -> bool:
    low = line.lower()
    if any(w in low for w in SKIP_WORDS) and not CODE_RE.search(line):
        return False
    if CODE_RE.search(line):
        return True
    if any(h.lower() in low for h in NAME_HINTS) and CREDIT_RE.search(line):
        return True
    words = [w for w in re.split(r"\s+", line) if HAS_LETTERS_RE.search(w)]
    return len(words) >= 2 and bool(CREDIT_RE.search(line))


def _extract_credits(line: str) -> float:
    candidates = []
    for match in CREDIT_RE.finditer(line):
        try:
            value = float(match.group(1))
        except ValueError:
            continue
        if 0.5 <= value <= 6:
            candidates.append(value)
    return candidates[-1] if candidates else 3


def _extract_grade(line: str) -> str:
    matches = [m.group(1).upper() for m in GRADE_RE.finditer(line)]
    return matches[-1] if matches else ""


def parse_courses_from_text(text: str) -> List[Dict]:
    courses: List[Dict] = []
    seen = set()

    for raw_line in text.splitlines():
        line = _clean(raw_line)
        if len(line) < 5 or not HAS_LETTERS_RE.search(line):
            continue
        if not _looks_like_course(line):
            continue

        code_match = CODE_RE.search(line)
        code = _clean(code_match.group(1).upper()) if code_match else ""
        credits = _extract_credits(line)
        grade = _extract_grade(line)

        name = line
        if code:
            name = name.replace(code_match.group(0), " ")
        if grade:
            name = re.sub(rf"\b{re.escape(grade)}\b", " ", name, flags=re.IGNORECASE)
        name = re.sub(r"(?<!\d)([0-6](?:\.\d)?)\s*(?:ساعات|ساعة|credit(?:s)?|cr|hrs?)?\b", " ", name, flags=re.IGNORECASE)
        name = _clean(name)

        if len(name) < 3 or not HAS_LETTERS_RE.search(name):
            continue

        key = (code or name).lower()
        if key in seen:
            continue
        seen.add(key)

        courses.append({
            "name": name,
            "code": code,
            "credits": credits,
            "grade": grade,
        })

    return courses


if __name__ == "__main__":
    transcript = "CS101 Introduction to Computing 3 A\nMA205 Linear Algebra 3 B"
    courses = parse_courses_from_text(transcript)
    assert len(courses) == 2
    assert courses[0]["code"] == "CS101"
    assert courses[1]["name"] == "Linear Algebra"
    print(courses)
