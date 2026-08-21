#!/usr/bin/env python3
"""Recommend course CIP codes with TOP-code filtering and semantic matching.

Required input columns:
    Meta course export:
        Course_Subject Code, Course Course Number, Course Title,
        Course_Campus (Multi) Title, Course_CB Codes_CB03 Code,
        TOP Code CTE Flag, CIP Code

    Campus Solutions course description export:
        Campus, Subject, Catalog, Course Description

    TOP-CIP crosswalk lookup:
        TOP Code - TOP Title, TOP Category, CIP Code - CIP Title, CIP Category

    CIP definitions:
        CIPCode2020.doc from NCES, or a CSV with cip_code and cip_definition

The workflow is:
    1. Clean Meta course records and join Campus Solutions descriptions.
    2. Narrow valid CIP candidates by TOP code using the TOP-CIP crosswalk.
    3. Keep only CIP candidates with allowed flags, such as CTE or Both.
    4. Score remaining candidates with sentence-transformer embeddings.
    5. Fall back to TF-IDF if sentence-transformers is unavailable.
    6. Export recommendations with candidate lists and similarity scores.
"""

from __future__ import annotations

import argparse
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Protocol

import numpy as np
import pandas as pd
from openpyxl.styles import Alignment, Font, PatternFill
from openpyxl.utils import get_column_letter
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

TITLE_WEIGHT = 0.40
FULL_TEXT_WEIGHT = 0.60
DEFAULT_MODEL = "sentence-transformers/all-MiniLM-L6-v2"


class Scorer(Protocol):
    """Callable interface shared by semantic and TF-IDF scorers."""

    def __call__(
        self,
        title: str,
        full_text: str,
        candidate_codes: list[str],
    ) -> tuple[str | None, float | None]:
        """Return the best CIP code and its similarity score."""


@dataclass(frozen=True)
class InputPaths:
    """Locations for source files and one output file."""

    meta_courses: Path
    course_descriptions: Path
    crosswalk: Path
    cip_definitions: Path
    output: Path


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Recommend CIP codes from course titles and descriptions."
    )
    parser.add_argument("--meta-courses", required=True, type=Path)
    parser.add_argument("--course-descriptions", required=True, type=Path)
    parser.add_argument("--crosswalk", required=True, type=Path)
    parser.add_argument("--cip-definitions", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--allowed-flags", nargs="+", default=["CTE", "Both"])
    parser.add_argument("--college", help="Optional college filter, such as City.")
    parser.add_argument("--course-top-flag", help="Optional course TOP CTE flag filter, such as CTE.")
    parser.add_argument("--model", default=DEFAULT_MODEL)
    parser.add_argument("--no-transformer", action="store_true")
    args = parser.parse_args()

    paths = InputPaths(
        meta_courses=args.meta_courses,
        course_descriptions=args.course_descriptions,
        crosswalk=args.crosswalk,
        cip_definitions=args.cip_definitions,
        output=args.output,
    )
    recommendations = recommend_courses(
        paths=paths,
        allowed_flags=args.allowed_flags,
        model_name=args.model,
        use_transformer=not args.no_transformer,
        college=args.college,
        course_top_flag=args.course_top_flag,
    )
    paths.output.parent.mkdir(parents=True, exist_ok=True)
    if paths.output.suffix.casefold() == ".xlsx":
        export_reviewer_workbook(recommendations, paths.output, args.allowed_flags)
    else:
        recommendations.to_csv(paths.output, index=False)
    print(f"Wrote {len(recommendations):,} recommendations to {paths.output}")


def recommend_courses(
    paths: InputPaths,
    allowed_flags: list[str],
    model_name: str = DEFAULT_MODEL,
    use_transformer: bool = True,
    college: str | None = None,
    course_top_flag: str | None = None,
) -> pd.DataFrame:
    """Return CIP recommendations for each input course."""
    courses = load_courses(paths.meta_courses, paths.course_descriptions)
    courses = filter_courses(courses, college, course_top_flag)
    crosswalk = load_crosswalk(paths.crosswalk)
    cip_lookup = load_cip_lookup(crosswalk, paths.cip_definitions)
    candidate_lookup = build_candidate_lookup(crosswalk, allowed_flags)
    scorer = build_scorer(cip_lookup, model_name, use_transformer)

    recommendations = [
        recommend_one_course(course, candidate_lookup, cip_lookup, scorer)
        for course in courses.itertuples(index=False)
    ]
    return pd.DataFrame(recommendations)


def filter_courses(
    courses: pd.DataFrame,
    college: str | None,
    course_top_flag: str | None,
) -> pd.DataFrame:
    """Filter course rows for a college-level CTE or Non-CTE reviewer workbook."""
    filtered = courses[courses["subject"].str.strip().ne("")].copy()
    if college:
        filtered = filtered[filtered["college"].str.casefold().eq(college.casefold())]
    if course_top_flag:
        filtered = filtered[filtered["top_flag"].str.casefold().eq(course_top_flag.casefold())]
    return filtered.reset_index(drop=True)


def load_courses(meta_path: Path, descriptions_path: Path) -> pd.DataFrame:
    """Load Meta course records and join Campus Solutions descriptions."""
    meta = read_table(meta_path).fillna("")
    require_columns(
        meta,
        [
            "Course_Subject Code",
            "Course Course Number",
            "Course Title",
            "Course_Campus (Multi) Title",
            "Course_CB Codes_CB03 Code",
            "TOP Code CTE Flag",
            "CIP Code",
        ],
        meta_path.name,
    )

    descriptions = read_table(descriptions_path).fillna("")
    require_columns(
        descriptions,
        ["Campus", "Subject", "Catalog", "Course Description"],
        descriptions_path.name,
    )

    courses = pd.DataFrame(
        {
            "college": meta["Course_Campus (Multi) Title"].str.strip(),
            "subject": meta["Course_Subject Code"].str.strip().str.upper(),
            "catalog": normalize_catalog(meta["Course Course Number"]),
            "title": meta["Course Title"].str.strip(),
            "top_code": meta["Course_CB Codes_CB03 Code"].map(normalize_top_code),
            "top_title": meta["Course_CB Codes_CB03 Description"].str.strip(),
            "top_flag": meta["TOP Code CTE Flag"].str.strip(),
            "current_cip": meta["CIP Code"].str.strip(),
            "sam_code": meta["Course_CB Codes_CB09 Code"].str.strip(),
        }
    )
    courses["course_id"] = (
        courses["college"].str.replace(r"\s+", "_", regex=True)
        + "_"
        + courses["subject"]
        + "_"
        + courses["catalog"]
    )

    description_lookup = pd.DataFrame(
        {
            "college": descriptions["Campus"].map(normalize_campus),
            "subject": descriptions["Subject"].str.strip().str.upper(),
            "catalog": normalize_catalog(descriptions["Catalog"]),
            "control_number": descriptions["Crse Cntrl Nbr"].str.strip(),
            "description": descriptions["Course Description"].str.strip(),
        }
    ).drop_duplicates(["college", "subject", "catalog"])

    courses = courses.merge(
        description_lookup,
        on=["college", "subject", "catalog"],
        how="left",
    ).fillna("")
    courses["current_cip"] = courses["current_cip"].str.strip()
    return courses


def load_crosswalk(path: Path) -> pd.DataFrame:
    """Load the real TOP-CIP crosswalk lookup export."""
    raw_crosswalk = read_table(path).fillna("")
    require_columns(
        raw_crosswalk,
        [
            "TOP Code - TOP Title",
            "TOP Category",
            "CIP Code - CIP Title",
            "CIP Category",
        ],
        path.name,
    )
    crosswalk = pd.DataFrame(
        {
            "top_code": raw_crosswalk["TOP Code - TOP Title"].map(extract_top_code),
            "top_title": raw_crosswalk["TOP Code - TOP Title"].map(extract_title),
            "cip_code": raw_crosswalk["CIP Code - CIP Title"].map(extract_cip_code),
            "cip_title": raw_crosswalk["CIP Code - CIP Title"].map(extract_title),
            "cip_flag": raw_crosswalk["CIP Category"].str.strip(),
        }
    )
    crosswalk = crosswalk[crosswalk["cip_code"].str.fullmatch(r"\d{2}\.\d{4}", na=False)]
    crosswalk["top_code"] = crosswalk["top_code"].map(normalize_top_code)
    crosswalk["cip_flag"] = crosswalk["cip_flag"].str.strip()
    return crosswalk


def load_cip_lookup(crosswalk: pd.DataFrame, definitions_path: Path) -> pd.DataFrame:
    """Build one lookup table with CIP title, flag, definition, and model text."""
    definitions = load_cip_definitions(definitions_path)

    cip_lookup = (
        crosswalk[["cip_code", "cip_title", "cip_flag"]]
        .drop_duplicates("cip_code")
        .merge(definitions, on="cip_code", how="left")
        .fillna("")
    )
    cip_lookup["semantic_text"] = (
        cip_lookup["cip_title"].str.strip()
        + ". "
        + cip_lookup["cip_definition"].str.strip()
    ).str.strip()
    return cip_lookup


def load_cip_definitions(path: Path) -> pd.DataFrame:
    """Load CIP definitions from CSV or NCES CIPCode2020 HTML-in-DOC file."""
    if path.suffix.casefold() == ".csv":
        definitions = pd.read_csv(path, dtype=str).fillna("")
        require_columns(definitions, ["cip_code", "cip_definition"], path.name)
        definitions["cip_code"] = definitions["cip_code"].str.strip()
        return definitions

    raw_text = path.read_text(encoding="utf-8", errors="ignore")
    text = re.sub(r"(?i)<br\s*/?>", "\n", raw_text)
    text = re.sub(r"(?is)<[^>]+>", "", text)
    lines = [re.sub(r"\s+", " ", line).strip() for line in text.splitlines()]
    lines = [line for line in lines if line]

    rows: list[dict[str, str]] = []
    current_code: str | None = None
    current_definition: list[str] = []
    code_pattern = re.compile(r"^(\d{2}\.\d{4})\s+.+?\.")
    any_code_pattern = re.compile(r"^\d{2}(?:\.\d{2,4})?\s+.+")

    def flush_definition() -> None:
        if current_code and current_definition:
            rows.append(
                {
                    "cip_code": current_code,
                    "cip_definition": " ".join(current_definition).strip(),
                }
            )

    for line in lines:
        code_match = code_pattern.match(line)
        if code_match:
            flush_definition()
            current_code = code_match.group(1)
            current_definition = []
            continue
        if current_code is None:
            continue
        if any_code_pattern.match(line):
            flush_definition()
            current_code = None
            current_definition = []
            continue
        if line.startswith(("See also:", "Examples:", "- ")):
            continue
        if line.startswith(("A ", "An ", "Any ", "Instructional ")):
            current_definition.append(line)

    flush_definition()
    return pd.DataFrame(rows).drop_duplicates("cip_code")


def read_table(path: Path) -> pd.DataFrame:
    """Read CSV or Excel files with string columns."""
    suffix = path.suffix.casefold()
    if suffix == ".csv":
        return pd.read_csv(path, dtype=str)
    if suffix in {".xlsx", ".xls", ".xlsm"}:
        return pd.read_excel(path, dtype=str)
    raise ValueError(f"Unsupported file type: {path}")


def require_columns(
    data: pd.DataFrame,
    required_columns: list[str],
    source_name: str,
) -> None:
    """Raise a clear error when a source file is missing expected columns."""
    missing_columns = [column for column in required_columns if column not in data]
    if missing_columns:
        raise ValueError(f"{source_name} is missing columns: {missing_columns}")


def normalize_top_code(value: str) -> str:
    """Return TOP codes in the common four-dot-two format."""
    text = str(value).strip()
    match = re.search(r"\b(\d{4})\.?(\d{2})\b", text)
    if match:
        return f"{match.group(1)}.{match.group(2)}"
    if re.fullmatch(r"\d+(?:\.0+)?", text):
        whole_code = int(float(text))
        return f"{whole_code:04d}.00"
    if re.fullmatch(r"\d{1,4}", text):
        return f"{int(text):04d}.00"
    return text


def normalize_catalog(values: pd.Series) -> pd.Series:
    """Normalize catalog/course numbers for source joins."""
    return values.astype(str).str.strip().str.upper().replace({"NAN": ""})


def normalize_campus(value: str) -> str:
    """Map Campus Solutions campus abbreviations to Meta campus labels."""
    campus = str(value).strip().upper()
    campus_lookup = {
        "CITY": "City",
        "MESA": "Mesa",
        "MIRA": "Miramar",
        "MIRAMAR": "Miramar",
    }
    return campus_lookup.get(campus, str(value).strip())


def extract_top_code(value: str) -> str:
    """Extract a TOP code from a combined code-title field."""
    return normalize_top_code(value)


def extract_cip_code(value: str) -> str:
    """Extract a CIP code from a combined code-title field."""
    match = re.search(r"\b(\d{2}\.\d{4})\b", str(value))
    return match.group(1) if match else ""


def extract_title(value: str) -> str:
    """Extract the title portion from a combined code-title field."""
    parts = str(value).split(" - ", 1)
    return parts[1].strip() if len(parts) == 2 else str(value).strip()


def build_candidate_lookup(
    crosswalk: pd.DataFrame,
    allowed_flags: list[str],
) -> dict[str, list[str]]:
    """Return valid CIP candidates for each TOP code."""
    allowed = {flag.casefold() for flag in allowed_flags}
    eligible = crosswalk[crosswalk["cip_flag"].str.casefold().isin(allowed)]
    return (
        eligible.groupby("top_code")["cip_code"]
        .apply(lambda codes: sorted(set(codes)))
        .to_dict()
    )


def recommend_one_course(
    course: object,
    candidate_lookup: dict[str, list[str]],
    cip_lookup: pd.DataFrame,
    scorer: Scorer,
) -> dict[str, str | float | int | None]:
    """Recommend one CIP code and keep review fields for transparency."""
    candidate_codes = candidate_lookup.get(course.top_code, [])
    cip_metadata = cip_lookup.drop_duplicates("cip_code").set_index("cip_code")
    current_cip = str(course.current_cip).strip()

    if not candidate_codes:
        return build_output_row(
            course, [], None, None, "No valid crosswalk candidates", cip_metadata
        )
    if current_cip and current_cip in candidate_codes:
        return build_output_row(
            course,
            candidate_codes,
            current_cip,
            None,
            "CIP code already selected in Meta - no new recommendation needed",
            cip_metadata,
        )
    if len(candidate_codes) == 1:
        return build_output_row(
            course,
            candidate_codes,
            candidate_codes[0],
            None,
            "Single available option",
            cip_metadata,
        )

    course_text = join_text([course.title, course.description])
    recommended_cip, score = scorer(course.title, course_text, candidate_codes)
    return build_output_row(
        course,
        candidate_codes,
        recommended_cip,
        score,
        "Recommended by comparing Course Title + Course Description to All Valid CIP Options from Crosswalk",
        cip_metadata,
    )


def build_output_row(
    course: object,
    candidate_codes: list[str],
    recommended_cip: str | None,
    score: float | None,
    method: str,
    cip_metadata: pd.DataFrame,
) -> dict[str, str | float | int | None]:
    """Create one recommendation row."""
    if recommended_cip and recommended_cip in cip_metadata.index:
        recommended = cip_metadata.loc[recommended_cip]
        recommended_title = recommended["cip_title"]
        recommended_definition = recommended["cip_definition"]
        recommended_flag = recommended["cip_flag"]
    else:
        recommended_title = None
        recommended_definition = None
        recommended_flag = None

    confidence_flag = "Review"
    if score is None:
        confidence_flag = "Rule-based"
    elif score >= 0.35:
        confidence_flag = "Stronger semantic match"
    elif score >= 0.20:
        confidence_flag = "Moderate semantic match"

    return {
        "course_id": course.course_id,
        "college": course.college,
        "subject": course.subject,
        "catalog": course.catalog,
        "title": course.title,
        "control_number": course.control_number,
        "top_code": course.top_code,
        "top_title": course.top_title,
        "top_flag": course.top_flag,
        "sam_code": course.sam_code,
        "current_cip": course.current_cip,
        "course_description": course.description,
        "recommended_cip": recommended_cip,
        "recommended_cip_title": recommended_title,
        "recommended_cip_definition": recommended_definition,
        "recommended_cip_flag": recommended_flag,
        "candidate_count": len(candidate_codes),
        "candidate_cips": "\n".join(candidate_labels(candidate_codes, cip_metadata)),
        "similarity_score": score,
        "confidence_flag": confidence_flag,
        "recommendation_method": method,
    }


def candidate_labels(candidate_codes: list[str], cip_metadata: pd.DataFrame) -> list[str]:
    """Return display labels for candidate CIP codes."""
    labels = []
    for code in candidate_codes:
        if code in cip_metadata.index:
            row = cip_metadata.loc[code]
            labels.append(f"{code} - {row['cip_title']} [{row['cip_flag']}]")
        else:
            labels.append(code)
    return labels


def export_reviewer_workbook(
    recommendations: pd.DataFrame,
    output_path: Path,
    allowed_flags: list[str],
) -> None:
    """Export a subject-tab reviewer workbook similar to the original output."""
    review_columns = {
        "subject": "Subject",
        "catalog": "Catalog Number",
        "title": "Title",
        "control_number": "Control Number",
        "recommended_cip": "Recommended CIP Code",
        "recommended_cip_title": "Recommended CIP Title",
        "recommended_cip_definition": "Recommended CIP Description",
        "recommended_cip_flag": "Recommended CIP CTE Flag",
        "top_code": "TOP Code_Meta",
        "top_title": "TOP Code Title",
        "recommendation_method": "How CIP Was Recommended",
        "candidate_cips": "All Valid CIP Options from Crosswalk",
        "top_flag": "TOP Code CTE Flag_Meta",
        "sam_code": "SAM Code_Meta",
        "similarity_score": "Recommendation Similarity Score",
        "candidate_count": "Candidate CIP Count",
        "confidence_flag": "Confidence Flag",
        "current_cip": "Current CIP Code",
        "course_description": "Course Description",
    }
    workbook_data = recommendations.rename(columns=review_columns)
    workbook_data = workbook_data[[column for column in review_columns.values() if column in workbook_data]]

    allowed = {flag.upper() for flag in allowed_flags}
    all_records_sheet = "All CTE Courses" if "CTE" in allowed else "All Courses"
    overview = build_overview(recommendations, allowed_flags)
    cip_reference = build_cip_reference(recommendations)

    with pd.ExcelWriter(output_path, engine="openpyxl") as writer:
        overview.to_excel(writer, sheet_name="Overview", index=False, header=False)
        for subject, group in sorted(workbook_data.groupby("Subject"), key=lambda item: str(item[0])):
            group.to_excel(writer, sheet_name=safe_sheet_name(subject), index=False)
        workbook_data.to_excel(writer, sheet_name=all_records_sheet, index=False)
        cip_reference.to_excel(writer, sheet_name="CIP Reference", index=False)
        style_workbook(writer.book, all_records_sheet)


def build_overview(recommendations: pd.DataFrame, allowed_flags: list[str]) -> pd.DataFrame:
    """Build a simple overview sheet for reviewer context."""
    method_counts = recommendations["recommendation_method"].value_counts().reset_index()
    method_counts.columns = ["Recommendation Method", "Courses"]
    rows: list[list[Any]] = [
        ["Portfolio Course CIP Code Recommendations"],
        [""],
        ["Purpose"],
        ["Recommend CIP codes by filtering valid TOP-CIP candidates, then ranking candidates with course-title and course-description similarity."],
        [""],
        ["Scope"],
        [f"Allowed CIP flags: {', '.join(allowed_flags)}"],
        [f"Total courses: {len(recommendations):,}"],
        [f"Courses with semantic scores: {recommendations['similarity_score'].notna().sum():,}"],
        [""],
        ["Recommendation Method Summary"],
    ]
    rows.extend(method_counts.values.tolist())
    rows.extend(
        [
            [""],
            ["Review Notes"],
            ["Rows with low similarity scores or no valid crosswalk candidates should be reviewed manually."],
            ["This public script reproduces the structure of the reviewer workbook without including institutional data."],
        ]
    )
    return pd.DataFrame(rows)


def build_cip_reference(recommendations: pd.DataFrame) -> pd.DataFrame:
    """Build a CIP reference table from recommended CIP values."""
    rows = []
    seen_codes = set()
    for row in recommendations.itertuples(index=False):
        code = str(row.recommended_cip or "").strip()
        if not code or code == "nan" or code in seen_codes:
            continue
        seen_codes.add(code)
        rows.append(
            {
                "CIP Code": code,
                "CIP Title": row.recommended_cip_title,
                "CIP CTE Flag": row.recommended_cip_flag,
                "CIP code Description": row.recommended_cip_definition,
            }
        )
    if not rows:
        return pd.DataFrame(columns=["CIP Code", "CIP Title", "CIP CTE Flag", "CIP code Description"])
    return pd.DataFrame(rows).sort_values("CIP Code")


def safe_sheet_name(value: Any) -> str:
    """Return an Excel-safe sheet name."""
    name = re.sub(r"[\[\]:*?/\\]", "_", str(value).strip() or "Blank")
    return name[:31]


def style_workbook(workbook: Any, all_records_sheet: str) -> None:
    """Apply light reviewer-workbook formatting."""
    green_fill = PatternFill(fill_type="solid", start_color="E2F0D9", end_color="E2F0D9")

    for worksheet in workbook.worksheets:
        if worksheet.title == "Overview":
            worksheet["A1"].font = Font(size=16, bold=True)
            worksheet.column_dimensions["A"].width = 110
            continue

        worksheet.freeze_panes = "E2" if worksheet.title != "CIP Reference" else "A2"
        worksheet.auto_filter.ref = worksheet.dimensions

        for cell in worksheet[1]:
            cell.font = Font(bold=True)
            cell.alignment = Alignment(wrap_text=True, vertical="top")

        for column_index in range(1, worksheet.max_column + 1):
            header = str(worksheet.cell(row=1, column=column_index).value or "")
            width = min(max(len(header) + 3, 12), 60)
            if header in {"Recommended CIP Description", "All Valid CIP Options from Crosswalk"}:
                width = 70
            if header == "How CIP Was Recommended":
                width = 55
            worksheet.column_dimensions[get_column_letter(column_index)].width = width

            if header.startswith("Recommended CIP"):
                for row_index in range(1, worksheet.max_row + 1):
                    worksheet.cell(row=row_index, column=column_index).fill = green_fill

        for row in worksheet.iter_rows():
            for cell in row:
                if isinstance(cell.value, str) and "\n" in cell.value:
                    cell.alignment = Alignment(wrap_text=True, vertical="top")

        if worksheet.title not in {"Overview", "CIP Reference", all_records_sheet}:
            start_column = worksheet.max_column + 2
            worksheet.cell(1, start_column, "Back to Overview").hyperlink = "#'Overview'!A1"
            worksheet.cell(1, start_column).style = "Hyperlink"
            worksheet.cell(1, start_column + 1, "Open CIP Reference").hyperlink = "#'CIP Reference'!A1"
            worksheet.cell(1, start_column + 1).style = "Hyperlink"
            worksheet.cell(1, start_column + 2, f"Open {all_records_sheet}").hyperlink = f"#'{all_records_sheet}'!A1"
            worksheet.cell(1, start_column + 2).style = "Hyperlink"


def join_text(values: list[str]) -> str:
    """Join non-empty text fields."""
    return " ".join(value.strip() for value in values if value and value.strip())


def build_scorer(
    cip_lookup: pd.DataFrame,
    model_name: str,
    use_transformer: bool,
) -> Scorer:
    """Build a sentence-transformer scorer, falling back to TF-IDF."""
    if use_transformer:
        try:
            return build_sentence_transformer_scorer(cip_lookup, model_name)
        except Exception as error:
            print(f"Sentence-transformers unavailable; using TF-IDF. Detail: {error}")
    return build_tfidf_scorer(cip_lookup)


def build_sentence_transformer_scorer(
    cip_lookup: pd.DataFrame,
    model_name: str,
) -> Scorer:
    """Build a dense embedding scorer using sentence-transformers."""
    from sentence_transformers import SentenceTransformer, util

    model = SentenceTransformer(model_name)
    cip_codes = cip_lookup["cip_code"].tolist()
    code_to_index = {code: index for index, code in enumerate(cip_codes)}

    title_embeddings = model.encode(
        cip_lookup["cip_title"].tolist(),
        convert_to_tensor=True,
        normalize_embeddings=True,
    )
    full_text_embeddings = model.encode(
        cip_lookup["semantic_text"].tolist(),
        convert_to_tensor=True,
        normalize_embeddings=True,
    )

    def score(
        title: str,
        full_text: str,
        candidate_codes: list[str],
    ) -> tuple[str | None, float | None]:
        valid_codes = [code for code in candidate_codes if code in code_to_index]
        if not valid_codes:
            return None, None

        indexes = [code_to_index[code] for code in valid_codes]
        title_embedding = model.encode(
            title,
            convert_to_tensor=True,
            normalize_embeddings=True,
        )
        full_text_embedding = model.encode(
            full_text,
            convert_to_tensor=True,
            normalize_embeddings=True,
        )
        title_scores = util.cos_sim(title_embedding, title_embeddings[indexes])
        full_text_scores = util.cos_sim(full_text_embedding, full_text_embeddings[indexes])
        blended_scores = (
            TITLE_WEIGHT * title_scores[0].cpu().numpy()
            + FULL_TEXT_WEIGHT * full_text_scores[0].cpu().numpy()
        )
        best_index = int(np.argmax(blended_scores))
        return valid_codes[best_index], float(blended_scores[best_index])

    return score


def build_tfidf_scorer(cip_lookup: pd.DataFrame) -> Scorer:
    """Build a TF-IDF scorer for offline or lightweight runs."""
    cip_text = cip_lookup.drop_duplicates("cip_code").set_index("cip_code")

    def score(
        title: str,
        full_text: str,
        candidate_codes: list[str],
    ) -> tuple[str | None, float | None]:
        valid_codes = [code for code in candidate_codes if code in cip_text.index]
        if not valid_codes:
            return None, None

        candidate_titles = cip_text.loc[valid_codes, "cip_title"].tolist()
        candidate_texts = cip_text.loc[valid_codes, "semantic_text"].tolist()
        title_scores = tfidf_similarity(title, candidate_titles)
        full_text_scores = tfidf_similarity(full_text, candidate_texts)
        blended_scores = TITLE_WEIGHT * title_scores + FULL_TEXT_WEIGHT * full_text_scores
        best_index = int(np.argmax(blended_scores))
        return valid_codes[best_index], float(blended_scores[best_index])

    return score


def tfidf_similarity(query: str, documents: list[str]) -> np.ndarray:
    """Return cosine similarity between one query and several documents."""
    matrix = TfidfVectorizer(stop_words="english").fit_transform([query, *documents])
    return cosine_similarity(matrix[0:1], matrix[1:]).ravel()


if __name__ == "__main__":
    main()
