# CIP Code Recommendation Project

This portfolio project shows how I used NLP and text similarity to recommend
course CIP codes from course titles and descriptions.

Open `documentation.html` for the workflow explanation, model logic, and a
preview of the final output format.

Run the script with your own local files:

```bash
python cip_recommender.py \
  --meta-courses "path/to/Active Courses Credit Colleges_TOP_CIP_with_TOP_CTE_Flag.xlsx" \
  --course-descriptions "path/to/X_CM_CATALOG_DESCR.csv" \
  --crosswalk "path/to/Lookup_ Revised Code Crosswalk_TOP-CIP Crosswalk_Table.csv" \
  --cip-definitions "path/to/CIPCode2020.doc" \
  --output city_cte_cip_recommendations_review.xlsx \
  --allowed-flags CTE Both \
  --college City \
  --course-top-flag CTE
```

No institutional data is included in this folder.

Use an `.xlsx` output path to create a subject-tab reviewer workbook similar to
the original college-level files. Use a `.csv` output path for a flat export.
