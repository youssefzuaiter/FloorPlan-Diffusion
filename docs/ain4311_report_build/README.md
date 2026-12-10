# AIN 4311 report builder

Generates the course report (sections 1-10, headings of 11-13) into the Word template. Sections 1-4 were written on 2026-10-22 and
rebuilt to match the submitted PDF of 2026-10-23; sections 5-10 were written on 2026-11-12.

    python3 -m venv venv && ./venv/bin/pip install lxml matplotlib numpy pillow defusedxml
    mkdir -p tpl figs && unzip -q "<template>.docx" -d tpl/unpacked
    cp assets/gantt.png figs/          # Gantt chart image of the submitted report (the Gantt table of content.py is no longer used)
    ./venv/bin/python figs.py figs     # figures 1-9
    ./venv/bin/python figs2.py figs    # figures 10-15 (read results_data.py)
    ./venv/bin/python build_docx.py tpl/unpacked figs out/report.docx
    osascript word_export.scpt "$PWD/out/report.docx" "$PWD/out/report.pdf"   # Word updates the TOC and the lists, saves docx and PDF
    ./venv/bin/python search_data.py out/AIN_4311_literature_screening_log.csv

- `content.py`: text, tables and references of sections 1-4. Small markup: **bold**, __italic__, [#Key] citation, {ref:label}, _{sub}, ^{sup}.
- `content2.py`: sections 5-7. `content3.py`: sections 8-10 and the texts of 12.2 and 12.3 (needs outputs/diagnose/real_baselines.json).
- `results_data.py`: every measured number of sections 7-10 (copied from the Colab logs of 28-30 Oct 2026, see docs/sampler_diagnosis_2026-10-29.md)
  and the statistics computed from it (Wilson, bootstrap, Fisher z). Run it to print the statistics.
- `plan_data.py`: activities, critical-path calculation, risks. `search_data.py`: the 18 queries and 105 screened records.
- `figs.py`: figures 1-9. `figs2.py`: figures 10-15. `build_docx.py`: fills the template (front matter, AI declaration form, abbreviations, sections, references).
- The AI declaration form is built without date and signature: the student dates and signs it.
