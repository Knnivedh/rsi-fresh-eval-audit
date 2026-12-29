# Double-Blind Submission Checklist (`paper/main.tex` & Anonymous Mirror)

Before uploading a PDF to ICLR / ICML / NeurIPS workshops (or any double-blind track):

- [ ] Remove author name (`K N Nivedh Bhat`), affiliation (`IIIT Dharwad`), personal email, ORCID, and acknowledgments from `paper/main.tex`.
- [ ] Replace `https://github.com/Knnivedh/rsi-fresh-eval-audit` with an **Anonymous GitHub** link (`https://anonymous.4open.science/r/...`) or upload an anonymized supplementary `.zip`.
- [ ] Strip identifying strings from `CITATION.cff`, `LICENSE`, `README.md`, and `paper/build_docx_v4.py` inside the anonymous mirror.
- [ ] Remove OSF ID (`7mxz4`, a failed registration attempt — not a preregistration) if it resolves to your public profile.
- [ ] Strip PDF metadata (`Author`, `Creator`, `Title` if needed) via `exiftool -all= main.pdf` and verify with `pdfinfo main.pdf`.
- [ ] Compile `main.tex` with the target official style file (`iclr2027_conference.sty`, `icml2026.sty`, `neurips_2026.sty`, or `dmlr2e.sty`) and verify **0 overfull `\hbox`**, **0 undefined refs**, and **mandatory AI-use disclosure** included.
- [ ] Confirm workshop dual-submission / preprint policy (e.g., third-person self-citation of preprints, no concurrent archival review conflicts).
