# Calibration text of the model feed

`wikitext-2-train-600k.txt` is the text `feedtool build` computes importance matrices from for feed variants with `"calibrate": true`
(docs/model-feed.md "Feed models", #1376): the first 617,650 bytes of the **train** split of WikiText-2 (raw, v1), whole articles
(it ends before the first top-level heading after 600,000 bytes). The rows of `Salesforce/wikitext`
`wikitext-2-raw-v1/train-00000-of-00001.parquet` are joined as they are (each row keeps its line break).
SHA-256: `3aa757a2f658aebdccf71e9efad3424bbbfe6b61b656c264f0ffedb8c7728263`.

The feed's quality check (`tools/model-feed/quality/quality-check.py`, #1368) scores the WikiText-2 **test** split, which this text does
not contain. Manifests record the file name, its SHA-256 and the chunks used (`provenance.converter.options`), so changing the text
changes the packages it builds: rebuild and re-check the calibrated variants after an edit.

WikiText (Stephen Merity, Caiming Xiong, James Bradbury, Richard Socher: "Pointer Sentinel Mixture Models", 2016) is derived from
Wikipedia articles and licensed under the Creative Commons Attribution-ShareAlike 3.0 Unported license
(https://creativecommons.org/licenses/by-sa/3.0/); this excerpt is unmodified and shared under the same license.
