# #1575 runs (Apple M6, Metal; batch.sh 4, quiet-ish machine: load average ~4 from other slots)

The measured answer of each run (after the test's warm-up answer). "stream setup": device = the device flow's setup (`device flow for a stream`),
host = the prefetch's prompt-cache read (`host flow caches for a stream`). "flow runs queued": per later chunk, the estimator / flow runs whose
wait exceeded their device time by more than 2 ms.

| case | mode | runs | first audio s | all audio s | stream setup ms | first chunk ms | later 50-frame chunks ms (mean) | their device ms (mean) | flow runs queued >2 ms / chunk | words |
|---|---|---|---|---|---|---|---|---|---|---|
| alone | device | 4 | 0.86-1.20 | 6.67-6.77 | 425.40-873.30 | 122.80-134.20 | 126-298 (157) | 132 | 0.0 of 1 | 62 of 62 words |
| alone | host | 4 | 0.86-1.09 | 7.06-7.59 | 345.60-685.50 | 201.20-246.40 | 163-733 (296) | 183 | 1.3 of 10 | 62 of 62 words |
| beside | device | 4 | 0.94-1.02 | 9.75-10.01 | 269.40-694.60 | 140.40-155.10 | 130-343 (181) | 144 | 0.0 of 1 | 62 of 62 words |
| beside | host | 4 | 0.99-1.03 | 9.90-10.42 | 278.20-615.80 | 221.70-285.70 | 155-715 (368) | 206 | 3.5 of 10 | 62 of 62 words |
