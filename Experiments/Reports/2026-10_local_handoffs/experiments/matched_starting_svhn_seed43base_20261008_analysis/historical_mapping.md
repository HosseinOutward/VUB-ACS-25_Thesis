### Historical O/S mapping check

The new O and recommended S medians reproduce all retained historical joint-prior,
rANS and raw-WMAPE stage values at the original table's rounding precision: **18/18
stage metrics** (nine per method). The exact deleted weight bytes cannot be checked;
this establishes numerical reproduction of the retained tables, not bytewise historical
weight identity. The new F/O/S/T comparison itself uses the retained rebuilt starting
model and saved target/SI, and is fully matched under its stated T projection.

| Method | Historical final WMAPE % | New median WMAPE % | Historical final full-SI rANS | New median full-SI rANS | Historical final refitted prior | New median refitted prior |
|---|---:|---:|---:|---:|---:|---:|
| O | 44.50 | 44.503628 | 0.604181 | 0.604181 | 0.599014 | 0.599014 |
| S_tau025 | 41.67 | 41.671929 | 0.620495 | 0.620495 | 0.614682 | 0.614682 |

Historical headline RD gaps were symmetric two-direction summaries; the new square and
paired-seed tables below show directed `rd_curve_gap(row, column)` percentages. Their
percentage denominators differ. Recomputing the symmetric S/O summary gives **-2.600822%**
on the new median curves and **-3.561264%** as the median of the three symmetric paired gaps,
reproducing the report's **−2.60% / −3.56%** at retained precision.
