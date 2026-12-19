# Phase 1 audit scripts

No model downloads. Run from the repository root:

```sh
python experiments/audit_v2/reproduce_foreground.py   # 58-move table, pair-bootstrap CIs, strata
python experiments/audit_v2/check_manuscript_tables.py > experiments/audit_v2/results/manuscript_tables.csv
python experiments/audit_v2/signed_bias.py            # under-enlargement diagnostic
python experiments/audit_v2/heteroscedasticity.py     # Phase 3: compression vs correlation-decay test
python -m pytest test_audit_reproduction.py test_packaging.py test_formulation_v2.py
```

Findings: [docs/v2/PHASE1_AUDIT.md](../../docs/v2/PHASE1_AUDIT.md).
