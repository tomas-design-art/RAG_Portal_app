import io
import pandas as pd
import analysis
from pathlib import Path

analysis._init_session()
p = Path('data/new/dummy_incidence_1000rows.xlsx')
raw = p.read_bytes()
engine = 'openpyxl'
primary_df, meta = analysis._semantic_restore_excel(raw, engine, p.name)
book = pd.read_excel(io.BytesIO(raw), sheet_name=None, engine=engine)
all_sheets = {}
for sn, sdf in book.items():
    t = sdf.copy()
    t.columns = [str(c).strip() for c in t.columns]
    all_sheets[str(sn)] = t

ds = {'kind':'excel','data':primary_df,'name':p.name,'metadata':meta,'sheets':all_sheets}
ds['schema_memory'] = analysis._infer_schema_memory(ds)
qp = analysis._build_query_plan('strategy suggestion', ds, forced_intent='strategy_suggest')
res = analysis._execute_query_plan(qp, ds)
print('used_sheet', res.get('used_sheet'))
print('used_value_col', res.get('used_value_col'))
print('strategy_metric_type', res.get('strategy_metric_type'))
print('metric_switch_status', res.get('metric_switch_status'))
print('python_topn_len', len(res.get('python_topn', [])))
print('evidence_level', res.get('strategy_evidence_level'))
ans = analysis._render_answer('strategy suggestion', qp, res, analysis_mode='medical')
print('has_ranking_lack_text', 'ランキング根拠が不足しています。' in ans)
