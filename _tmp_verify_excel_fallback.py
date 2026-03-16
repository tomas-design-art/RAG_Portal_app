import analysis
from pathlib import Path

analysis._init_session()
p = Path('data/new/dummy_incidence_1000rows.xlsx')
raw = p.read_bytes()
primary_df, meta = analysis._semantic_restore_excel(raw, 'openpyxl', p.name)
# UIの実登録に近い状態(kind=excel, sheetsなし)を再現
entry = {'kind':'excel','data':primary_df,'name':p.name,'metadata':meta,'schema_memory':analysis._infer_schema_memory({'kind':'excel','data':primary_df,'name':p.name,'sheets':{'_primary':primary_df}})}
qp = analysis._build_query_plan('strategy suggestion', entry, forced_intent='strategy_suggest')
res = analysis._execute_query_plan(qp, entry)
print('used_sheet', res.get('used_sheet'))
print('warnings', res.get('warnings'))
print('used_value_col', res.get('used_value_col'))
print('python_topn_len', len(res.get('python_topn', [])))
print('strategy_metric_type', res.get('strategy_metric_type'))
print('evidence_level', res.get('strategy_evidence_level'))
ans = analysis._render_answer('strategy suggestion', qp, res, analysis_mode='medical')
print('has_ranking_lack_text', 'ランキング根拠が不足しています。' in ans)
