import pandas as pd
p = r'data/new/dummy_incidence_1000rows.xlsx'
for s in pd.ExcelFile(p).sheet_names:
    df = pd.read_excel(p, sheet_name=s)
    print('\n===', s, '===')
    print('shape', df.shape)
    print(df.dtypes.to_dict())
    print('head_cols', list(df.columns))
    num = df.select_dtypes(include='number').columns.tolist()
    print('num_cols', num)
