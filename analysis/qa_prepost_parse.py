import openpyxl, csv, re, json

wb = openpyxl.load_workbook('QA_file.xlsx', data_only=True)
ws = wb['AT fmap 0.2 cutoff Pre-post']
maxcol = ws.max_column
subs = [ws.cell(row=7, column=c).value for c in range(4, maxcol + 1)]
subs = [s for s in subs if s]
ncols = len(subs)

rest_run_rows = {
    'nf1': list(range(21, 25)),   # nf_rest_run1..4 under nf1 section
    'nf2': list(range(34, 38)),   # nf_rest_run1..4 under nf2 section
}

def parse_cell(v):
    if v is None:
        return {'status': None, 'mean_fd': None, 'raw': None}
    text = str(v).strip()
    if text == '':
        return {'status': None, 'mean_fd': None, 'raw': None}
    if 'not collected' in text.lower():
        return {'status': 'Not Collected', 'mean_fd': None, 'raw': text}
    m = re.search(r'\(([\d.]+),\s*([\d.]+),\s*([\d.]+)\)', text)
    mean_fd = float(m.group(2)) if m else None
    status_line = text.split('\n')[0].strip()
    return {'status': status_line, 'mean_fd': mean_fd, 'raw': text.replace('\n', ' ')}

summary = {}
for i, sub in enumerate(subs):
    col = 4 + i
    entry = {'nf1_runs': [], 'nf2_runs': []}
    for sess, rows in rest_run_rows.items():
        for r in rows:
            v = ws.cell(row=r, column=col).value
            parsed = parse_cell(v)
            entry[f'{sess}_runs'].append(parsed)
    summary[sub] = entry

def usable(parsed_list):
    return [p for p in parsed_list if p['status'] not in (None, 'Not Collected')]

def passed(parsed_list):
    return [p for p in parsed_list if p['status'] and p['status'].lower().startswith('pass')]

rows_out = []
for sub, entry in summary.items():
    nf1_usable = usable(entry['nf1_runs'])
    nf2_usable = usable(entry['nf2_runs'])
    nf1_pass = passed(entry['nf1_runs'])
    nf2_pass = passed(entry['nf2_runs'])
    nf1_mean_fds = [p['mean_fd'] for p in nf1_usable if p['mean_fd'] is not None]
    nf2_mean_fds = [p['mean_fd'] for p in nf2_usable if p['mean_fd'] is not None]
    rows_out.append({
        'subject': sub,
        'nf1_runs_collected': len(nf1_usable),
        'nf1_runs_pass': len(nf1_pass),
        'nf1_mean_fd_avg': round(sum(nf1_mean_fds)/len(nf1_mean_fds), 3) if nf1_mean_fds else '',
        'nf2_runs_collected': len(nf2_usable),
        'nf2_runs_pass': len(nf2_pass),
        'nf2_mean_fd_avg': round(sum(nf2_mean_fds)/len(nf2_mean_fds), 3) if nf2_mean_fds else '',
        'eligible_prepost_fc': (len(nf1_pass) >= 1 and len(nf2_pass) >= 1),
    })

with open('qa_prepost_summary.csv', 'w', newline='') as f:
    w = csv.DictWriter(f, fieldnames=list(rows_out[0].keys()))
    w.writeheader()
    w.writerows(rows_out)

eligible = [r['subject'] for r in rows_out if r['eligible_prepost_fc']]
nf2_missing = [r['subject'] for r in rows_out if r['nf2_runs_collected'] == 0]

print('Total subjects in QA sheet:', len(rows_out))
print('Eligible for pre/post FC (>=1 passing nf1 rest run AND >=1 passing nf2 rest run):', len(eligible))
print(eligible)
print()
print('Subjects with NO nf2 resting runs collected at all:', len(nf2_missing))
print(nf2_missing)
