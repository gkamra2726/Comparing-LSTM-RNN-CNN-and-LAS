"""Build a comparison CSV/Markdown from completed model-task runs."""
import argparse, json
from pathlib import Path

def main():
    p=argparse.ArgumentParser()
    p.add_argument('--results',default='outputs')
    p.add_argument('--targets',nargs='+',default=['text'])
    args=p.parse_args()
    result_dir=Path(args.results)
    models=('rnn','lstm','cnn','las')
    rows=[]
    for target in args.targets:
        for model in models:
            path=result_dir/f'{model}_{target}_test_metrics.json'
            if not path.exists(): continue
            m=json.loads(path.read_text())
            row={'Target':target,'Model':model.upper(),'Loss':round(m['loss'],4),'Parameters':m['parameter_count'],'Best epoch':m['best_epoch'],'Training time (s)':m['training_time_sec']}
            if target=='text': row.update({'WER (%)':round(100*m['wer'],2),'CER (%)':round(100*m['cer'],2)})
            else: row.update({'PER (%)':round(100*m['per'],2)})
            rows.append(row)
    if not rows: raise SystemExit(f'No test metrics found in {result_dir}. Train at least one model first.')
    result_dir.mkdir(parents=True,exist_ok=True)
    import csv
    with (result_dir/'comparison.csv').open('w',newline='',encoding='utf-8') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)
    with (result_dir/'comparison.md').open('w',encoding='utf-8') as f:
        f.write('| '+' | '.join(rows[0])+' |\n| '+' | '.join(['---']*len(rows[0]))+' |\n')
        for r in rows: f.write('| '+' | '.join(str(v) for v in r.values())+' |\n')
    print((result_dir/'comparison.md').read_text())

if __name__=='__main__': main()
