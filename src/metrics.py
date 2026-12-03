"""Corpus-level edit-distance metrics."""
def edit_distance(a,b):
    prev=list(range(len(b)+1))
    for i,x in enumerate(a,1):
        cur=[i]
        for j,y in enumerate(b,1): cur.append(min(cur[-1]+1,prev[j]+1,prev[j-1]+(x!=y)))
        prev=cur
    return prev[-1]

def batch_metrics(refs,hyps,target='text'):
    errors=units=word_errors=words=char_errors=chars=0
    for ref,hyp in zip(refs,hyps):
        if target=='phoneme':
            errors+=edit_distance(ref,hyp); units+=max(1,len(ref))
        else:
            r=ref.split(); h=hyp.split(); word_errors+=edit_distance(r,h); words+=max(1,len(r))
            rr=list(ref.replace(' ','')); hh=list(hyp.replace(' ','')); char_errors+=edit_distance(rr,hh); chars+=max(1,len(rr))
    if target=='phoneme': return {'per':errors/units}
    return {'wer':word_errors/words,'cer':char_errors/chars}
