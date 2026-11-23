"""Extract mitral regurgitation grade from index echo report free text (Comment / Final_Dx)."""
import pandas as pd, re
d=pd.read_pickle('data/dataset_full.pkl'); a=pd.read_pickle('data/analysis.pkl')
d=d[~d.MRN.duplicated()].set_index('MRN').loc[a.MRN]
txt=(d.Comment.fillna('').astype(str)+' || '+d.Final_Dx.fillna('').astype(str))
G=['trivial','mild','moderate','severe']; roman={'i':'mild','ii':'moderate','iii':'moderate','iv':'severe'}
W=r'(trivial|tivial|mild|moderate|severe)'
def mr(t):
    t=t.lower().replace('tivial','trivial').replace('regurgigtation','regurgitation').replace('regurgitaiton','regurgitation')
    if len(t.strip())<5: return None
    found=set()
    for m in re.finditer(W+r'(?:\s*(?:to|-|~)\s*'+W+r')?\s+(?:eccentric\s+)?(?:mitral regurgitation|mr\b)',t): found.add(m.group(2) or m.group(1))
    for m in re.finditer(r'(?:mitral regurgitation|\bmr),?\s*(?:\(|grade\s*)?'+W+r'(?:\s*(?:to|-|~)\s*'+W+r')?',t): found.add(m.group(2) or m.group(1))
    for m in re.finditer(W+r'(?:\s*(?:to|-|~)\s*'+W+r')?\s+mitral\s*(?:and|,)\s*(?:tricuspid|aortic)\s*regurgitation',t): found.add(m.group(2) or m.group(1))
    for m in re.finditer(r'mitral regurgitation,?\s*(?:grade\s*)?g?\s*(i{1,3}|iv)(?:\s*[~\-/to]+\s*(i{1,3}|iv))?\s*/\s*iv',t): found.add(roman[m.group(2) or m.group(1)])
    for m in re.finditer(W+r'(?:\s*(?:to|-|~)\s*'+W+r')?(?:\s+diastolic)?\s+(?:[a-z]{2},\s*)*mr\b',t): found.add(m.group(2) or m.group(1))
    for m in re.finditer(W+r'\s*\(g(i{1,3}|iv)\)\s*mr\b',t): found.add(m.group(1))
    if found: return max(found,key=G.index)
    if re.search(r'mitral regurg|\bmr\b',t): return 'unspecified'
    return 'none'
d['mr']=txt.apply(mr); d['group']=a.group.values
out=d[['group','mr']]; out.to_pickle('out/mr_grade.pkl')
print(out.mr.value_counts(dropna=False))
for s in txt[out.mr=='unspecified'].head(8):
    t=s.lower(); print('>>',[t[max(0,j-60):j+50] for j in [m.start() for m in re.finditer(r'mitral regurg|\bmr\b',t)]][:1])
