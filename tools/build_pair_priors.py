"""Genome-wide pair-prior lookup for Opal v2 users (features str7 = STRING v12 combined >= 700, par20/pid = Ensembl paralog identity).
Same mapping code as opal-bench prepare/legacy/make_bench_table.py; keeps every human pair with STRING >= 700 or any Ensembl paralogy.
Outputs gene_pair_priors.csv.gz (key, string, para_id; key = sorted current NCBI symbols) and gene_synonyms.csv.gz (alias, symbol; unique aliases).
Usage: python tools/build_pair_priors.py OUT_DIR SOURCE_DIR
SOURCE_DIR must hold gene_info.gz (NCBI Gene), string_info.txt.gz and string_detailed.txt.gz (STRING v12, human) and hs_paralogs.tsv.gz (Ensembl Compara paralogs)."""
import numpy as np, pandas as pd, collections, sys
if len(sys.argv) != 3: sys.exit(__doc__)
P=sys.argv[2].rstrip('/\\')+'/'
gi=pd.read_csv(P+'gene_info.gz',sep='\t',usecols=['Symbol','Synonyms','dbXrefs']); cur=set(gi.Symbol); syn=collections.defaultdict(set)
for s,y in zip(gi.Symbol,gi.Synonyms):
    if y!='-':
        for t in y.split('|'): syn[t].add(s)
norm=lambda g: g if g in cur else (next(iter(syn[g])) if len(syn.get(g,()))==1 else g)
info=pd.read_csv(P+'string_info.txt.gz',sep='\t',usecols=[0,1]); info.columns=['id','name']; id2=dict(zip(info.id,info.name.map(norm))); S={}
for ch in pd.read_csv(P+'string_detailed.txt.gz',sep=' ',usecols=['protein1','protein2','combined_score'],chunksize=3_000_000):
    ch=ch[ch.combined_score>=700]; x=ch.protein1.map(id2).astype(str).values; z=ch.protein2.map(id2).astype(str).values
    uu=np.where(x<z,np.char.add(np.char.add(x,'|'),z),np.char.add(np.char.add(z,'|'),x))
    for k,v in zip(uu,ch.combined_score.values): S[k]=max(v,S.get(k,0))
e2s={}
for s,x in zip(gi.Symbol,gi.dbXrefs):
    for t in x.split('|'):
        if t.startswith('Ensembl:'): e2s[t[8:]]=s
H=pd.read_csv(P+'hs_paralogs.tsv.gz',sep='\t',usecols=['gene_stable_id','identity','homology_type','homology_gene_stable_id','homology_identity'])
H['x']=H.gene_stable_id.map(e2s); H['z']=H.homology_gene_stable_id.map(e2s); H=H.dropna(subset=['x','z'])
H['u']=np.where(H.x<H.z,H.x+'|'+H.z,H.z+'|'+H.x); H['idmin']=np.minimum(H.identity,H.homology_identity); pid=H.groupby('u').idmin.max()
keys=sorted(set(S)|set(pid.index)); PR=pd.DataFrame({'key':keys}); PR['string']=PR.key.map(S).fillna(0).astype(int); PR['para_id']=PR.key.map(pid).fillna(0).round(2)
PR=PR[PR.key.str.split('|').str[0]!=PR.key.str.split('|').str[1]]
PR.to_csv(sys.argv[1]+'/gene_pair_priors.csv.gz',index=False)
SY=pd.DataFrame([(a,next(iter(s))) for a,s in syn.items() if len(s)==1 and a not in cur],columns=['alias','symbol']); SY.to_csv(sys.argv[1]+'/gene_synonyms.csv.gz',index=False)
print(len(PR),'pairs; string>=700',int((PR.string>=700).sum()),'paralog',int((PR.para_id>0).sum()),'aliases',len(SY))
