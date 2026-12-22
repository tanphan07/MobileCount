"""Report exact image overlap and category overlap; no automatic destructive edits."""
import argparse,hashlib,json
from collections import Counter
from .data import read_manifest

def main():
    p=argparse.ArgumentParser(); p.add_argument('--train',nargs='+',required=True); p.add_argument('--val',nargs='+',required=True); p.add_argument('--hash-images',action='store_true'); a=p.parse_args()
    tr,va=read_manifest(a.train),read_manifest(a.val)
    def summarize(records):
        return {'images':len(records),'objects':sum(len(r['objects']) for r in records),'sources':dict(Counter(r['source'] for r in records)), 'mixed_scenes':sum(len(set(o['category'] for o in r['objects']))>1 for r in records)}
    keys=lambda records:{(r['source'],r['id']) for r in records}
    cats=lambda records:{(r['source'],o['category']) for r in records for o in r['objects']}
    ct,cv=cats(tr),cats(va); overlap=keys(tr)&keys(va)
    result=dict(train=summarize(tr),val=summarize(va),overlap_ids=len(overlap),shared_source_categories=len(ct&cv),val_only_source_categories=len(cv-ct))
    if a.hash_images:
        def hashes(records):
            return {hashlib.sha256(open(r['image'],'rb').read()).hexdigest() for r in records}
        result['overlap_exact_image_sha256']=len(hashes(tr)&hashes(va))
    print(json.dumps(result,indent=2))
    if overlap or result.get('overlap_exact_image_sha256',0): raise SystemExit('Split leakage: exact overlap detected.')
if __name__=='__main__': main()
