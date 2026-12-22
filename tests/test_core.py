import numpy as np
import pytest
import torch
from PIL import Image
from mobilecount.model import MobileCount
from mobilecount.geometry import letterbox,targets,decode
from mobilecount.losses import counting_loss
from mobilecount.prepare import mixcount_row
from mobilecount.metrics import point_matches

torch.set_num_threads(2)

def test_model_backward_and_cached_equivalence():
    m=MobileCount(channels=24,density=True); x=torch.randn(2,3,128,128); e=torch.randn(2,3,64,64)
    o=m(x,e); assert o['heatmap'].shape==(2,1,32,32); assert o['offset'].shape==(2,2,32,32)
    g,_=targets([(5.,10.)],(1,1,0,0,128,128),128); gt={k:v.repeat(2,1,1,1) for k,v in g.items()}; loss,_=counting_loss(o,gt); loss.backward(); assert torch.isfinite(loss)
    m.eval()
    with torch.no_grad():
        a=m(x,e); b=m.count(x,m.encode_exemplar(e)); torch.testing.assert_close(a['heatmap'],b['heatmap'])


def test_convnext_dinov3_cross_attn_verifier_and_cached_equivalence():
    m=MobileCount(
        channels=32, density=True, matching='cross_attn',
        backbone='convnext_tiny_dinov3', feature_norm='group', verify=True,
    )
    x=torch.randn(2,3,128,128); e=torch.randn(2,3,96,96)
    o=m(x,e)
    assert o['heatmap'].shape==(2,1,32,32)
    assert o['offset'].shape==(2,2,32,32)
    assert o['density'].shape==(2,1,32,32)
    g,_=targets([(5.,10.)],(1,1,0,0,128,128),128)
    gt={k:v.repeat(2,1,1,1) for k,v in g.items()}
    loss,_=counting_loss(o,gt,density_weight=0.5,count_weight=0.1,empty_divisor=1024.)
    loss.backward(); assert torch.isfinite(loss)
    m.eval()
    with torch.no_grad():
        protos=m.encode_exemplar(e)
        assert len(protos)==4 and protos[0].shape==(2,32,1,1) and protos[3].shape==(2,32,3,3)
        a=m(x,e); b=m.count(x,protos)
        torch.testing.assert_close(a['heatmap'],b['heatmap'])
        torch.testing.assert_close(a['offset'],b['offset'])


@pytest.mark.parametrize('backbone', ['mobilenet_v3_large', 'mobilenet_v4_conv_medium', 'mobilenet_v4_conv_large'])
def test_frozen_backbone_statistics_and_separate_exemplar_statistics(backbone):
    model = MobileCount(channels=24, backbone=backbone, feature_norm='frozen_backbone').eval().train()
    backbone_norms = [m for m in model.backbone.modules() if isinstance(m, torch.nn.BatchNorm2d)]
    assert backbone_norms
    assert all(not norm.training for norm in backbone_norms)
    backbone_stats = [norm.running_mean.clone() for norm in backbone_norms]
    image = torch.randn(2, 3, 128, 128)
    exemplar = torch.randn(2, 3, 64, 64) + 2
    image_norms = [projection[1] for projection in model.projections]

    prototypes = model.encode_exemplar(exemplar)
    assert all(norm.num_batches_tracked.item() == 1 for norm in model.exemplar_norms)
    assert all(norm.num_batches_tracked.item() == 0 for norm in image_norms)
    outputs = model.count(image, prototypes)
    assert outputs['heatmap'].shape == (2, 1, 32, 32)
    assert outputs['offset'].shape == (2, 2, 32, 32)
    outputs['heatmap'].mean().backward()
    assert backbone_norms[0].weight.grad is not None
    assert all(norm.num_batches_tracked.item() == 1 for norm in image_norms)
    for norm, previous in zip(backbone_norms, backbone_stats):
        torch.testing.assert_close(norm.running_mean, previous, rtol=0, atol=0)

    model.eval()
    with torch.no_grad():
        full = model(image, exemplar)
        cached = model.count(image, model.encode_exemplar(exemplar))
    for name in full:
        torch.testing.assert_close(full[name], cached[name])

def test_geometry_roundtrip_and_density_collision():
    _,meta=letterbox(Image.new('RGB',(200,100)),128)
    pts=[(20.,30.),(120.,60.)]; gt,coll=targets(pts,meta,128); assert coll==0
    o={'heatmap':torch.where(gt['heatmap']==1,torch.tensor(10.),torch.tensor(-10.)).unsqueeze(0),'offset':gt['offset'].unsqueeze(0)}
    p=decode(o,meta); assert point_matches(p[:,:2],pts,.001)==2
    gt,coll=targets([(20,30),(20.1,30.1)],meta,128); assert coll==1; assert abs(gt['density'].sum().item()-2)<1e-5

def test_mixcount_groups():
    im=Image.new('RGB',(100,100)); row={'image':im,'file_name':'scene','class_names':['wood','steel'],'class_counts':[2,1],'total_count':3,'objects':{'bbox':[[1,1,5,5],[10,10,4,6],[20,20,6,8]],'category':[0,0,1],'global_category_id':[11,11,22]}}
    _,r=mixcount_row(row); assert r['exhaustive']; assert [x['category'] for x in r['objects']]==['global:11','global:11','global:22']; assert r['objects'][0]['point']==[3.5,3.5]

def test_empty_loss():
    g,_=targets([],(1,1,0,0,128,128),128); gt={k:v.unsqueeze(0) for k,v in g.items()}; o={'heatmap':torch.zeros(1,1,32,32,requires_grad=True),'offset':torch.zeros(1,2,32,32,requires_grad=True)}
    loss,_=counting_loss(o,gt); loss.backward(); assert torch.isfinite(loss)

def test_conditioning_and_forced_negative(tmp_path):
    import json
    from mobilecount.data import CountingDataset
    im=Image.new('RGB',(128,128)); im.save(tmp_path/'a.jpg'); im.save(tmp_path/'b.jpg')
    wood={'category':'wood','point':[10,10],'bbox':[5,5,15,15]}; steel={'category':'steel','point':[60,60],'bbox':[55,55,65,65]}; copper={'category':'copper','point':[20,20],'bbox':[15,15,25,25]}
    common={'source':'test','width':128,'height':128,'exhaustive':True}
    records=[dict(common,id='a',image='a.jpg',objects=[wood,steel]),dict(common,id='b',image='b.jpg',objects=[copper])]
    path=tmp_path/'val.jsonl'; path.write_text('\n'.join(json.dumps(r) for r in records))
    ds=CountingDataset([path],128,64,train=False,eval_negatives=True)
    items=[ds[i] for i in range(len(ds))]; a=[s for s in items if s['id']=='a']; assert len(a)==3
    assert {s['category']:s['count'] for s in a}=={'wood':1,'steel':1,'copper':0}
    assert next(s for s in a if s['category']=='wood')['points']!=next(s for s in a if s['category']=='steel')['points']

def test_attach_boxes_and_cocount_row():
    from mobilecount.prepare import attach_boxes, cocount_row
    objs,bad=attach_boxes([[10,10],[50,50],[52,52]],[[45,45,60,60],[100,100,110,110]],128,128,'a')
    assert bad==1 and [o.get('bbox') for o in objs]==[None,None,[45.,45.,60.,60.]]  # point nearest the box center
    row={'width':100,'height':80,'image_name':'f1','category':'P','video_id':'v','pos_caption':'black bean.','neg_caption':'seed.',
         'pos_count':3,'neg_count':2,'pos_points':[[5,5],[20,20],[99.9,79.9]],'neg_points':[[60,60],[70,70]],
         'positive_exemplars':[[0,0,10,10]],'negative_exemplars':[[55,55,65,65]]}
    r,why=cocount_row(row); assert why is None
    assert {o['category'] for o in r['objects']}=={'cocount:black bean','cocount:seed'} and sum('bbox' in o for o in r['objects'])==2
    assert all(0<=o['point'][0]<100 and 0<=o['point'][1]<80 for o in r['objects'])
    row['pos_count']=10; assert cocount_row(row)[1]=='count_mismatch'

def test_lvis_groups_federated():
    from mobilecount.prepare import lvis_groups
    images={1:dict(width=100,height=100,not_exhaustive={7}),2:dict(width=100,height=100,not_exhaustive=set())}
    anns=[dict(image_id=1,category_id=5,bbox=[i*10,0,5,5]) for i in range(3)]+[dict(image_id=1,category_id=7,bbox=[0,50,5,5])]*4+[dict(image_id=2,category_id=5,bbox=[0,0,5,5])]
    g=lvis_groups(images,anns,3)
    assert list(g)==[1] and set(g[1])=={5} and len(g[1][5])==3  # non-exhaustive class dropped, single-object image dropped

def test_cloc_record_and_fit():
    from mobilecount.prepare import cloc_record, fit_image
    r={'annotation':{},'selected_annotation':{'Heads':{'point':[[10,10],[30,30]],'bbox':[[5,5,15,15],[25,25,35,35]]}}}
    objs=cloc_record(r,400,200); assert len(objs)==2 and objs[0]['category']=='cloc:heads' and objs[1]['bbox']==[25.,25.,35.,35.]
    im,objs=fit_image(Image.new('RGB',(400,200)),objs,100); assert im.size==(100,50) and objs[1]['bbox']==[6.25,6.25,8.75,8.75]

def test_write_split_jpeg_passthrough_and_dedup(tmp_path):
    import io, json, argparse
    from mobilecount.prepare import write_split, dedup
    buf=io.BytesIO(); Image.new('RGB',(64,48),(200,10,10)).save(buf,'JPEG'); data=buf.getvalue()
    obj=[{'category':'a','point':[5,5],'bbox':[0,0,10,10]}]
    write_split(tmp_path/'d','train',iter([(data,dict(id='1',source='lvis',key='coco:1',objects=obj)),(data,dict(id='2',source='lvis',key='coco:2',objects=obj))]))
    write_split(tmp_path/'d','validation',iter([(Image.new('RGB',(64,48)),dict(id='9',source='fscd_lvis',key='coco:2',objects=obj))]))
    rec=json.loads((tmp_path/'d/train.jsonl').read_text().splitlines()[0]); assert (rec['width'],rec['height'])==(64,48)
    assert (tmp_path/'d'/rec['image']).read_bytes()==data  # original JPEG kept byte-for-byte
    dedup(argparse.Namespace(holdout=[tmp_path/'d/validation.jsonl'],inputs=[tmp_path/'d/train.jsonl']))
    kept=[json.loads(l)['key'] for l in (tmp_path/'d/train.dedup.jsonl').read_text().splitlines()]; assert kept==['coco:1']
