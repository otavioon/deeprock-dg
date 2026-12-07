"""Pretrained CNN segmentation smoke tests; no additional packages required."""
import argparse
import gc
import time
import csv
import traceback
import torch
from torch import nn
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader
import lightning.pytorch as pl
import torchvision.models.segmentation as seg
from transformers import UperNetForSemanticSegmentation

TASKS = {'task1': (3,1008,592,6), 'task2': (3,255,701,6), 'task3': (3,112,112,1)}
MODELS = [f'upernet_convnext_{s}' for s in ('large','base','small','tiny')] + [
    'deeplabv3_resnet101','deeplabv3_resnet50','deeplabv3_mobilenet_v3_large',
    'fcn_resnet101','fcn_resnet50','lraspp_mobilenet_v3_large']


def replace_conv(conv, classes):
    return nn.Conv2d(conv.in_channels, classes, conv.kernel_size, conv.stride,
                     conv.padding, conv.dilation, conv.groups, conv.bias is not None)


def build_model(name, classes):
    if name.startswith('upernet_'):
        size = name.rsplit('_',1)[-1]
        model = UperNetForSemanticSegmentation.from_pretrained(
            f'openmmlab/upernet-convnext-{size}')
        model.decode_head.classifier = replace_conv(model.decode_head.classifier, classes)
        # Auxiliary supervision is not used in this smoke test.
        model.auxiliary_head = None
        model.config.use_auxiliary_head = False
        model.config.num_labels = classes
        model.config.id2label = {i: str(i) for i in range(classes)}
        model.config.label2id = {str(i): i for i in range(classes)}
        model.num_labels = classes
    else:
        model = getattr(seg,name)(weights='DEFAULT')
        if name.startswith('lraspp'):
            for key in ('low_classifier','high_classifier'):
                setattr(model.classifier,key,replace_conv(getattr(model.classifier,key),classes))
        else:
            model.classifier[-1] = replace_conv(model.classifier[-1],classes)
            model.aux_classifier = None
    return model


class SyntheticDataset(Dataset):
    def __init__(self, task, length, seed):
        self.c,self.h,self.w,self.classes = task
        self.length,self.seed = length,seed
    def __len__(self):
        return self.length
    def __getitem__(self,index):
        g = torch.Generator().manual_seed(self.seed+index)
        x = torch.rand(self.c,self.h,self.w,generator=g)
        x = (x-torch.tensor([.485,.456,.406])[:,None,None])/torch.tensor([.229,.224,.225])[:,None,None]
        if self.classes == 1:
            y = torch.randint(0,2,(1,self.h,self.w),generator=g).float()
        else:
            y = torch.randint(0,self.classes,(self.h,self.w),generator=g)
        return x,y


class LitSeg(pl.LightningModule):
    def __init__(self,name,classes,lr):
        super().__init__()
        self.model = build_model(name,classes)
        self.classes,self.lr = classes,lr
        self.hf = name.startswith('upernet_')
        self.loss_fn = nn.BCEWithLogitsLoss() if classes == 1 else nn.CrossEntropyLoss()
        self.last_losses = {}
        self.output_shape = None
        self.updated = False
        self._probe = None
    def forward(self,x):
        h,w = x.shape[-2:]
        # ConvNeXt stages require a sufficiently large spatial extent.
        # Pad to a multiple of 32; crop logits back to the exact input size.
        if self.hf:
            x = F.pad(x,(0,(-w)%32,0,(-h)%32))
            logits = self.model(pixel_values=x).logits
        else:
            logits = self.model(x)['out']
        if logits.shape[-2:] != x.shape[-2:]:
            logits = F.interpolate(logits,size=x.shape[-2:],mode='bilinear',align_corners=False)
        return logits[...,:h,:w]
    def on_train_epoch_start(self):
        # Batch size one breaks pooled 1x1 BatchNorm in DeepLab/UPerNet.
        # Freeze running statistics, but keep affine parameters trainable.
        for m in self.modules():
            if isinstance(m,nn.modules.batchnorm._BatchNorm):
                m.eval()
    def _step(self,batch,stage):
        x,y = batch
        logits = self(x)
        expected = (x.shape[0],self.classes,*x.shape[-2:])
        assert tuple(logits.shape) == expected, (logits.shape,expected)
        assert torch.isfinite(logits).all(), 'Non-finite logits'
        loss = self.loss_fn(logits,y)
        assert torch.isfinite(loss), 'Non-finite loss'
        self.output_shape = tuple(logits.shape)
        self.last_losses[stage] = float(loss.detach())
        self.log(f'{stage}_loss',loss,batch_size=x.shape[0])
        return loss
    def training_step(self,batch,batch_idx):
        return self._step(batch,'train')
    def validation_step(self,batch,batch_idx):
        return self._step(batch,'val')
    def on_before_optimizer_step(self,optimizer):
        # Check all gradients for finiteness; track a small parameter slice.
        found = False
        for p in self.parameters():
            if p.grad is None:
                continue
            assert torch.isfinite(p.grad).all(), 'Non-finite gradient'
            if not found and torch.count_nonzero(p.grad).item():
                idx = p.grad.detach().abs().reshape(-1).argmax().item()
                self._probe = (p,idx,p.detach().reshape(-1)[idx].clone())
                found = True
        assert found, 'No nonzero gradients'
    def on_train_batch_end(self,outputs,batch,batch_idx):
        if self._probe is not None:
            p,idx,before = self._probe
            self.updated |= bool(p.detach().reshape(-1)[idx] != before)
            self._probe = None
    def configure_optimizers(self):
        return torch.optim.AdamW(self.parameters(),lr=self.lr,foreach=False)


def run_one(name,task_name,args):
    gc.collect()
    cuda = args.accelerator == 'gpu' or (args.accelerator == 'auto' and torch.cuda.is_available())
    if cuda:
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats()
    start = time.perf_counter()
    row = dict(model=name,task=task_name,status='FAIL',parameters='',output_shape='',train_loss='',val_loss='',seconds='',peak_gpu_gib='',error='')
    module = trainer = None
    try:
        pl.seed_everything(args.seed,workers=True,verbose=False)
        task = TASKS[task_name]
        module = LitSeg(name,task[-1],args.lr)
        row['parameters'] = sum(p.numel() for p in module.parameters())
        train = DataLoader(SyntheticDataset(task,args.batch_size*args.steps,args.seed),batch_size=args.batch_size,num_workers=0)
        val = DataLoader(SyntheticDataset(task,args.batch_size,args.seed+10000),batch_size=args.batch_size,num_workers=0)
        trainer = pl.Trainer(accelerator=args.accelerator,devices=1,precision=args.precision,
            max_epochs=1,limit_train_batches=args.steps,limit_val_batches=1,
            num_sanity_val_steps=0,logger=False,enable_checkpointing=False,
            enable_progress_bar=False,enable_model_summary=False)
        trainer.fit(module,train,val)
        assert module.updated, 'No observed optimizer parameter update'
        assert 'train' in module.last_losses and 'val' in module.last_losses
        row.update(status='PASS',output_shape=str(module.output_shape),train_loss=module.last_losses['train'],val_loss=module.last_losses['val'])
    except Exception as exc:
        row['error'] = f'{type(exc).__name__}: {exc}'
        traceback.print_exc()
    finally:
        row['seconds'] = round(time.perf_counter()-start,2)
        if cuda:
            row['peak_gpu_gib'] = round(torch.cuda.max_memory_allocated()/2**30,3)
        del module,trainer
        gc.collect()
        if cuda:
            torch.cuda.empty_cache()
    return row


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--models',nargs='+',choices=MODELS,default=MODELS)
    p.add_argument('--tasks',nargs='+',choices=TASKS,default=list(TASKS))
    p.add_argument('--batch-size',type=int,default=1)
    p.add_argument('--steps',type=int,default=1)
    p.add_argument('--lr',type=float,default=1e-4)
    p.add_argument('--seed',type=int,default=42)
    p.add_argument('--accelerator',choices=['auto','cpu','gpu'],default='auto')
    p.add_argument('--precision',default='32-true',choices=['32-true','16-mixed','bf16-mixed'])
    p.add_argument('--output',default='smoke_results.csv')
    args = p.parse_args()
    if args.batch_size < 1 or args.steps < 1:
        p.error('batch size and steps must be positive')
    rows = []
    for name in args.models:
        for task in args.tasks:
            print(f'\n=== {name} / {task} ===',flush=True)
            row = run_one(name,task,args)
            rows.append(row)
            print(row,flush=True)
            with open(args.output,'w',newline='') as f:
                writer = csv.DictWriter(f,fieldnames=list(row))
                writer.writeheader(); writer.writerows(rows)
    print(f"\nPassed {sum(r['status']=='PASS' for r in rows)}/{len(rows)}. Results: {args.output}")
    return int(any(r['status']!='PASS' for r in rows))


if __name__ == '__main__':
    raise SystemExit(main())