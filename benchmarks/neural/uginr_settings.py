# 用坐标网络压缩非结构化数据，照UGINR（Liu等，Journal of Visualization 2024）的公开代码写，设置也用它的：
# 点分成75组，每组一个带残差块的正弦网络，输入坐标，输出数值，压缩文件里只有网络的参数，不保证误差。
# 只有两处和它不同：
# 1. 它按数值分组，但没有存每个点属于哪一组，文件不能单独解压。这里按位置分组，存各组的中心，解压时从坐标算出来。
# 2. 它的数据只有一个时刻。这里有多个slice时，把时间作为第4个输入。
# 用法：uginr_settings.py <数据目录> <field> <slice数> <几个数值对应一个参数，UGINR默认60>
import math,sys,time
from pathlib import Path

import numpy as np
import torch

directory,field,slice_num,values_per_parameter=sys.argv[1:5]
directory,slice_num,values_per_parameter=Path(directory),int(slice_num),float(values_per_parameter)
group_num=75
block_num=7# UGINR代码里n_layers=8得到7个残差块
omega=30
pass_num=75
batch_size=int(sys.argv[5]) if len(sys.argv)>5 else 16384# UGINR每批1024项，每项取16个点
weight_bits=9
device='cuda'
torch.manual_seed(0)

points=torch.from_numpy(np.fromfile(directory/'coords.dat',np.float32).reshape(-1,3)).to(device)
values=torch.from_numpy(np.stack([np.fromfile(directory/f'{field}.dat.{slice_id}',np.float32)
    for slice_id in range(slice_num)])).to(device)
point_num=len(points)
value_num=values.numel()
input_num=3 if slice_num==1 else 4
times=torch.linspace(-1,1,slice_num,device=device) if slice_num>1 else None
print(f'{field}: {point_num} points, {slice_num} slices',flush=True)

# 缩放到[-1,1]，保持各方向的比例
def scale(part):
    low,high=part.min(0).values,part.max(0).values
    return (part-(low+high)/2)/((high-low).max()/2).clamp(min=1e-9)

def assign(centers):
    return torch.cat([torch.cdist(part,centers).argmin(1) for part in scaled.split(1<<20)])

def parameter_num(width):
    return (input_num+1)*width+2*block_num*(width+1)*width+width+1

def uniform(shape,bound):
    return ((torch.rand(shape,device=device)*2-1)*bound).requires_grad_()

def make_network(width):
    hidden=math.sqrt(6/width)/omega
    weights=[uniform((width,width),hidden) for _ in range(2*block_num)]
    biases=[uniform(width,1/math.sqrt(width)) for _ in range(2*block_num)]
    return weights,biases,[uniform((input_num,width),1/input_num),uniform(width,1/math.sqrt(input_num)),
        uniform((width,1),hidden),uniform(1,1/math.sqrt(width))]

def evaluate(inputs,weights,biases,ends):
    x=torch.sin(omega*(inputs@ends[0]+ends[1]))
    for block in range(block_num):
        y=torch.sin(omega*((x if block==0 else .5*x)@weights[2*block]+biases[2*block]))
        x=x+torch.sin(omega*(y@weights[2*block+1]+biases[2*block+1]))
    return ((.5*x)@ends[2]+ends[3])[:,0]

# 每层的权重一张码表，一维k-means，最多512项；偏置、第一层和最后一层存float32
def quantize(weights):
    rows=torch.stack([weight.flatten() for weight in weights])
    book_num=min(1<<weight_bits,1<<int(math.log2(rows.shape[1])))
    book=rows.sort(1).values[:,torch.linspace(0,rows.shape[1]-1,book_num,device=device).long()]
    find=lambda:torch.searchsorted(((book[:,1:]+book[:,:-1])/2).contiguous(),rows)
    for _ in range(50):
        entries=find()
        sums=torch.zeros_like(book).scatter_add_(1,entries,rows)
        numbers=torch.zeros_like(book).scatter_add_(1,entries,torch.ones_like(rows))
        book=torch.where(numbers>0,sums/numbers.clamp(min=1),book).sort(1).values
    return [row.view_as(weight) for row,weight in zip(book.gather(1,find()),weights)],\
        len(rows)*(4*book_num+math.ceil(rows.shape[1]*weight_bits/8))

torch.cuda.synchronize()
start=time.perf_counter()
scaled=scale(points)
centers=scaled[torch.randperm(point_num,device=device)[:group_num]]
for _ in range(20):
    labels=assign(centers)
    counts=torch.bincount(labels,minlength=group_num).clamp(min=1)
    centers=torch.zeros_like(centers).index_add_(0,labels,scaled)/counts[:,None]
labels=assign(centers)
network_bytes=4*centers.numel()
networks=[]
parameter_total=0
for group in range(group_num):
    ids=(labels==group).nonzero()[:,0]
    coordinates,truth=scale(points[ids]),values[:,ids]
    low,high=truth.min(),truth.max()
    half_range,middle=((high-low)/2).clamp(min=1e-30),(high+low)/2
    truth=(truth-middle)/half_range
    width=3
    while parameter_num(width)<truth.numel()//values_per_parameter:width+=1
    width-=1
    weights,biases,ends=make_network(width)
    optimizer=torch.optim.Adam(weights+biases+ends,lr=5e-5,fused=True)
    loss_weight=torch.ones((),device=device)
    passes=seen=0
    while passes+1<pass_num:
        picks=torch.randint(len(ids),(batch_size,),device=device)
        slices=torch.randint(slice_num,(batch_size,),device=device)
        inputs=coordinates[picks]
        if slice_num>1:
            inputs=torch.cat((inputs,times[slices][:,None]),1)
        loss=((evaluate(inputs,weights,biases,ends)-truth[slices,picks])**2).mean()
        loss_weight=loss_weight*(1+.1*(loss.detach()-.1))
        optimizer.zero_grad(set_to_none=True)
        (loss_weight*loss).backward()
        optimizer.step()
        seen+=batch_size
        if seen//truth.numel()!=passes:
            passes=seen//truth.numel()
            if (passes+1)%20==0:
                for parameters in optimizer.param_groups:parameters['lr']*=.2
    with torch.no_grad():
        quantized,weight_bytes=quantize(weights)
    network_bytes+=weight_bytes+4*(sum(part.numel() for part in biases+ends)+2)
    parameter_total+=parameter_num(width)
    networks.append((quantized,biases,ends,half_range,middle))
    if group%15==0:
        print(f'group {group}: {len(ids)} points, width {width}, {seen//batch_size} steps, loss {loss.item():.3e}, '
            f'{time.perf_counter()-start:.1f} s',flush=True)
torch.cuda.synchronize()
training_time=time.perf_counter()-start

# 解压只用坐标、各组的中心和网络
start=time.perf_counter()
prediction=torch.empty_like(values)
with torch.no_grad():
    scaled=scale(points)
    labels=assign(centers)
    for group,(weights,biases,ends,half_range,middle) in enumerate(networks):
        ids=(labels==group).nonzero()[:,0]
        coordinates=scale(points[ids])
        for slice_id in range(slice_num):
            inputs=coordinates if slice_num==1 else torch.cat(
                (coordinates,times[slice_id].expand(len(ids),1)),1)
            prediction[slice_id,ids]=torch.cat([evaluate(part,weights,biases,ends)
                for part in inputs.split(1<<20)])*half_range+middle
torch.cuda.synchronize()
inference_time=time.perf_counter()-start
value_range=float(values.max().double()-values.min().double())
difference=(values.double()-prediction).abs()
psnr=-10*math.log10(float((difference**2).mean())/value_range**2)
# 不保证误差，所以数出误差超过值域的1e-2、1e-3、1e-4的值各占多少
beyond=[float((difference>bound*value_range).double().mean()) for bound in(1e-2,1e-3,1e-4)]
print(f'NEURAL RESULT field={field} values_per_parameter={values_per_parameter:g} parameters={parameter_total} '
    f'values={value_num} compressed_bytes={network_bytes} compression_ratio={4*value_num/network_bytes:.4f} '
    f'psnr={psnr:.4f} max_error_over_range={float(difference.max())/value_range:.6g} beyond_1e-2={beyond[0]:.4f} '
    f'beyond_1e-3={beyond[1]:.4f} beyond_1e-4={beyond[2]:.4f} compression_time={training_time:.3f} '
    f'decompression_time={inference_time:.3f}',flush=True)
