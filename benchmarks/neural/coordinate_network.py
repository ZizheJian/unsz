# 用坐标网络压缩非结构化数据的简单实现，按UGINR（Liu等，Journal of Visualization 2024）的公开代码的设置：
# 点按位置聚成若干类，每类一个带残差块的正弦网络，输入坐标（多slice时再加时间），输出数值，压缩文件里只有网络的参数。
# 和UGINR一样不保证误差。和它不同的只有聚类：UGINR按数值聚类，但没有存每个点属于哪一类，不能单独解压；
# 这里按位置聚类，存类的中心，解压时能算出来。
# 用法：coordinate_network.py <数据目录> <field> <slice数> <几个点对应一个参数>
import math,sys,time
from pathlib import Path

import numpy as np
import torch

directory,field,slice_num,points_per_parameter=sys.argv[1:5]
# UGINR默认60个点对应一个参数
directory,slice_num,points_per_parameter=Path(directory),int(slice_num),float(points_per_parameter)
cluster_num=20
block_num=7# UGINR代码里n_layers=8得到7个残差块
omega=30
pass_num=75
batch_size=16384
learning_rate=5e-5
weight_bits=9
device='cuda'
torch.manual_seed(0)
torch.set_float32_matmul_precision('highest')

points=torch.from_numpy(np.fromfile(directory/'coords.dat',np.float32).reshape(-1,3)).to(device)
values=torch.from_numpy(np.stack([np.fromfile(directory/f'{field}.dat.{slice_id}',np.float32)
    for slice_id in range(slice_num)])).to(device)
point_num=len(points)
value_num=values.numel()
print(f'{field}: {point_num} points, {slice_num} slices',flush=True)

torch.cuda.synchronize()
start=time.perf_counter()
# 坐标缩放到[-1,1]，保持各方向的比例
low,high=points.min(0).values,points.max(0).values
coordinates=(points-(low+high)/2)/((high-low).max()/2)

def assign(centers):
    return torch.cat([torch.cdist(part,centers).argmin(1) for part in coordinates.split(1<<20)])

centers=coordinates[torch.randperm(point_num,device=device)[:cluster_num]]
for _ in range(20):
    labels=assign(centers)
    counts=torch.bincount(labels,minlength=cluster_num).clamp(min=1)
    centers=torch.zeros_like(centers).index_add_(0,labels,coordinates)/counts[:,None]
labels=assign(centers)
order=labels.argsort(stable=True)
counts=torch.bincount(labels,minlength=cluster_num)
begins=torch.cumsum(counts,0)-counts

input_num=3 if slice_num==1 else 4
times=torch.linspace(-1,1,slice_num,device=device) if slice_num>1 else torch.zeros(1,device=device)
# 每类的数值缩放到[-1,1]
cluster_low=torch.stack([values[:,order[begins[c]:begins[c]+counts[c]]].min() for c in range(cluster_num)])
cluster_high=torch.stack([values[:,order[begins[c]:begins[c]+counts[c]]].max() for c in range(cluster_num)])
half_range=((cluster_high-cluster_low)/2).clamp(min=1e-30)
middle=(cluster_high+cluster_low)/2

def parameter_num(width):
    return (input_num+1)*width+2*block_num*(width+1)*width+width+1

target=value_num/points_per_parameter/cluster_num
width=max(4,next(w for w in range(4,4096) if parameter_num(w+1)>target))

# 各类的网络放在一起算，第0维是类
def uniform(shape,bound):
    return ((torch.rand(shape,device=device)*2-1)*bound).requires_grad_()
first_weight=uniform((cluster_num,input_num,width),1/input_num)
first_bias=uniform((cluster_num,1,width),1/input_num)
block_weights=[uniform((cluster_num,width,width),math.sqrt(6/width)/omega) for _ in range(2*block_num)]
block_biases=[uniform((cluster_num,1,width),math.sqrt(6/width)/omega) for _ in range(2*block_num)]
last_weight=uniform((cluster_num,width,1),math.sqrt(6/width)/omega)
last_bias=uniform((cluster_num,1,1),math.sqrt(6/width)/omega)
parameters=[first_weight,first_bias,*block_weights,*block_biases,last_weight,last_bias]

def network(inputs,weights):
    x=torch.sin(omega*(inputs@first_weight+first_bias))
    for block in range(block_num):
        y=torch.sin(omega*(x@weights[2*block]+block_biases[2*block]))
        y=torch.sin(omega*(y@weights[2*block+1]+block_biases[2*block+1]))
        x=.5*(x+y)
    return x@last_weight+last_bias

optimizer=torch.optim.Adam(parameters,lr=learning_rate,fused=True)
per_cluster=batch_size//cluster_num
step_num=math.ceil(value_num*pass_num/(per_cluster*cluster_num))
scheduler=torch.optim.lr_scheduler.StepLR(optimizer,max(1,step_num*20//pass_num),.2)
running=torch.zeros((),device=device)
for step in range(step_num):
    picks=begins[:,None]+(torch.rand((cluster_num,per_cluster),device=device)*counts[:,None]).long()
    picks=torch.minimum(picks,(begins+counts-1)[:,None])
    ids=order[picks]
    slices=torch.randint(slice_num,(cluster_num,per_cluster),device=device)
    inputs=coordinates[ids]
    if slice_num>1:
        inputs=torch.cat((inputs,times[slices][...,None]),-1)
    truth=(values[slices,ids]-middle[:,None])/half_range[:,None]
    loss=((network(inputs,block_weights)[...,0]-truth)**2).mean()
    optimizer.zero_grad(set_to_none=True)
    loss.backward()
    optimizer.step()
    scheduler.step()
    running=.999*running+.001*loss.detach()
    if step%(step_num//10+1)==0:
        torch.cuda.synchronize()
        print(f'step {step}/{step_num} loss {running.item()/(1-.999**(step+1)):.3e} '
            f'{time.perf_counter()-start:.1f} s',flush=True)

# 中间各层的权重用一个512项的码本，一维k-means；第一层、最后一层和偏置存float32
with torch.no_grad():
    flat=torch.cat([weight.flatten() for weight in block_weights])
    ordered=flat.sort().values
    codebook=ordered[torch.linspace(0,len(ordered)-1,1<<weight_bits,device=device).long()]
    for _ in range(50):
        entries=torch.bucketize(flat,(codebook[1:]+codebook[:-1])/2)
        sums=torch.zeros_like(codebook).index_add_(0,entries,flat)
        numbers=torch.bincount(entries,minlength=len(codebook))
        codebook=torch.where(numbers>0,sums/numbers.clamp(min=1),codebook).sort().values
    entries=torch.bucketize(flat,(codebook[1:]+codebook[:-1])/2)
    parts=codebook[entries].split(width*width*cluster_num)
    quantized=[part.view_as(weight) for part,weight in zip(parts,block_weights)]
other_num=sum(parameter.numel() for parameter in parameters)-len(flat)
network_bytes=math.ceil(len(flat)*weight_bits/8)+4*(len(codebook)+other_num+centers.numel()+2*cluster_num+6)
torch.cuda.synchronize()
training_time=time.perf_counter()-start

@torch.no_grad()
def infer():
    result=torch.empty_like(values)
    largest=int(counts.max())
    for begin in range(0,largest,1<<13):
        picks=torch.minimum(begins[:,None]+torch.arange(begin,min(begin+(1<<13),largest),device=device),
            (begins+counts-1)[:,None])
        ids=order[picks]
        for slice_id in range(slice_num):
            inputs=coordinates[ids]
            if slice_num>1:
                inputs=torch.cat((inputs,times[slice_id].expand(*ids.shape,1)),-1)
            result[slice_id,ids]=network(inputs,quantized)[...,0]*half_range[:,None]+middle[:,None]
    return result

torch.cuda.synchronize()
start=time.perf_counter()
prediction=infer()
torch.cuda.synchronize()
inference_time=time.perf_counter()-start
value_range=float(values.max().double()-values.min().double())
difference=(values.double()-prediction).abs()
psnr=-10*math.log10(float((difference**2).mean())/value_range**2)
# 不保证误差，所以数出误差超过值域的1e-2、1e-3、1e-4的值各占多少
beyond=[float((difference>bound*value_range).double().mean()) for bound in(1e-2,1e-3,1e-4)]
print(f'NEURAL RESULT field={field} points_per_parameter={points_per_parameter:g} width={width} '
    f'parameters={sum(parameter.numel() for parameter in parameters)} values={value_num} '
    f'compressed_bytes={network_bytes} compression_ratio={4*value_num/network_bytes:.4f} psnr={psnr:.4f} '
    f'max_error_over_range={float(difference.max())/value_range:.6g} beyond_1e-2={beyond[0]:.4f} '
    f'beyond_1e-3={beyond[1]:.4f} beyond_1e-4={beyond[2]:.4f} compression_time={training_time:.3f} '
    f'decompression_time={inference_time:.3f}',flush=True)
