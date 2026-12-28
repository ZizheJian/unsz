# 在不同网速下，传送整个Ocean-large时UNSZ比PFPL快几倍，用法：plot_bandwidth.py <输出目录>
# 算上写出和读入文件的时间，和plot_end_to_end.py相同
import json,sys
from pathlib import Path

project_root=Path(__file__).resolve().parents[2]
sys.path.insert(0,str(project_root/'third_party/paperfig/src'))
import matplotlib.pyplot as plt
from paperfig import (PaperFigureSpec,add_shared_xlabel,apply_paper_style,layout_panel_row,legend_above,
    legend_spacing_kwargs,save_paper_png,style_plot_axis)

result_dir=project_root/'results/gpu_baselines'
# 实测的线路、写出和读入的速度（GB/s）
link_speed,write_speed,read_speed=.536,5.7,5.1
bounds=('0.01','0.001','0.0001')
# totals[压缩器][误差界]=[文件大小（GB），一块GPU上压缩、解压和预处理的时间]
totals={name:{bound:[0,0] for bound in bounds} for name in('PFPL','UNSZ')}
for line in open(result_dir/'ocean_large_unsz.jsonl'):
    result=json.loads(line)
    total=totals['UNSZ'][result['key'].split('|')[-1]]
    total[0]+=float(result['compress']['compressed_bytes'])/1e9
    total[1]+=sum(float(result[side][key]) for side in('compress','decompress')
        for key in('codec_time','preprocessing_time'))
for line in open(result_dir/'ocean_large_baselines.jsonl'):
    result=json.loads(line)
    field,codec,usage=result['key'].split('|')
    if (codec,usage)==('pfpl','sorted'):
        for bound in bounds:
            row=result['rows'][bound]
            size=float(row['values'])*4/1e9
            total=totals['PFPL'][bound]
            total[0]+=float(row['compressed_bytes'])/1e9
            # 重排数据来回的时间，和plot_end_to_end.py相同
            total[1]+=float(row['compression_time'])+float(row['decompression_time'])+(.0088 if size>4 else .0104)*size

def speedup(bound,gpu_num,bandwidth):
    file_time=1/write_speed+1/read_speed
    other,own=(size*(1/bandwidth+file_time)+time/gpu_num
        for size,time in(totals[name][bound] for name in('PFPL','UNSZ')))
    return other/own

apply_paper_style()
spec=PaperFigureSpec.column()
figure,axes=plt.subplots(1,2,figsize=spec.size_in,dpi=spec.dpi)
bandwidths=[10**(-1+3*step/200) for step in range(201)]
for index,(axis,gpu_num) in enumerate(zip(axes,(1,4))):
    axis.axhspan(1,40,color='#0072B2',alpha=.1,linewidth=0)
    axis.axhspan(.2,1,color='#D55E00',alpha=.16,linewidth=0)
    axis.axhline(1,color='black',linewidth=.6)
    for bound,color,exponent in zip(bounds,('#56B4E9','#0072B2','#00304F'),(-2,-3,-4)):
        axis.plot(bandwidths,[speedup(bound,gpu_num,bandwidth) for bandwidth in bandwidths],color=color,linewidth=1.1,
            label=f'error bound $10^{{{exponent}}}$')
        print(gpu_num,bound,[round(speedup(bound,gpu_num,bandwidth),2) for bandwidth in(.1,link_speed,10,100)])
    axis.axvline(link_speed,color='#333333',linewidth=.8,linestyle=':',label='measured link')
    axis.text(80,28,'UNSZ faster',ha='right',va='top',color='#0072B2')
    axis.text(80,.23,'PFPL faster',ha='right',va='bottom',color='#D55E00')
    axis.set_xscale('log')
    axis.set_yscale('log')
    axis.set_xlim(.1,100)
    axis.set_ylim(.2,40)
    axis.set_xticks([.1,1,10,100])
    axis.set_xticklabels(['0.1','1','10','100'])
    axis.set_yticks([.5,1,2,5,10,20])
    axis.set_yticklabels(['0.5','1','2','5','10','20'] if index==0 else [])
    axis.minorticks_off()
    axis.set_xlabel(f'({"ab"[index]}) {gpu_num} GPU'+'s'*(gpu_num>1)+' per site')
    style_plot_axis(axis)
    axis.get_xticklabels()[0].set_horizontalalignment('left')
    axis.get_xticklabels()[-1].set_horizontalalignment('right')
axes[0].set_ylabel('Speedup over PFPL')
layout_panel_row(figure,axes,[2**.5]*2)
handles,labels=axes[0].get_legend_handles_labels()
legend_above(list(axes),handles,labels,ncol=2,center='figure',**legend_spacing_kwargs(11,column_gap_pt=8))
add_shared_xlabel(figure,list(axes),'Bandwidth of the link (GB/s)')
save_paper_png(figure,Path(sys.argv[1])/'bandwidth.png',spec)
plt.close(figure)
