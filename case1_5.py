# 第一章1.5案例代码
# 二元正态分布生成数据
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

out = Path(__file__).resolve().parent
rng = np.random.default_rng(2026)
# 模拟原始观测。后续估计只使用观测数据 x。
x = rng.multivariate_normal([2, -1], [[4, 3], [3, 4]], size=200)
mu = x.mean(axis=0)
s = (x-mu).T @ (x-mu) / len(x)
# 根据估计出的均值向量和协方差矩阵直接抽样。
y = rng.multivariate_normal(mu, s, size=1000)

for name, data in [('original', x), ('generated', y)]:
    np.savetxt(out / (name+'.csv'), data, delimiter=',', header='x1,x2', comments='')
    print(name, data.mean(0), np.cov(data.T, bias=True), np.corrcoef(data.T)[0,1],data.min(0),data.max(0))

plt.rcParams.update({'font.family':'Microsoft YaHei','font.size':10,'pdf.fonttype':42,
                     'axes.unicode_minus':False,'axes.linewidth':0.65})
u,v = np.meshgrid(np.linspace(-6,10,401),np.linspace(-9,7,401))
d = np.stack([u,v],axis=-1)-mu
q = np.einsum('...i,ij,...j->...', d, np.linalg.inv(s), d)
density = np.exp(-q/2)/(2*np.pi*np.sqrt(np.linalg.det(s)))
fig, axes = plt.subplots(1,2,figsize=(7.2,3.72),layout='constrained')
for ax,data,title in zip(axes,[x,y],['(a) 原始数据','(b) 生成数据']):
    ax.scatter(*data.T,s=5,c='black',linewidths=0)
    ax.contour(u,v,density,levels=density.max()*np.exp(-np.array([9,4,1])/2),
               colors='0.35',linewidths=1)
    ax.set(xlim=(-6,10),ylim=(-9,7),aspect='equal',xticks=range(-6,11,4),yticks=range(-9,8,4),
           xlabel=r'长度偏差 $x_1$',ylabel=r'宽度偏差 $x_2$')
    ax.set_title(title+f'（{len(data)} 个样本）',fontsize=11)
fig.savefig(out/'comparison.pdf')
fig.savefig(out/'comparison.png',dpi=450)
from PIL import Image
with Image.open(out/'comparison.png') as im:
    gray=im.convert('L')
gray.save(out/'comparison.png',dpi=(450,450))
gray.thumbnail((780,410))
gray.save(out/'preview.png')
