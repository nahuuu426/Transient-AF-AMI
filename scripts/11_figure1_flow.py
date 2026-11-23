"""Figure 1 study flow (4,645 cohort) — redrawn from the original layout. 600 dpi LZW TIFF."""
import matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch
plt.rcParams['font.family']=['Liberation Sans','DejaVu Sans']
W,H=2000,1829; fig=plt.figure(figsize=(W/300,H/300),dpi=300); ax=fig.add_axes([0,0,1,1]); ax.set_xlim(0,W); ax.set_ylim(H,0); ax.axis('off')
BL,YL,FS='#1F4E78','#8A6D00',9.2
def box(x0,y0,x1,y1,text,fc='white',ec=BL,lw=1.6,bold=False,color='black',fs=FS,ha='center'):
    ax.add_patch(FancyBboxPatch((x0,y0),x1-x0,y1-y0,boxstyle='round,pad=0,rounding_size=18',fc=fc,ec=ec,lw=lw))
    ax.text((x0+x1)/2,(y0+y1)/2,text,ha=ha,va='center',fontsize=fs,fontweight='bold' if bold else 'normal',color=color,linespacing=1.35)
def arrow(x0,y0,x1,y1,c=BL): ax.annotate('',xy=(x1,y1),xytext=(x0,y0),arrowprops=dict(arrowstyle='-|>',color=c,lw=1.6,mutation_scale=14,shrinkA=0,shrinkB=0))
def line(x0,y0,x1,y1,c=BL): ax.plot([x0,x1],[y0,y1],color=c,lw=1.6,solid_capstyle='butt')
box(190,45,1180,200,'Patients who underwent PCI\nJanuary 2013–December 2024\n(n=10,801)',fc='#DCE6F2',bold=True)
box(190,450,1180,600,'Patients with AMI\n(n=5,201)',fc='#DCE6F2',bold=True)
box(190,860,1180,1005,'Final cohort\n(n=4,645)',fc='#DCE6F2',bold=True)
box(1305,245,1905,410,'Excluded (n=5,600)\n• Non-AMI: 5,307\n• Readmission: 293',fc='#FDF2CC',ec=YL,fs=8.6)
box(1305,645,1905,810,'Excluded (n=556)\n• Prior AF or atrial flutter: 322\n• In-hospital death: 234',fc='#FDF2CC',ec=YL,fs=8.6)
line(685,200,685,328); arrow(685,328,1305,328); arrow(685,328,685,450)
line(685,600,685,728); arrow(685,728,1305,728); arrow(685,728,685,860)
line(685,1005,685,1058); line(450,1058,1372,1058); arrow(450,1058,450,1090); arrow(1372,1058,1372,1090)
box(250,1090,650,1210,'Sinus rhythm\n(n=4,358)'); box(1115,1090,1630,1210,'New-onset AF\n(n=287)',ec='#C00000')
arrow(450,1210,450,1375); line(1372,1210,1372,1270,'#C00000'); line(1100,1270,1648,1270,'#C00000'); arrow(1100,1270,1100,1375,'#E69F00'); arrow(1648,1270,1648,1375,'#C00000')
box(250,1375,650,1500,'Sinus rhythm'); box(880,1375,1320,1500,'Sinus rhythm',ec='#E69F00'); box(1425,1375,1870,1500,'AF',ec='#C00000')
arrow(450,1500,450,1650); arrow(1100,1500,1100,1650,'#E69F00'); arrow(1648,1500,1648,1650,'#C00000')
box(230,1650,670,1790,'Sinus rhythm\nn=4,358 (93.8%)',fc=BL,ec=BL,bold=True,color='white')
box(870,1650,1330,1790,'Transient AF\nn=253 (5.4%)',fc='#E69F00',ec='#E69F00',bold=True,color='white')
box(1415,1650,1875,1790,'Sustained AF\nn=34 (0.7%)',fc='#C00000',ec='#C00000',bold=True,color='white')
ax.text(40,1135,'During\nadmission',fontsize=8.6,style='italic',color=BL,va='center',linespacing=1.35)
ax.text(40,1440,'At\ndischarge',fontsize=8.6,style='italic',color=BL,va='center',linespacing=1.35)
fig.savefig('out/Figure1_StudyFlow.tif',dpi=600,pil_kwargs={'compression':'tiff_lzw'}); fig.savefig('out/Figure1_StudyFlow.png',dpi=120)
print('ok')
