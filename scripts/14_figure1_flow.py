"""Step 14 — Figure 1: study flow diagram (counts from the console output of step 2). 600 dpi LZW TIFF."""
import matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch
plt.rcParams['font.family']=['Liberation Sans','DejaVu Sans']
D=50                      # extra room below the final-cohort box for the branch arrows
W,H=2000,1815+D; fig=plt.figure(figsize=(W/300,H/300),dpi=300); ax=fig.add_axes([0,0,1,1]); ax.set_xlim(0,W); ax.set_ylim(H,0); ax.axis('off')
BL,YL,FS='#1F4E78','#8A6D00',9.2
def box(x0,y0,x1,y1,text,fc='white',ec=BL,lw=1.6,bold=False,color='black',fs=FS,ha='center'):
    ax.add_patch(FancyBboxPatch((x0,y0),x1-x0,y1-y0,boxstyle='round,pad=0,rounding_size=18',fc=fc,ec=ec,lw=lw))
    ax.text((x0+x1)/2,(y0+y1)/2,text,ha=ha,va='center',fontsize=fs,fontweight='bold' if bold else 'normal',color=color,linespacing=1.35)
def arrow(x0,y0,x1,y1,c=BL): ax.annotate('',xy=(x1,y1),xytext=(x0,y0),arrowprops=dict(arrowstyle='-|>',color=c,lw=1.6,mutation_scale=14,shrinkA=0,shrinkB=0))
def line(x0,y0,x1,y1,c=BL): ax.plot([x0,x1],[y0,y1],color=c,lw=1.6,solid_capstyle='butt')
box(190,45,1180,200,'Patients who underwent PCI\nJanuary 2013–December 2024\n(n=10,801)',fc='#DCE6F2',bold=True)
box(190,450,1180,600,'Patients with AMI\n(n=5,201)',fc='#DCE6F2',bold=True)
box(190,860,1180,1005,'Final cohort\n(n=4,630)',fc='#DCE6F2',bold=True)
box(1305,245,1905,410,'Excluded (n=5,600)\n• Non-AMI: 5,307\n• Readmission: 293',fc='#FDF2CC',ec=YL,fs=8.6)
box(1305,645,1905,810,'Excluded (n=571)\n• Prior AF or atrial flutter: 337\n• In-hospital death: 234',fc='#FDF2CC',ec=YL,fs=8.6)
line(685,200,685,328); arrow(685,328,1305,328); arrow(685,328,685,450)
line(685,600,685,728); arrow(685,728,1305,728); arrow(685,728,685,860)
yb=1050; y1=1090+D; y2=1210+D
line(685,1005,685,yb); line(450,yb,1372,yb); arrow(450,yb,450,y1); arrow(1372,yb,1372,y1)
box(250,y1,650,y2,'Sinus rhythm\n(n=4,346)'); box(1115,y1,1630,y2,'New-onset AF\n(n=284)',ec='#C00000')
arrow(450,y2,450,1375+D); line(1372,y2,1372,1270+D,'#C00000'); line(1100,1270+D,1372,1270+D,'#E69F00'); line(1372,1270+D,1648,1270+D,'#C00000'); line(1372,y2,1372,1270+D+3,'#C00000'); arrow(1100,1270+D,1100,1375+D,'#E69F00'); arrow(1648,1270+D,1648,1375+D,'#C00000')
box(250,1375+D,650,1500+D,'Sinus rhythm'); box(880,1375+D,1320,1500+D,'Sinus rhythm',ec='#E69F00'); box(1425,1375+D,1870,1500+D,'AF',ec='#C00000')
arrow(450,1500+D,450,1650+D); arrow(1100,1500+D,1100,1650+D,'#E69F00'); arrow(1648,1500+D,1648,1650+D,'#C00000')
box(230,1650+D,670,1790+D,'Sinus rhythm\nn=4,346 (93.9%)',fc=BL,ec=BL,bold=True,color='white')
box(870,1650+D,1330,1790+D,'Transient AF\nn=251 (5.4%)',fc='#E69F00',ec='#E69F00',bold=True,color='white')
box(1415,1650+D,1875,1790+D,'AF at discharge\nn=33 (0.7%)',fc='#C00000',ec='#C00000',bold=True,color='white')
ax.text(40,(y1+y2)/2,'During\nadmission',fontsize=8.6,style='italic',color=BL,va='center',linespacing=1.35)
ax.text(40,(1375+1500)/2+D,'At\ndischarge',fontsize=8.6,style='italic',color=BL,va='center',linespacing=1.35)
fig.savefig('out/Figure1_StudyFlow.tif',dpi=600,pil_kwargs={'compression':'tiff_lzw'}); fig.savefig('out/Figure1_StudyFlow.png',dpi=120)
print('ok')
